"""Run the original PyTorch checkpoint (transformers, float32) on a set of clips, decoding as
closely to mlx-whisper's "stable" setting as transformers allows, and write the same JSON-lines
layout as bench.run so the same scoring applies. Needs the `convert` extra.

Matched on purpose:
- input: transformers gets mlx-whisper's own log-mel, exactly the frames transcribe() uses
  (speech frames only, which transformers then pads with 0.0 to 3,000 frames, as
  mlx-whisper does; or the whole 30 s when clips are padded to 30 s first);
- decoding: greedy, one pass, timestamps on, the same token cap per window, OpenAI's
  suppressed tokens and blank suppression (from the base model's generation config, e.g.
  openai/whisper-small's, because vasista22's configs have no language tables), the same
  no-speech rule.

Left different: float32 vs float16 weights; two implementations of the decoder loop and the
timestamp rules. The teacher-forced check (numeric.py) isolates the weights instead.
Speeds are comparable with MLX only when the run is warmed up (`warmup=True`) and has the GPU to
itself, as in the speed session.
"""

from __future__ import annotations

import gc
import json
import resource
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from indic_whisper_mlx.config import ModelSpec
from indic_whisper_mlx.convert import download_source
from indic_whisper_mlx.data import SAMPLE_RATE, iter_clips
from indic_whisper_mlx.decoding import clean_transcript, pad_audio, sample_len

PROMPT = 3  # <|startoftranscript|><|xx|><|transcribe|>


def mlx_features(audio: np.ndarray, pad: bool, n_mels: int = 80) -> np.ndarray:
    """The log-mel frames mlx_whisper.transcribe() feeds the model, as (80, frames)."""
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram

    audio = pad_audio(audio) if pad else audio
    mel = log_mel_spectrogram(audio, n_mels=n_mels, padding=N_SAMPLES)
    content = mel.shape[0] - N_FRAMES
    return np.array(mel[:content]).T


def load_original(spec: ModelSpec, device: str):
    """The original checkpoint in float32, with the base model's generation config."""
    import torch
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperTokenizer

    source = download_source(spec.source, spec.revision, spec.weights_file)
    model = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    model.generation_config = GenerationConfig.from_pretrained(spec.base,
                                                               revision=spec.base_revision)
    return model.to(device).eval(), WhisperTokenizer.from_pretrained(source)


def run(spec: ModelSpec, ids: list[str], out: Path, device: str | None = None,
        pad: bool = False, warmup: bool = False) -> None:
    import torch

    lang = spec.language
    if lang.tokens_per_second is None:
        raise SystemExit(f"{lang.display}: the token cap is not set yet (iwm tokens).")
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model, tokenizer = load_original(spec, device)
    eos = tokenizer.eos_token_id
    n_mels = model.config.num_mel_bins

    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out.parent.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if i not in done]

    # GPU memory, sampled after every generate() (MPS's caching allocator keeps its high-water
    # mark, so the max is the peak): tensors in use, and what the driver holds for PyTorch.
    mem = {"current": 0, "driver": 0}

    def generate(audio, cap):
        feats = torch.from_numpy(mlx_features(audio, pad, n_mels)[None].copy()).to(device)
        with torch.no_grad():
            return model.generate(
                feats, language=lang.code, task="transcribe", do_sample=False, num_beams=1,
                return_timestamps=True, max_new_tokens=cap, return_segments=True,
                temperature=0.0, no_speech_threshold=0.6, logprob_threshold=-1.0,
            )

    def sample_memory():
        if device == "mps":
            mem["current"] = max(mem["current"], torch.mps.current_allocated_memory())
            mem["driver"] = max(mem["driver"], torch.mps.driver_allocated_memory())

    if warmup and todo:  # for timing: one untimed clip first (MPS kernels, allocator)
        clip = next(iter_clips(lang, todo[:1]))
        generate(clip["audio"], sample_len(len(clip["audio"]) / SAMPLE_RATE,
                                           lang.tokens_per_second))
        sample_memory()
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        mem.update(current=0, driver=0)
    totals = {"transcribe_seconds": 0.0, "audio_seconds": 0.0}
    started = datetime.now(UTC).isoformat(timespec="seconds")
    n = 0
    with open(out, "a") as f:
        for clip in iter_clips(lang, todo):
            seconds = len(clip["audio"]) / SAMPLE_RATE
            cap = sample_len(seconds, lang.tokens_per_second)
            t0 = time.perf_counter()
            output = generate(clip["audio"], cap)
            sequence = output["sequences"][0].tolist()
            text = tokenizer.decode(sequence, skip_special_tokens=True).strip()
            elapsed = time.perf_counter() - t0
            sample_memory()  # after the timed region
            totals["transcribe_seconds"] += elapsed
            totals["audio_seconds"] += seconds
            # One decode per 30 s window; segments of the same window share its result.
            windows, seen = [], set()
            for seg in output["segments"][0]:
                res = seg["result"]
                key = id(res)
                if key in seen:
                    continue
                seen.add(key)
                toks = (res["sequences"] if isinstance(res, dict) else res).tolist()
                toks = toks[0] if toks and isinstance(toks[0], list) else toks
                ended = bool(toks) and toks[-1] == eos
                n_sampled = len(toks) - PROMPT - int(ended)
                windows.append({"t": 0.0, "n": n_sampled, "cap": cap, "hit_cap": not ended})
            record = {
                "id": clip["id"], "duration": round(seconds, 3), "seconds": round(elapsed, 4),
                "text_raw": text, "text": clean_transcript(text, lang.script),
                "n_windows": len(windows),
                "decodes": windows,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} clips", flush=True)
    meta = {
        "model": f"{spec.source}@{spec.revision}", "framework": "transformers",
        "dtype": "float32", "generation_config": f"{spec.base}@{spec.base_revision}",
        "input": "mlx-whisper log-mel", "language": lang.code, "warmup": warmup,
        "pad_to_30s": pad, "device": device, "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"), "clips": n,
        **{k: round(v, 2) for k, v in totals.items()},
        "mps_current_allocated_max_gb": round(mem["current"] / 1e9, 3),
        "mps_driver_allocated_max_gb": round(mem["driver"] / 1e9, 3),
        "process_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
        **{pkg: metadata.version(pkg) for pkg in ("torch", "transformers")},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {n} clips to {out}", flush=True)
