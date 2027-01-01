"""Transcribe IndicVoices clips with an mlx-whisper model and write one JSON line per clip.

Runs are resumable: clips already in the output file are skipped, so an interrupted run picks
up where it stopped. A resume is refused if the model weights or settings differ from the
ones the file was started with. Each run also writes `<out>.meta.json` with the model,
settings, software versions, thermal state, timings and peak memory of every session.

Timing per clip covers the whole mlx_whisper.transcribe() call (log-mel, encoder, decoding,
fallbacks), not reading or decoding the FLAC. The model is loaded and warmed up first.
"""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from indic_whisper_mlx.data import SAMPLE_RATE, iter_clips, load_meta
from indic_whisper_mlx.decoding import (
    MLX_DEFAULT_SAMPLE_LEN,
    clean_transcript,
    decode_options,
    pad_audio,
)
from indic_whisper_mlx.languages import Language


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(model: str, revision: str | None = None) -> Path:
    """A local folder as is, or the cached snapshot of an MLX repo at `revision` (downloaded
    if needed)."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def tidy(value: str) -> str:
    """A path or command line with the home folder written as ~ (results get published)."""
    return str(value).replace(str(Path.home()), "~")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def machine() -> dict:
    return {
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_gb": round(int(_run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        **{pkg: metadata.version(pkg) for pkg in ("mlx", "mlx-whisper", "numpy")},
    }


def thermal() -> str:
    """macOS's thermal/performance warnings (empty or 'No ... recorded' when none)."""
    return " | ".join(line.strip() for line in _run(["pmset", "-g", "therm"]).splitlines()
                      if line.strip())


def peak_memory() -> dict:
    import mlx.core as mx

    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return {
        "mlx_peak_gb": round(get() / 1e9, 3),
        # macOS reports ru_maxrss in bytes.
        "process_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
    }


class DecodeLog:
    """Wraps model.decode to record every decode mlx-whisper makes (fallbacks included)."""

    def __init__(self, model) -> None:
        from mlx_whisper.decoding import decode

        self.calls: list[dict] = []
        n_ctx = model.dims.n_text_ctx

        def logged(mel, options):
            result = decode(model, mel, options)
            # Most tokens this decode could sample: sample_len, or fewer if the prompt leaves
            # less room in the context (mlx-whisper stops once the sequence exceeds n_ctx).
            initial = 3 + (1 if options.without_timestamps else 0)
            if options.prompt:
                initial += 1 + min(len(options.prompt), n_ctx // 2 - 1)
            cap = min(options.sample_len or MLX_DEFAULT_SAMPLE_LEN, n_ctx + 1 - initial)
            for r in result if isinstance(result, list) else [result]:
                self.calls.append({
                    "t": options.temperature,
                    "n": len(r.tokens),
                    "cap": cap,
                    "hit_cap": len(r.tokens) >= cap,  # stopped by the cap, not by EOT
                    "logp": round(r.avg_logprob, 4),
                    "cr": round(r.compression_ratio, 3),
                    "nsp": round(r.no_speech_prob, 4),
                })
            return result

        model.decode = logged  # instance attribute shadows Whisper.decode

    def take(self) -> list[dict]:
        calls, self.calls = self.calls, []
        return calls


def settings(path: Path, decode: str, pad: bool, lang: Language) -> dict:
    """What must match for a resume to be allowed."""
    return {
        "weights_sha256": sha256(path / "weights.safetensors"),
        "config": json.loads((path / "config.json").read_text()),
        "decode": decode,
        "decode_options_10s": decode_options(decode, 10.0, lang.tokens_per_second),
        "decode_options_30s": decode_options(decode, 30.0, lang.tokens_per_second),
        "pad_to_30s": pad,
        "language": lang.code,
        "mlx-whisper": metadata.version("mlx-whisper"),
    }


def run(model: str, decode: str, out: Path, lang: Language, ids: list[str] | None = None,
        limit: int | None = None, pad: bool = False, revision: str | None = None) -> None:
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    if lang.tokens_per_second is None:
        raise SystemExit(f"{lang.display}: the token cap is not set yet. Run `iwm tokens "
                         f"{lang.name}` and set tokens_per_second in languages.py.")
    path = resolve(model, revision)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_suffix(".meta.json")
    wanted = settings(path, decode, pad, lang)
    done: set[str] = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    if done:
        old = json.loads(meta_path.read_text()).get("settings") if meta_path.exists() else None
        if old != wanted:
            raise SystemExit(f"{out} was started with other settings or weights; refusing to "
                             f"resume. Move it away to start over.\nold: {old}\nnew: {wanted}")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update({"model": model, "revision": revision, "model_path": tidy(path),
                 "settings": wanted,
                 "machine": machine()})
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    todo = [i for i in (ids or [m["id"] for m in load_meta(lang)]) if i not in done]
    if limit is not None:
        todo = todo[:limit]
    session = {"started": datetime.now(UTC).isoformat(timespec="seconds"),
               "thermal_start": thermal(), "clips": 0, "audio_seconds": 0.0,
               "transcribe_seconds": 0.0}

    def transcribe(audio, seconds: float, **override):
        options = decode_options(decode, seconds, lang.tokens_per_second) | override
        return mlx_whisper.transcribe(pad_audio(audio) if pad else audio,
                                      path_or_hf_repo=str(path), language=lang.code,
                                      verbose=None, **options)

    try:
        t_load = time.perf_counter()
        whisper = ModelHolder.get_model(str(path), mx.float16)
        log = DecodeLog(whisper)
        # Warm up on a real clip (compiles the Metal kernels for the encoder and a full-length
        # decode), plus one sampled decode so the default preset's fallback sampler is
        # compiled too. The warm-up clip is transcribed again, timed, in its turn.
        warm = next(iter_clips(lang, [todo[0]] if todo else None))
        transcribe(warm["audio"], warm["duration"])
        transcribe(warm["audio"], warm["duration"], temperature=0.5)
        log.take()
        session["load_and_warmup_seconds"] = round(time.perf_counter() - t_load, 2)

        with open(out, "a") as f:
            for clip in iter_clips(lang, todo):
                seconds = len(clip["audio"]) / SAMPLE_RATE
                t0 = time.perf_counter()
                result = transcribe(clip["audio"], seconds)
                elapsed = time.perf_counter() - t0
                raw = result["text"].strip()
                calls = log.take()
                record = {
                    "id": clip["id"],
                    "duration": round(seconds, 3),
                    "seconds": round(elapsed, 4),
                    "text_raw": raw,
                    "text": clean_transcript(raw, lang.script),
                    # Each 30 s window's decodes start at temperature 0 (then fallbacks).
                    "n_windows": sum(1 for c in calls if c["t"] == 0.0),
                    "decodes": calls,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                session["clips"] += 1
                session["audio_seconds"] += seconds
                session["transcribe_seconds"] += elapsed
                if session["clips"] % 100 == 0:
                    rtf = session["transcribe_seconds"] / session["audio_seconds"]
                    print(f"{session['clips']} clips, RTF {rtf:.3f}", flush=True)
    finally:
        session.update(finished=datetime.now(UTC).isoformat(timespec="seconds"),
                       thermal_end=thermal(), argv=[tidy(a) for a in sys.argv],
                       audio_seconds=round(session["audio_seconds"], 2),
                       transcribe_seconds=round(session["transcribe_seconds"], 2),
                       **peak_memory())
        meta["sessions"].append(session)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"wrote {session['clips']} clips to {out}", flush=True)
