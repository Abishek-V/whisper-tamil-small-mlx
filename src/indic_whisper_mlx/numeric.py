"""Numerical check of the conversion: identical inputs through the PyTorch original and the MLX
copies, compared position by position.

Every model sees the same log-mel (mlx-whisper's own) and the same token prefix:
<|startoftranscript|><|xx|><|transcribe|><|notimestamps|> followed by the clip's reference
transcript (`normalized`), i.e. teacher forcing, so decoding-loop differences play no part.
Two inputs per clip:
- "zero": what mlx_whisper.transcribe() feeds the model by default: the speech frames, then
  0.0 up to 3,000 frames;
- "silence": the clip padded to 30 s with silence first, so the padding is the log-mel of
  silence, as in transformers' feature extractor (what the fine-tunes were trained on).

Variants compared with PyTorch fp32 (transformers):
- mlx-fp32: the PyTorch weights mapped to MLX in memory, float32, trained position table:
  differences here are the framework's arithmetic only;
- mlx-fp16, mlx-8bit, mlx-4bit: the release folders (precision loss on top);
- mlx-fp16-sinusoid: the fp16 release with mlx-whisper's computed sinusoidal positions in place
  of the trained table (what dropping the table would give).

Per input and variant, over all predicted positions: next-token (top-1) agreement with
PyTorch, mean KL(PyTorch || variant) in nats, max |logit difference|, mean negative
log-likelihood of the reference tokens; and the encoder output's max |difference| and minimum
cosine similarity, separately for speech frames and padding frames. Needs the `convert` extra.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from indic_whisper_mlx.config import VARIANTS, ModelSpec
from indic_whisper_mlx.convert import dimensions, download_source, mlx_weights
from indic_whisper_mlx.data import iter_clips, load_meta
from indic_whisper_mlx.score import normalize


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def run(spec: ModelSpec, ids: list[str], out: Path, device: str | None = None) -> dict:
    import mlx.core as mx
    import torch
    from mlx.utils import tree_unflatten
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.load_models import load_model
    from mlx_whisper.tokenizer import get_tokenizer
    from mlx_whisper.whisper import ModelDimensions, Whisper, sinusoids
    from transformers import WhisperForConditionalGeneration

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    lang = spec.language
    source = download_source(spec.source, spec.revision, spec.weights_file)
    pt = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    dims = dimensions(pt.config)
    fp32 = Whisper(ModelDimensions(**dims), mx.float32)
    fp32.update(tree_unflatten(list(mlx_weights(pt.state_dict(), dims, mx.float32).items())))
    mx.eval(fp32.parameters())
    pt = pt.to(device).eval()
    variants = {"mlx-fp32": fp32}
    folders = {f"mlx-{v}": spec.model_dir(v) for v in VARIANTS if spec.model_dir(v).is_dir()}
    variants |= {name: load_model(str(folder), mx.float16) for name, folder in folders.items()}
    sinusoid = load_model(str(folders["mlx-fp16"]), mx.float16)
    sinusoid.encoder._positional_embedding = sinusoids(
        dims["n_audio_ctx"], dims["n_audio_state"]).astype(mx.float16)
    variants["mlx-fp16-sinusoid"] = sinusoid

    tokenizer = get_tokenizer(fp32.is_multilingual, num_languages=fp32.num_languages,
                              language=lang.code, task="transcribe")
    prompt = list(tokenizer.sot_sequence_including_notimestamps)
    refs = {m["id"]: normalize(m["normalized"], strip_tags=True) for m in load_meta(lang)}
    n_ctx = dims["n_text_ctx"]

    inputs_ = ("zero", "silence")
    names = [*variants, "pytorch-fp32"]

    def blank(name: str) -> dict:
        if name == "pytorch-fp32":
            return {"positions": 0, "nll_sum": 0.0}
        return {"positions": 0, "agree": 0, "kl_sum": 0.0, "max_logit_diff": 0.0,
                "nll_sum": 0.0, "enc_speech_max_diff": 0.0, "enc_speech_min_cos": 1.0,
                "enc_pad_max_diff": 0.0, "enc_pad_min_cos": 1.0}

    stats = {inp: {name: blank(name) for name in names} for inp in inputs_}
    t0 = time.perf_counter()
    n = 0
    for clip in iter_clips(lang, ids):
        ref = refs[clip["id"]]
        if not ref:
            continue
        text_tokens = tokenizer.encode(" " + ref)
        tokens = (prompt + text_tokens + [tokenizer.eot])[:n_ctx]
        targets = np.array(tokens[len(prompt):])  # what each position from the last prompt
        inputs = tokens[:-1]                      # token onward should predict
        first = len(prompt) - 1
        idx = np.arange(len(targets))

        full = log_mel_spectrogram(clip["audio"], n_mels=dims["n_mels"], padding=N_SAMPLES)
        content = full.shape[0] - N_FRAMES
        speech = (min(content, N_FRAMES) + 1) // 2  # encoder frames covering speech (stride 2)
        mels = {"zero": pad_or_trim(full[:content], N_FRAMES, axis=-2),
                "silence": full[:N_FRAMES]}
        for inp, mel in mels.items():
            mel_np = np.array(mel.astype(mx.float32))
            with torch.no_grad():
                feats = torch.from_numpy(mel_np.T[None].copy()).to(device)
                enc_pt = pt.model.encoder(feats).last_hidden_state
                logits_pt = pt(encoder_outputs=(enc_pt,),
                               decoder_input_ids=torch.tensor([inputs], device=device)).logits
            enc_pt = enc_pt[0].float().cpu().numpy()
            lg_pt = logits_pt[0, first:].float().cpu().numpy()
            lp_pt = _log_softmax(lg_pt)
            st = stats[inp]
            st["pytorch-fp32"]["positions"] += len(targets)
            st["pytorch-fp32"]["nll_sum"] += float(-lp_pt[idx, targets].sum())
            top_pt = lp_pt.argmax(axis=-1)
            p_pt = np.exp(lp_pt)
            for name, model in variants.items():
                dtype = mx.float32 if name == "mlx-fp32" else mx.float16
                enc = model.encoder(mel[None].astype(dtype))
                logits = model.decoder(mx.array([inputs]), enc)[0]
                enc_np = np.array(enc[0].astype(mx.float32))
                lg = np.array(logits[0, first:].astype(mx.float32))
                lp = _log_softmax(lg)
                s = st[name]
                s["positions"] += len(targets)
                s["agree"] += int((lp.argmax(axis=-1) == top_pt).sum())
                s["kl_sum"] += float((p_pt * (lp_pt - lp)).sum())
                s["max_logit_diff"] = max(s["max_logit_diff"], float(np.abs(lg - lg_pt).max()))
                s["nll_sum"] += float(-lp[idx, targets].sum())
                diff = np.abs(enc_np - enc_pt).max(axis=-1)
                cos = (enc_np * enc_pt).sum(-1) / (np.linalg.norm(enc_np, axis=-1)
                                                    * np.linalg.norm(enc_pt, axis=-1))
                for part, sl in (("speech", slice(0, speech)), ("pad", slice(speech, None))):
                    if diff[sl].size:
                        s[f"enc_{part}_max_diff"] = max(s[f"enc_{part}_max_diff"],
                                                        float(diff[sl].max()))
                        s[f"enc_{part}_min_cos"] = min(s[f"enc_{part}_min_cos"],
                                                       float(cos[sl].min()))
        n += 1
        if n % 50 == 0:
            print(f"{n} clips ({time.perf_counter() - t0:.0f} s)", flush=True)

    summary = {"clips": n, "device": device, "reference": "normalized (teacher-forced)",
               "model": f"{spec.source}@{spec.revision}", "inputs": {}}
    for inp in inputs_:
        rows = {}
        for name, s in stats[inp].items():
            row = {"positions": s["positions"],
                   "ref_nll_per_token": round(s["nll_sum"] / s["positions"], 5)}
            if name != "pytorch-fp32":
                row.update({
                    "top1_agreement_pct": round(100 * s["agree"] / s["positions"], 3),
                    "mean_kl_nats": round(s["kl_sum"] / s["positions"], 6),
                    "max_abs_logit_diff": round(s["max_logit_diff"], 4),
                    "encoder_speech_max_abs_diff": round(s["enc_speech_max_diff"], 4),
                    "encoder_speech_min_cosine": round(s["enc_speech_min_cos"], 6),
                    "encoder_padding_max_abs_diff": round(s["enc_pad_max_diff"], 4),
                    "encoder_padding_min_cosine": round(s["enc_pad_min_cos"], 6),
                })
            rows[name] = row
        summary["inputs"][inp] = rows
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
