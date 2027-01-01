"""Synthetic stand-ins for the real inputs: a tiny random Whisper and IndicVoices-shaped
parquet files with generated audio. Nothing here is real speech or a real model."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

TINY = dict(d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128,
            num_mel_bins=80, vocab_size=51865, max_source_positions=1500,
            max_target_positions=448)


def tiny_whisper(seed: int = 0):
    """A randomly initialised transformers Whisper with the real vocabulary (so mlx-whisper's
    multilingual tokenizer applies) and tiny layers. Its position table is randomised too, so
    a conversion that dropped it would show."""
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(seed)
    model = WhisperForConditionalGeneration(WhisperConfig(**TINY)).eval()
    with torch.no_grad():
        model.model.encoder.embed_positions.weight.normal_(0, 0.02)
    return model


def write_dataset(root: Path, folder: str, texts: list[str], speakers: int = 3,
                  seed: int = 0) -> Path:
    """One parquet file shaped like IndicVoices' validation split: FLAC audio in an
    `audio_filepath` struct, references and metadata. Audio: tones of 1–4 s."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf

    rng = np.random.default_rng(seed)
    rows = []
    for i, text in enumerate(texts):
        seconds = float(rng.uniform(1.0, 4.0))
        t = np.arange(int(16_000 * seconds)) / 16_000
        audio = (0.1 * np.sin(2 * np.pi * (200 + 40 * i) * t)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, 16_000, format="FLAC")
        rows.append({
            "audio_filepath": {"bytes": buf.getvalue(), "path": f"clip{i:03d}.flac"},
            "normalized": text, "verbatim": text, "duration": len(audio) / 16_000,
            "scenario": ["Read", "Extempore", "Conversation"][i % 3],
            "task_name": "test", "speaker_id": f"spk{i % speakers}", "gender": "female",
            "age_group": "18-30", "area": "urban", "district": "test",
        })
    out = root / folder / "valid-00000-of-00001.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out)
    return out
