"""AI4Bharat IndicVoices (CC BY 4.0), validation split of one language.

The dataset is gated on Hugging Face: accept its terms there and log in (`hf auth login`)
before the first download. Validation split sizes at the pinned revision (decimal MB):
Tamil 478 MB (456 MiB), Hindi 518 MB, Telugu 345 MB, Kannada 425 MB, Gujarati 334 MB.
"""

from __future__ import annotations

import io
import random
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

import numpy as np

from indic_whisper_mlx.languages import Language

REPO = "ai4bharat/IndicVoices"
REVISION = "c96f9088f138cf89d419da7e8e643e1f05c00a87"  # pinned 2026-12-24
SAMPLE_RATE = 16_000

META_COLUMNS = [
    "normalized",
    "verbatim",
    "duration",
    "scenario",
    "task_name",
    "speaker_id",
    "gender",
    "age_group",
    "area",
    "district",
]
# Columns scoring can't do without; the others are kept if present.
REQUIRED_COLUMNS = ("normalized", "verbatim", "duration", "scenario", "speaker_id")
DURATION_BUCKETS = [(0, 2, "<2 s"), (2, 5, "2–5 s"), (5, 10, "5–10 s"), (10, 20, "10–20 s"),
                    (20, 31, "20–30 s")]

# Tests point this at a folder of synthetic parquet files (see tests/synthetic.py).
LOCAL_ROOT: Path | None = None


def bucket(seconds: float) -> str:
    for lo, hi, name in DURATION_BUCKETS:
        if lo <= seconds < hi:
            return name
    raise ValueError(f"no bucket for {seconds} s")


def pattern(lang: Language) -> str:
    return f"{lang.folder}/valid-*.parquet"


def parquet_files(lang: Language) -> list[Path]:
    if LOCAL_ROOT is not None:
        root = LOCAL_ROOT
    else:
        from huggingface_hub import snapshot_download

        kwargs = {"repo_type": "dataset", "revision": REVISION,
                  "allow_patterns": [pattern(lang)]}
        try:
            root = snapshot_download(REPO, local_files_only=True, **kwargs)
        except Exception:  # not cached yet: download (needs the gated terms accepted)
            root = snapshot_download(REPO, **kwargs)
    files = sorted(Path(root).glob(pattern(lang)))
    if not files:
        raise FileNotFoundError(f"no {pattern(lang)} in {root}")
    return files


def clip_id(audio_struct: dict) -> str:
    """The clip's file name in IndicVoices, e.g. `3096224744085317_chunk_1.flac`."""
    return audio_struct["path"]


@cache
def _load_meta(lang: Language, root: Path | None) -> tuple[dict, ...]:
    import pyarrow.parquet as pq

    rows = []
    for f in parquet_files(lang):
        names = set(pq.ParquetFile(f).schema_arrow.names)
        missing = [c for c in ("audio_filepath", *REQUIRED_COLUMNS) if c not in names]
        if missing:
            raise RuntimeError(f"{f.name}: missing columns {missing}")
        columns = [c for c in META_COLUMNS if c in names]
        table = pq.read_table(f, columns=["audio_filepath", *columns])
        paths = table.column("audio_filepath").combine_chunks().field("path").to_pylist()
        for path, row in zip(paths, table.drop(["audio_filepath"]).to_pylist(), strict=True):
            rows.append({"id": path, **row})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError("clip ids are not unique")
    return tuple(rows)


def load_meta(lang: Language) -> list[dict]:
    """Every clip's id and metadata (no audio), in dataset order."""
    return [dict(r) for r in _load_meta(lang, LOCAL_ROOT)]


def decode_audio(data: bytes) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sr}")
    return audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]


def iter_clips(lang: Language, ids: Iterable[str] | None = None) -> Iterator[dict]:
    """Yield {id, audio (float32, 16 kHz mono), duration, scenario} in dataset order,
    only for `ids` if given."""
    import pyarrow.parquet as pq

    wanted = set(ids) if ids is not None else None
    for f in parquet_files(lang):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64, columns=["audio_filepath", "duration",
                                                              "scenario"]):
            for row in batch.to_pylist():
                cid = clip_id(row["audio_filepath"])
                if wanted is not None and cid not in wanted:
                    continue
                yield {
                    "id": cid,
                    "audio": decode_audio(row["audio_filepath"]["bytes"]),
                    "duration": row["duration"],
                    "scenario": row["scenario"],
                }


def stratified_sample(meta: list[dict], n: int, seed: int = 0) -> list[str]:
    """`n` clip ids drawn in proportion to each (scenario, duration bucket) cell, fixed seed."""
    cells: dict[tuple[str, str], list[str]] = {}
    for r in meta:
        cells.setdefault((r["scenario"], bucket(r["duration"])), []).append(r["id"])
    rng = random.Random(seed)
    total = len(meta)
    picked: list[str] = []
    # Largest-remainder allocation so the cell sizes add up to exactly n.
    quotas = {k: n * len(v) / total for k, v in sorted(cells.items())}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True)[: n - sum(
            alloc.values())]:
        alloc[k] += 1
    for k in sorted(cells):
        picked += rng.sample(sorted(cells[k]), alloc[k])
    order = {r["id"]: i for i, r in enumerate(meta)}
    return sorted(picked, key=order.__getitem__)
