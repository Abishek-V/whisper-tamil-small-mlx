"""Copy the Tamil medium release's per-clip outputs into this repo's layout (DECISIONS P5).

Source: ../whisper-tamil-mlx/results (published with abysss2/whisper-tamil-medium-mlx). Only
model outputs are copied (clip ids, transcripts, timings, decode logs), never references or
audio. They count here only because this tool reproduces that release exactly: the same
weights byte for byte, the same scores when rescored, and the same transcripts when rerun on
the 500-clip sample (JOURNAL.md, Phase 1 regression).
"""

import shutil
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "../whisper-tamil-mlx/results")
DST = Path("results/tamil")
COPIES = {
    "clips/fp16-stable": "clips/medium-fp16-stable",
    "clips/8bit-stable": "clips/medium-8bit-stable",
    "clips/4bit-stable": "clips/medium-4bit-stable",
    "clips/fp16-default": "clips/medium-fp16-default",
    "clips/turbo-stable": "clips/turbo-stable",
    "clips/pytorch-fp32-sample500": "parity/medium-pytorch-fp32",
    "settings/turbo-default": "sample500/turbo-default",
}
for src, dst in COPIES.items():
    for ext in (".jsonl", ".meta.json"):
        a, b = SRC / f"{src}{ext}", DST / f"{dst}{ext}"
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a, b)
        print(f"{a} -> {b}")
