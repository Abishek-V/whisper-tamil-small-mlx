#!/bin/sh
# After scripts/early_tamil_small.sh: the regression check that needs the GPU, then Tamil
# small's parity run, teacher-forced check and speed session. One GPU job at a time.
set -e
cd "$(dirname "$0")/.."
while ! grep -q "^== done" logs/early_tamil_small.log; do sleep 60; done
echo "== regression: medium fp16 on the sample, new tool $(date '+%Y-%m-%d %H:%M:%S')"
uv run iwm bench tamil-medium --sample --out scratchpad/regression/medium-fp16-stable.jsonl
uv run python scripts/check_reproduces.py scratchpad/regression/medium-fp16-stable.jsonl \
    results/tamil/clips/medium-fp16-stable.jsonl 500
echo "== parity small $(date '+%Y-%m-%d %H:%M:%S')"
uv run iwm parity tamil-small
echo "== numeric small $(date '+%Y-%m-%d %H:%M:%S')"
uv run iwm numeric tamil-small
echo "== speed session small $(date '+%Y-%m-%d %H:%M:%S')"
uv run iwm speed tamil small-fp16-stable small-8bit-stable small-4bit-stable \
    medium-fp16-stable medium-8bit-stable turbo-stable small-pytorch-fp32 --session small
echo "== done $(date '+%Y-%m-%d %H:%M:%S')"
