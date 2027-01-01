#!/bin/sh
# Tamil small's long runs, started before the new tool was ready (DECISIONS A1). They use the
# published Tamil release's code (../whisper-tamil-mlx, the same scoring and decoding), whose
# only Tamil-medium-specific parts are defaults that these commands override. The new tool must
# later reproduce these transcripts exactly before they count.
# One run at a time, never two on the GPU at once. Resumable.
set -e
cd "$(dirname "$0")/.."
WTM=../whisper-tamil-mlx/.venv/bin/wtm
C=results/tamil/clips
for v in fp16 8bit 4bit; do
    case $v in fp16) m=models/whisper-tamil-small-mlx ;; *) m=models/whisper-tamil-small-mlx-$v ;; esac
    echo "== small-$v-stable $(date '+%Y-%m-%d %H:%M:%S')"
    $WTM bench --model "$m" --decode stable --out "$C/small-$v-stable.jsonl"
done
echo "== small-fp16-default (500-clip sample) $(date '+%Y-%m-%d %H:%M:%S')"
$WTM bench --model models/whisper-tamil-small-mlx --decode default --ids results/tamil/sample500.txt \
    --out results/tamil/sample500/small-fp16-default.jsonl
echo "== done $(date '+%Y-%m-%d %H:%M:%S')"
