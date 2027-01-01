# whisper-tamil-small-mlx

Whisper models fine-tuned for Indian languages, converted to run natively on Apple Silicon with
[MLX](https://github.com/ml-explore/mlx), and every one tested the same way, on speech it
wasn't trained on.

**The models aren't mine.** Each one is its author's work, and its card says so in the first
lines. The Tamil models are [Vasista Sai Lodagala](https://huggingface.co/vasista22)'s (Speech
Lab, IIT Madras). This repo converts them to mlx-whisper's format and measures what the
conversion gives you: accuracy, speed, memory and size.

<!-- MODELS -->
## Models

WER and CER in % on the IndicVoices validation split of each language (lower is better), float16, recommended settings. Real-time factor: processing time ÷ audio length on an Apple M5, from one back-to-back session per language.

| Language | Size | MLX conversion | Original | WER | CER | Real-time factor | Weights | 8-bit |
|---|---|---|---|---|---|---|---|---|
| Tamil | small | [abysss2/whisper-tamil-small-mlx](https://huggingface.co/abysss2/whisper-tamil-small-mlx) | [vasista22/whisper-tamil-small](https://huggingface.co/vasista22/whisper-tamil-small) | 62.94 | 28.76 | 0.076 | 0.48 GB | [0.26 GB](https://huggingface.co/abysss2/whisper-tamil-small-mlx-8bit) |
| Tamil | medium | [abysss2/whisper-tamil-medium-mlx](https://huggingface.co/abysss2/whisper-tamil-medium-mlx) | [vasista22/whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium) | 59.38 | 26.07 | 0.199 | 1.53 GB | [0.82 GB](https://huggingface.co/abysss2/whisper-tamil-medium-mlx-8bit) |
<!-- /MODELS -->

## What every model goes through

One command, `uv run iwm run configs/<language>-<size>.toml`, does each step and skips the ones
already done:

1. **Rule check.** The licence on the original card must match the config (someone read it),
   and the model must predate the benchmark. IndicVoices came out in 2024, so a model updated
   after 2023 could have trained on it, and the test wouldn't be clean.
2. **Conversion** to mlx-whisper's format, float16. The changes are listed in each card and in
   `convert.py`: parameter names, two transposed convolution weights, float16, the tied output
   layer dropped, the trained position table kept.
3. **8-bit and 4-bit versions,** which must pass a bar set before testing: at most +0.5 WER
   points against float16 on the same clips, and no more loops or hangs. A version that fails
   is reported in the float16 card and not released.
4. **Benchmark** on the full IndicVoices validation split of the language, with decoding
   settings that avoid mlx-whisper's loops and hangs on these languages.
5. **Parity with the original:** the PyTorch original and the conversion on the same 500 clips
   with the same input, and a teacher-forced check of next-token agreement.
6. **Speed session:** every model of the language timed back to back on the same clips, because
   speeds measured on different days differ by up to 20%.
7. **Cards,** rendered from the results files, so no number is typed by hand.

Scoring: Unicode NFC, zero-width characters removed, punctuation to spaces, Latin lowercased,
tags removed from the reference; corpus-level WER and CER with [jiwer](https://github.com/jitsi/jiwer);
95% intervals from a paired bootstrap over speakers. The details are in `score.py` and in each
language's `results/<language>/report.md`.

## Use a model

```sh
pip install mlx-whisper   # also needs ffmpeg
```

```python
import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio

audio = load_audio("clip.wav")
seconds = len(audio) / SAMPLE_RATE
text = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="abysss2/whisper-tamil-small-mlx",
    language="ta",
    temperature=0.0,
    condition_on_previous_text=False,
    sample_len=min(445, int(24 + 25 * min(seconds, 30))),
)["text"]
```

Each card explains these settings. The token cap's slope (25 here) is set per language,
because scripts use very different numbers of Whisper tokens per second of speech.

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/). IndicVoices is gated on Hugging Face: accept
its terms and run `hf auth login` first.

```sh
uv sync --extra convert          # torch and transformers, for converting and the parity check
uv run iwm check tamil-small     # licence, date, existing MLX versions
uv run iwm run tamil-small       # everything; hours of GPU time, resumable
uv run iwm score tamil           # results/tamil/summary.json and report.md
uv run pytest                    # tests: a tiny random Whisper and synthetic audio, no downloads
```

`results/<language>/clips/` holds each model's per-clip outputs (clip ids, transcripts, timings,
decode logs), never audio or references, so the numbers can be rescored by anyone with access to
IndicVoices.

## Layout

| Path | What |
|---|---|
| `configs/` | one TOML file per model (source, pinned revision, licence, author), plus the baselines |
| `src/indic_whisper_mlx/` | conversion, decoding settings, benchmark, scoring, report, cards, the pipeline |
| `cards/` | card templates, and short hand-checked notes per model |
| `results/<language>/` | per-clip outputs, `summary.json`, `report.md` |
| `scripts/` | one-off scripts, kept for the record |

The Tamil medium conversion was published first, from
[whisper-tamil-medium-mlx](https://github.com/Abishek-V/whisper-tamil-medium-mlx). This tool
reproduces it exactly (the same weights byte for byte, the same scores, the same transcripts),
so its results are included here for comparison.

## Licence

Code: Apache-2.0. Each model keeps its original licence (so far, all Apache-2.0). The base
model is [OpenAI Whisper](https://github.com/openai/whisper) (MIT). Benchmark data:
[IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) by AI4Bharat, CC BY 4.0.
