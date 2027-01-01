# IndicVoices Tamil (validation) results

Clips in split: 5276; runs scored on 5276 (WER and CER leave out clips whose reference is empty). WER/CER in %, against the `normalized` reference unless marked verbatim. Outputs scored after the loop cleanup unless marked raw. Loop: a 1–4 word phrase repeated ≥4 times back to back (and not in the reference), or a window whose kept decode hit the token cap. Hang: one clip >10 s. Differences are computed before rounding; 95% intervals come from a paired bootstrap over speakers. Real-time factors in the first table come from different sessions: compare speeds only within a speed session (below).

| run | WER | CER | WER verbatim | RTF | median s/clip | p95 s | max s | loops | hangs | MLX peak GB | weights GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medium-4bit-stable | 60.46 | 26.84 | 56.92 | 0.127 | 0.62 | 1.51 | 3.1 | 29 | 0 | 1.15 | 0.44 |
| medium-8bit-stable | 59.35 | 26.02 | 56.04 | 0.162 | 0.78 | 1.98 | 4.0 | 18 | 0 | 1.53 | 0.82 |
| medium-fp16-default | 61.24 | 28.86 | 58.16 | 0.667 | 1.02 | 19.55 | 29.6 | 144 | 840 | 2.24 | 1.53 |
| medium-fp16-stable | 59.38 | 26.07 | 56.08 | 0.197 | 0.93 | 2.54 | 5.3 | 19 | 0 | 2.24 | 1.53 |
| small-4bit-stable | 65.22 | 30.88 | 62.20 | 0.057 | 0.27 | 0.75 | 1.4 | 130 | 0 | 0.97 | 0.14 |
| small-8bit-stable | 63.00 | 28.82 | 60.18 | 0.063 | 0.29 | 0.82 | 2.1 | 120 | 0 | 1.06 | 0.26 |
| small-fp16-stable | 62.94 | 28.76 | 60.10 | 0.076 | 0.35 | 1.04 | 2.4 | 125 | 0 | 1.23 | 0.48 |
| turbo-stable | 89.35 | 52.47 | 90.17 | 0.149 | 0.69 | 1.83 | 6.6 | 964 | 0 | 2.19 | 1.61 |

Without the cleanup (raw output): medium-4bit-stable WER 60.79, CER 26.95, WER verbatim 57.26; medium-8bit-stable WER 59.45, CER 26.02, WER verbatim 56.16; medium-fp16-default WER 61.33, CER 28.86, WER verbatim 58.25; medium-fp16-stable WER 59.49, CER 26.06, WER verbatim 56.19; small-4bit-stable WER 65.70, CER 31.11, WER verbatim 62.69; small-8bit-stable WER 63.29, CER 28.92, WER verbatim 60.47; small-fp16-stable WER 63.22, CER 28.86, WER verbatim 60.38; turbo-stable WER 106.37, CER 59.82, WER verbatim 107.22.

## By scenario (WER / CER)

| run | Conversation (2990 clips, 24894 words) | Extempore (1999 clips, 37458 words) | Read (284 clips, 2822 words) |
|---|---|---|---|
| medium-4bit-stable | 66.87 / 32.58 | 58.41 / 24.71 | 31.04 / 7.95 |
| medium-8bit-stable | 65.73 / 31.67 | 57.29 / 23.93 | 30.26 / 7.53 |
| medium-fp16-default | 66.84 / 33.50 | 59.67 / 27.46 | 32.64 / 9.26 |
| medium-fp16-stable | 65.82 / 31.75 | 57.31 / 23.95 | 30.19 / 7.50 |
| small-4bit-stable | 73.04 / 37.56 | 62.26 / 28.29 | 35.36 / 10.61 |
| small-8bit-stable | 70.80 / 35.49 | 60.11 / 26.17 | 32.57 / 9.43 |
| small-fp16-stable | 70.73 / 35.37 | 60.06 / 26.12 | 32.49 / 9.66 |
| turbo-stable | 92.05 / 56.40 | 87.79 / 51.03 | 86.18 / 39.24 |

## By clip duration (WER / CER)

| run | <2 s (1725 clips, 4374 words) | 2–5 s (1071 clips, 8506 words) | 5–10 s (1537 clips, 23842 words) | 10–20 s (851 clips, 24496 words) | 20–30 s (89 clips, 3956 words) |
|---|---|---|---|---|---|
| medium-4bit-stable | 67.44 / 37.87 | 63.63 / 30.76 | 59.81 / 25.25 | 59.73 / 26.53 | 54.32 / 21.52 |
| medium-8bit-stable | 66.07 / 36.70 | 62.81 / 30.04 | 58.44 / 24.12 | 58.72 / 25.73 | 53.74 / 22.71 |
| medium-fp16-default | 66.32 / 36.99 | 62.90 / 30.15 | 59.71 / 25.37 | 61.04 / 29.60 | 62.46 / 36.49 |
| medium-fp16-stable | 66.07 / 36.72 | 62.93 / 30.17 | 58.44 / 24.12 | 58.79 / 25.78 | 53.74 / 22.76 |
| small-4bit-stable | 82.37 / 53.59 | 70.19 / 35.30 | 63.50 / 28.25 | 63.25 / 29.77 | 58.11 / 26.68 |
| small-8bit-stable | 80.06 / 50.89 | 68.02 / 33.06 | 61.27 / 26.58 | 60.97 / 27.59 | 56.32 / 23.78 |
| small-fp16-stable | 79.70 / 50.50 | 68.26 / 33.40 | 61.27 / 26.60 | 60.82 / 27.37 | 56.17 / 23.66 |
| turbo-stable | 102.45 / 85.47 | 90.83 / 54.26 | 88.44 / 46.20 | 87.16 / 51.51 | 90.72 / 66.66 |

## Output checks

| run | sub / del / ins | fallback clips | empty outputs | with digits | with Latin | other script | loops (repeat / cap) | capped decodes later retried |
|---|---|---|---|---|---|---|---|---|
| medium-4bit-stable | 26690 / 11957 / 755 | 0 | 0 | 0 | 0 | 0 | 22 / 19 | 0 |
| medium-8bit-stable | 26355 / 11560 / 763 | 0 | 0 | 0 | 0 | 0 | 16 / 5 | 0 |
| medium-fp16-default | 26071 / 13084 / 757 | 1007 | 0 | 2 | 0 | 0 | 14 / 133 | 171 |
| medium-fp16-stable | 26356 / 11585 / 762 | 0 | 0 | 0 | 0 | 0 | 17 / 5 | 0 |
| small-4bit-stable | 27994 / 13474 / 1036 | 0 | 2 | 6 | 1 | 0 | 40 / 114 | 0 |
| small-8bit-stable | 27677 / 12280 / 1102 | 0 | 0 | 6 | 1 | 0 | 39 / 101 | 0 |
| small-fp16-stable | 27739 / 12161 / 1122 | 0 | 0 | 7 | 2 | 0 | 40 / 107 | 0 |
| turbo-stable | 36185 / 20120 / 1927 | 0 | 269 | 217 | 345 | 323 | 646 / 886 | 0 |

## Gate (WER at most +0.5 points vs the same size's float16, no more loops or hangs)

| variant | WER diff (points) | 95% CI | loops fp16→q | hangs fp16→q | pass |
|---|---|---|---|---|---|
| medium-8bit-stable | -0.04 | [-0.08, +0.00] | 19→18 | 0→0 | yes |
| medium-4bit-stable | +1.07 | [+0.85, +1.27] | 19→29 | 0→0 | no |
| small-8bit-stable | +0.06 | [-0.05, +0.17] | 125→120 | 0→0 | yes |
| small-4bit-stable | +2.27 | [+1.99, +2.57] | 125→130 | 0→0 | no |

## Paired comparisons (WER of the run minus WER of the other)

- medium-fp16-default − medium-fp16-stable: +1.86 points, 95% CI [+1.48, +2.24]
- medium-fp16-stable − small-fp16-stable: -3.56 points, 95% CI [-4.03, -3.14]
- small-fp16-stable − medium-fp16-stable: +3.56 points, 95% CI [+3.14, +4.03]
- turbo-stable − medium-fp16-stable: +29.96 points, 95% CI [+28.78, +31.32]
- turbo-stable − small-fp16-stable: +26.41 points, 95% CI [+25.17, +27.76]

Clips where turbo-stable wrote only Tamil script (4504): turbo-stable WER 88.11, medium-fp16-stable 59.97 (+28.14 points, 95% CI [+27.15, +29.23]).

Clips where turbo-stable wrote only Tamil script (4504): turbo-stable WER 88.11, small-fp16-stable 63.38 (+24.74 points, 95% CI [+23.66, +25.86]).

## PyTorch original vs MLX float16, medium (500 clips, stratified sample)

| | WER | CER | loops | raw WER |
|---|---|---|---|---|
| PyTorch fp32 (transformers) | 57.96 | 25.43 | 2 | 57.93 |
| MLX fp16 (this conversion) | 57.94 | 25.46 | 2 | 57.91 |

Identical normalised outputs: 484 of 500. MLX − PyTorch: -0.02 WER points, 95% CI [-0.11, +0.06].

## PyTorch original vs MLX float16, small (500 clips, stratified sample)

| | WER | CER | loops | raw WER |
|---|---|---|---|---|
| PyTorch fp32 (transformers) | 62.64 | 28.83 | 12 | 62.96 |
| MLX fp16 (this conversion) | 62.65 | 28.87 | 11 | 62.98 |

Identical normalised outputs: 472 of 500. MLX − PyTorch: +0.02 WER points, 95% CI [-0.12, +0.15].

## Extra runs on the 500-clip sample (against the stable run, same clips)

| run | WER | stable WER | Δ (95% CI) | loops | stable loops | hangs | fallback clips |
|---|---|---|---|---|---|---|---|
| small-fp16-default | 70.15 | 62.65 | +7.49 [+5.28, +9.86] | 11 | 11 | 0 | 104 |
| turbo-default | 110.13 | 87.22 | +22.91 [+13.54, +34.06] | 119 | 95 | 141 | 273 |

## Speed session small (500 clips, back to back)

| run | RTF | median s | p95 s | max s | memory peak GB | same text as full run |
|---|---|---|---|---|---|---|
| medium-8bit-stable | 0.161 | 0.76 | 2.00 | 3.7 | 1.52 | 500 |
| medium-fp16-stable | 0.199 | 0.91 | 2.58 | 4.9 | 2.23 | 500 |
| small-4bit-stable | 0.051 | 0.25 | 0.65 | 1.2 | 0.97 | 500 |
| small-8bit-stable | 0.061 | 0.29 | 0.79 | 1.7 | 1.05 | 500 |
| small-fp16-stable | 0.076 | 0.35 | 1.01 | 1.8 | 1.23 | 500 |
| small-pytorch-fp32 | 0.180 | 0.90 | 1.96 | 3.5 | 0.97 | — |
| turbo-stable | 0.158 | 0.73 | 1.84 | 4.1 | 2.19 | 500 |

## Clips with an empty reference (not scored): what each run wrote

- medium-4bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- medium-8bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- medium-fp16-default: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- medium-fp16-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- small-4bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “சித்தி”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “மு”
- small-8bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இதுதொடர்பான விசாரணையை பிரதமர் திரு”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- small-fp16-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இதுதொடர்பான விசாரணையை பிரதமர் திரு”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- turbo-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “நான் விடம் விடம்”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “வா”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “நான் வார்க்கிறேன்”
