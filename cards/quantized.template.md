---
license: {m[licence]}
language:
- {m[code]}
base_model: {m[source]}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
library_name: mlx
tags:
- mlx
- whisper
- {m[lang]}
- apple-silicon
- {bits}-bit
- int{bits}
- whisper-{m[size]}
model-index:
- name: {qrepo}
  results:
  - task:
      type: automatic-speech-recognition
      name: Automatic Speech Recognition
    dataset:
      name: IndicVoices ({m[display]}, validation split)
      type: ai4bharat/IndicVoices
      config: {m[lang]}
      split: valid
    metrics:
    - type: wer
      value: {q[wer]:.2f}
      name: WER (normalized reference; see the card for settings)
    - type: cer
      value: {q[cer]:.2f}
      name: CER
---

# {qrepo}

**This is [{m[source]}]({m[source_url]}) by {m[author]}, converted to MLX and quantised to
{bits} bits.** The model, its training and its accuracy are theirs. This is just a smaller MLX
copy of [{m[repo_id]}](https://huggingface.co/{m[repo_id]}). That card has the full details:
credits, usage, the benchmark, and what was changed.

| | |
|---|---|
| Size | {q[weights_gb]:.2f} GB (float16 version: {fp16[weights_gb]:.2f} GB) |
| Quantisation | {bits}-bit, group size 64, every Linear and Embedding layer, made with MLX's `nn.quantize` from the float16 conversion. The encoder's position table stays float16. |
| Runs with | [mlx-whisper](https://pypi.org/project/mlx-whisper/) (tested with 0.4.3, MLX 0.33.0) |
| Licence | Apache-2.0, the same as the original (text in this repo's `LICENSE` file) |

## Use

The same as the float16 version, with this repo's name:

```python
import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio

audio = load_audio("clip.wav")  # 16 kHz mono float32 (needs ffmpeg)
seconds = len(audio) / SAMPLE_RATE
text = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="{m[hf_user]}/{qrepo}",
    language="{m[code]}",
    temperature=0.0,
    condition_on_previous_text=False,
    sample_len=min(445, int(24 + {m[tps]} * min(seconds, 30))),
)["text"]
```

**Audio:** any format ffmpeg reads (on a Mac: `brew install ffmpeg`). Tested on clips of up to
30 seconds.

**Hardware:** a Mac with Apple Silicon. Tested on an M5 with 24 GB. While it runs, this model
uses about {q[mlx_peak_gb]:.1f} GB of memory.

## Accuracy against the float16 version

Results on AI4Bharat's [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices)
{m[display]} validation split ({q[clips]:,} clips, {q[audio_hours]:.2f} hours, released after
the model, so it can't have been trained on it), with the same settings and machine as the
float16 card (Apple M5, 24 GB):

| | WER | CER | WER (verbatim) | Loops | Hangs |
|---|---|---|---|---|---|
| float16 | {fp16[wer]:.2f} | {fp16[cer]:.2f} | {fp16[wer_verbatim]:.2f} | {fp16[loops]} | {fp16[hangs]} |
| **{bits}-bit** | **{q[wer]:.2f}** | **{q[cer]:.2f}** | {q[wer_verbatim]:.2f} | {q[loops]} | {q[hangs]} |

The WER difference from float16 is {g[diff_points]:+.2f} points (computed before rounding),
with a 95% interval of {g[ci95][0]:+.2f} to {g[ci95][1]:+.2f}. The interval comes from a paired
bootstrap that resamples speakers. This version was released because it met the bar set before
testing: at most +0.5 WER points against float16, and no more loops or hangs.

<!--NOTE:quantized_speed-->

## Credits and licences

The same as [the float16 card](https://huggingface.co/{m[repo_id]}#credits-and-licences): the
model is {m[author]}'s (Apache-2.0), the base is OpenAI Whisper (MIT), the runtime is MLX and
mlx-whisper (MIT), and the benchmark data is AI4Bharat's IndicVoices
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Please credit and cite the original
authors.
