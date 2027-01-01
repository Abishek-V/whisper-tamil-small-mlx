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
{v[extra_tags]}- whisper-{m[size]}
model-index:
- name: {v[repo]}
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
      value: {v[run][wer]:.2f}
      name: WER (normalized reference; see the card for settings)
    - type: cer
      value: {v[run][cer]:.2f}
      name: CER
---

# {v[repo]}

{v[headline]}

This is my {v[kind]} of [{m[source]}]({m[source_url]}) by {m[author]} ({m[lab]}). The
model and its training are theirs. {v[did]} <!--NOTE:why_made-->

<!--NOTE:links-->

<!--NOTE:glance-->

## Quick start

```sh
pip install mlx-whisper   # reading audio files also needs ffmpeg: brew install ffmpeg
```

```python
import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio

audio = load_audio("clip.wav")
seconds = len(audio) / SAMPLE_RATE
text = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="{v[repo_id]}",
    language="{m[code]}",
    temperature=0.0,
    condition_on_previous_text=False,
    sample_len=min(445, int(24 + {m[tps]} * min(seconds, 30))),
)["text"]
```

The last three settings matter; "Why these settings" below explains them. It runs with
mlx-whisper 0.4.3 and MLX 0.33.0 on a Mac with Apple Silicon. On an M5 with 24 GB it used about
{v[run][mlx_peak_gb]:.1f} GB of memory. Code, scripts and per-clip results are on
[GitHub]({m[github]}).

## Good for

<!--NOTE:good-->

## Not for

<!--NOTE:notfor-->

## The details

{v[details_intro]}

<!--NOTE:rest-->
