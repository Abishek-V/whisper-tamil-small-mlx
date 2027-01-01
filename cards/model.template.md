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
- whisper-{m[size]}
model-index:
- name: {m[repo]}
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
      value: {fp16[wer]:.2f}
      name: WER (normalized reference; see the card for settings)
    - type: cer
      value: {fp16[cer]:.2f}
      name: CER
---

# {m[repo]}

<!--NOTE:hook-->

**The model is {m[author]}'s** ({m[lab]}): its training and its accuracy are theirs. This repo
is just an MLX conversion of [{m[source]}]({m[source_url]}): same weights (cast to float16), no retraining.

<!--NOTE:intro-->

## Why use this version

<!--NOTE:why-->

## Use

```sh
pip install mlx-whisper   # also needs ffmpeg to read audio files
```

```python
import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio

audio = load_audio("clip.wav")  # any format ffmpeg reads; 16 kHz mono
seconds = len(audio) / SAMPLE_RATE
text = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="{m[repo_id]}",
    language="{m[code]}",
    temperature=0.0,                  # one greedy pass
    condition_on_previous_text=False,
    sample_len=min(445, int(24 + {m[tps]} * min(seconds, 30))),  # token cap per 30 s window
)["text"]
```

The three extra settings matter: [here's why](#recommended-settings-explained).

**Audio:** any format ffmpeg reads (on a Mac: `brew install ffmpeg`). Tested on clips of up to
30 seconds.

**Hardware:** a Mac with Apple Silicon. Tested on an M5 with 24 GB. While it runs, the float16
model uses about {fp16[mlx_peak_gb]:.1f} GB of memory.

| | |
|---|---|
| Size | {fp16[weights_gb]:.2f} GB, float16 ({m[params_m]}M parameters) |
| Runs with | [mlx-whisper](https://pypi.org/project/mlx-whisper/) (tested with 0.4.3, MLX 0.33.0) |
| Licence | Apache-2.0, the same as the original |
| Code, scripts and per-clip results | [{m[github]}]({m[github]}) |

## Is it right for you?

<!--NOTE:fit-->

<!--NOTE:sizes-->

---

*The rest of this card is the evidence: how the settings work, the full benchmark, and how
closely the conversion matches the original.*

## Recommended settings, explained

A plain `mlx_whisper.transcribe("clip.wav", path_or_hf_repo=..., language="{m[code]}")` works
too, but the three extra settings matter:

- **`temperature=0.0`: one greedy pass.** By default, mlx-whisper redoes a decode that looks
  repetitive or unlikely, at temperatures 0.2, 0.4, … up to 1.0. On a {dflt[clips]}-clip sample
  of the benchmark, default decoding redid {dflt[run][fallback_clips]} clips. The retry made
  {dflt[fallback_vs_stable][more_errors]} of them worse and
  {dflt[fallback_vs_stable][fewer_errors]} better, and the slowest clip took
  {dflt[run][seconds_max]:.1f} s (clips over 10 s: {dflt[run][hangs]}). Overall, WER on those clips was
  {dflt[run][wer]:.2f} with default decoding against {dflt[stable][wer]:.2f} with the
  recommended settings ({dflt[minus_stable][diff_points]:+.2f} points, 95% CI
  {dflt[minus_stable][ci95][0]:+.2f} to {dflt[minus_stable][ci95][1]:+.2f}).
- **`sample_len`: a token cap** of 24 tokens plus {m[tps]} per second of audio, at most 445 (the
  decoder holds 448 tokens, and the prompt takes 3). Normal speech fits easily: the model wrote
  a median {fp16[tokens_per_second_median]} tokens per second of audio (99th percentile
  {fp16[tokens_per_second_p99]}), and the longest output in the benchmark was
  {fp16[tokens_window_max]} tokens. A runaway loop is cut short. Without `sample_len`,
  mlx-whisper stops every window at 224 tokens, which would have cut off the end of
  {fp16[clips_over_default_cap]} benchmark clips.
- **`condition_on_previous_text=False`**, so a mistake in one 30-second window can't carry into
  the next. Every benchmark clip fits in one window, so this wasn't tested here.

The benchmark also runs each output through a small cleanup, `clean_transcript` in the GitHub
repo's `decoding.py`. It cuts a phrase of up to 4 words repeated more than twice in a row down to
two copies, and drops words in scripts other than {m[display]} and Latin. It's a safety net for
the rare runaway loop, and it changes little: it moved WER from
{fp16[raw_without_cleanup][wer]:.2f} to {fp16[wer]:.2f}.

Load the model through mlx-whisper (`transcribe` or `load_models.load_model`). The weights file
holds one extra entry, the encoder's trained position table
([why](#technical-notes)), and mlx-whisper 0.4.3 loads it.

## Smaller versions

<!--NOTE:quantised-->

## Benchmark: IndicVoices {m[display]}

The original card reports {m[original_scores]}. Those aren't used here, because FLEURS'
training and dev sets were part of the model's training data. Instead, this conversion was
tested on AI4Bharat's [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). It
was released in 2024, while the model was last updated in {m[revision_month]}, and it isn't in
the original's list of training data.

- **Data:** the {m[display]} validation split. {summary[dataset][clips]:,} clips (all 30 s or
  shorter), {summary[dataset][audio_hours]:.2f} hours, {summary[dataset][speakers]} speakers from
  {summary[dataset][districts]} districts. {summary[dataset][rural_clip_pct]:.0f}% of the clips
  are from rural speakers. Most of it is spontaneous, colloquial speech:
  {fp16[by_scenario][Conversation][clips]:,} conversation clips,
  {fp16[by_scenario][Extempore][clips]:,} extempore and only {fp16[by_scenario][Read][clips]:,}
  read (clips with a scorable reference).
- **Reference:** the `normalized` transcript, in standard written spelling. The `verbatim`
  transcript, which keeps the spoken forms, is scored too.
- **Scoring:** Unicode NFC on both sides, with zero-width characters removed, punctuation turned
  into spaces, Latin letters lowercased, and tags such as `<unintelligible>` removed from the
  reference. WER and CER are corpus-level ([jiwer](https://github.com/jitsi/jiwer)); CER counts
  code points, spaces included. The {m[empty_refs]} clips whose reference is empty after that
  are left out.
- **Machine:** Apple M5, 24 GB. One run at a time, with the model loaded and warmed up first.

<!--NOTE:main_table-->

<sub>WER and CER in %, lower is better. **Loop:** the output repeats a 1–4 word phrase 4 or more
times in a row (when the reference doesn't), or its decode ran into the token cap. **Hang:** one
clip took more than 10 s. Speeds are in [Speed and memory](#speed-and-memory), all measured in
one session.</sub>

<!--NOTE:why_high-->

- **Against whisper-large-v3-turbo:** turbo's WER minus this model's is
  {vs_turbo[diff_points]:+.2f} points (95% CI {vs_turbo[ci95][0]:+.2f} to {vs_turbo[ci95][1]:+.2f}). Some of turbo's errors are a matter of
  script: even with `language="{m[code]}"`, it wrote Latin letters in
  {turbo[outputs_with_latin]} outputs, digits in {turbo[outputs_with_digits]} and other scripts
  in {turbo[outputs_with_other_script]}. But that doesn't explain the gap. On the
  {so_turbo[clips]:,} clips where turbo wrote only {m[display]} script, it scored
  {so_turbo[wer]:.2f} against this model's {so_turbo[base_wer]:.2f}.
- **Turbo got its better setting.** The recommended settings switch off temperature fallback,
  which is Whisper's usual way out of a loop, so this could have been unfair to turbo. On the
  {turbo_dflt[clips]}-clip sample, turbo with mlx-whisper's default decoding did worse: WER
  {turbo_dflt[run][wer]:.2f} against {turbo_dflt[stable][wer]:.2f}
  ({turbo_dflt[minus_stable][diff_points]:+.2f} points, 95% CI
  {turbo_dflt[minus_stable][ci95][0]:+.2f} to {turbo_dflt[minus_stable][ci95][1]:+.2f}).
<!--NOTE:vs_other-->

### By kind of speech and by clip length (WER / CER)

<!--NOTE:breakdown-->

### Where it falls short

<!--NOTE:weak-->

### Speed and memory

<!--NOTE:speed-->

## Is it the same model?

The original was run in transformers (float32, on the Mac's GPU through MPS) on a stratified
sample of {parity[clips]} IndicVoices clips. Both models got the same input (mlx-whisper's
log-mel), greedy decoding and the same suppressed tokens (from {m[base]}'s generation config).

| {parity[clips]} clips, same Mac | Original (PyTorch, float32) | This conversion (MLX, float16) |
|---|---|---|
| WER / CER | {parity[pytorch_fp32][wer]:.2f} / {parity[pytorch_fp32][cer]:.2f} | {parity[mlx_fp16][wer]:.2f} / {parity[mlx_fp16][cer]:.2f} |
| Loops | {parity[pytorch_fp32][loops]} | {parity[mlx_fp16][loops]} |
| Real-time factor | {speed[orig][rtf]:.3f} | **{speed[fp16][rtf]:.3f}** ({speed[orig_over_fp16]:.1f}× faster) |
| Median / slowest clip (s) | {speed[orig][seconds_median]:.2f} / {speed[orig][seconds_max]:.1f} | {speed[fp16][seconds_median]:.2f} / {speed[fp16][seconds_max]:.1f} |
| Peak memory (measured differently: see the speed table) | {speed[orig][memory_peak_gb]:.2f} GB | {speed[fp16][memory_peak_gb]:.2f} GB |

- **Accuracy:** the difference is {parity[mlx_minus_pytorch][diff_points]:+.2f} WER points
  (95% CI {parity[mlx_minus_pytorch][ci95][0]:+.2f} to {parity[mlx_minus_pytorch][ci95][1]:+.2f}).
  {parity[identical_outputs]} of {parity[clips]} transcripts were identical. Greedy decoding
  magnifies tiny numerical differences: once one token differs, the rest of the transcript can
  go another way.
- **Next-token agreement:** fed the reference transcript token by token, the conversion picks
  the same next token as the original at
  {numeric[inputs][zero][mlx-fp16][top1_agreement_pct]:.2f}% of
  {numeric[inputs][zero][mlx-fp16][positions]:,} positions (mean KL divergence
  {numeric[inputs][zero][mlx-fp16][mean_kl_nats]:.1e} nats).
- **Speed:** both were timed in the same session as the rest of the speed table, each warmed up
  and with the GPU to itself. The comparison isn't equal by design: the original runs as
  published, in float32. PyTorch in float16 wasn't tested.
- **Reproducible:** the conversion script, run on the original at commit
  [`{m[revision_short]}`]({m[source_url]}/tree/{m[revision]}), gives this file. The SHA-256 of
  `weights.safetensors` is `{fp16[weights_sha256]}`.

### Technical notes

<details>
<summary>The position table and the quantised versions</summary>

- **Why the trained position table is kept.** mlx-whisper normally computes the encoder's
  positions as sinusoids, as OpenAI's Whisper does. This model's stored table differs from them
  (by at most {m[positions_diff]:.3f}), and that changes the encoder's output, most of all in
  the padding after a short clip, where position is the only signal. With computed positions,
  next-token agreement with the original falls from
  {numeric[inputs][zero][mlx-fp16][top1_agreement_pct]:.2f}% to
  {numeric[inputs][zero][mlx-fp16-sinusoid][top1_agreement_pct]:.2f}% (mean KL
  {numeric[inputs][zero][mlx-fp16][mean_kl_nats]:.1e} → {numeric[inputs][zero][mlx-fp16-sinusoid][mean_kl_nats]:.1e}
  nats). So the table is stored as `encoder._positional_embedding`, and mlx-whisper's loader uses
  it in place of the computed positions (checked with 0.4.3). A strict `Module.load_weights()`
  would reject the extra entry. If a later mlx-whisper ignored it, the model would fall back to
  computed positions.
- **Quantised versions.** In the next-token check, the 8-bit version agrees with the original at
  {numeric[inputs][zero][mlx-8bit][top1_agreement_pct]:.2f}% of positions, and the 4-bit at
  {numeric[inputs][zero][mlx-4bit][top1_agreement_pct]:.2f}%.

</details>

## What was changed

Starting from the original `pytorch_model.bin`:

1. Parameter names were changed from transformers' to mlx-whisper's.
2. The two encoder convolution weights were transposed from PyTorch's layout `(out, in, k)` to
   MLX's `(out, k, in)`.
3. float32 was converted to float16.
4. `proj_out.weight` was dropped. It is identical to the decoder's token embedding, which
   mlx-whisper reuses as its output layer (the script checks that they're equal).
5. The encoder's trained position table was kept, as `encoder._positional_embedding`.

Nothing else: same architecture, same tokenizer, no further training. The script is in the
[GitHub repo]({m[github]}).

## Credits and licences

- **Model:** [{m[source]}]({m[source_url]}), Apache-2.0, by {m[author]}, {m[lab]}. Fine-tuned
  on {m[training_data]} (see the original card).
- **Base model:** [OpenAI Whisper](https://github.com/openai/whisper), Copyright (c) 2022
  OpenAI, [MIT License](https://github.com/openai/whisper/blob/main/LICENSE). Radford et al.,
  *Robust Speech Recognition via Large-Scale Weak Supervision*, 2022.
- **Runtime:** [MLX and mlx-whisper](https://github.com/ml-explore), MIT, by Apple.
- **Benchmark data:** [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) by
  AI4Bharat, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Javed et al.,
  *IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages*,
  Findings of ACL 2024.
- **This conversion:** Apache-2.0 (the licence text is in this repo's `LICENSE` file). If you
  use the model, please credit and cite the original authors above.

```bibtex
@misc{{{m[bib_key]},
  author       = {{{m[author_bib]}}},
  title        = {{{m[source_name]}}},
  year         = {{{m[year]}}},
  howpublished = {{\url{{{m[source_url]}}}}},
  note         = {{{m[lab]}}}
}}
@inproceedings{{javed-etal-2024-indicvoices,
  title     = {{{{IndicVoices}}: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages}},
  author    = {{Javed, Tahir and Nawale, Janki and others}},
  booktitle = {{Findings of the Association for Computational Linguistics: ACL 2024}},
  pages     = {{10740--10782}},
  year      = {{2024}},
  doi       = {{10.18653/v1/2024.findings-acl.639}}
}}
@misc{{radford2022whisper,
  title  = {{Robust Speech Recognition via Large-Scale Weak Supervision}},
  author = {{Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and McLeavey, Christine and Sutskever, Ilya}},
  year   = {{2022}},
  eprint = {{2212.04356}},
  archivePrefix = {{arXiv}}
}}
```
