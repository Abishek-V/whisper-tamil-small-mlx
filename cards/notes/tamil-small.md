Hand-checked parts of the whisper-tamil-small-mlx card. Every number is a format field
filled from the results; the words around them were written after reading the outputs
(JOURNAL.md, "Reading Tamil small's errors"). Sections start with "## name".

## hook
**Tamil speech-to-text that runs entirely on your Mac: the small, fast version.**

General-purpose Whisper models struggle with Tamil. On everyday Tamil speech,
whisper-large-v3-turbo made {turbo[wer]:.0f} word errors for every 100 words.
[vasista22/whisper-tamil-small]({m[source_url]}), Whisper small fine-tuned for Tamil, made
{fp16[wer]:.0f}. It was published only for transformers, which mlx-whisper can't load. This is
that model, converted to run natively on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).

## intro
It is the smaller sibling of [{other[repo_id]}](https://huggingface.co/{other[repo_id]}):
{fp16[weights_gb]:.2f} GB against {other[run][weights_gb]:.2f} GB, and {speed[other16_over_fp16]:.1f}×
as fast, with more errors.

**Hear it first:** [listen to it next to the medium model and whisper-large-v3-turbo on 40 Tamil
clips](https://huggingface.co/spaces/abysss2/whisper-tamil-mlx-showcase), or [try it live on your
Mac](https://github.com/Abishek-V/whisper-tamil-mlx-showcase#try-it-on-your-mac).

## why
- **It matches the original, and runs faster.** On {parity[clips]} test clips it gave the same
  transcript as the original on {parity[identical_outputs]}, with the same accuracy (WER
  {parity[mlx_fp16][wer]:.2f} against {parity[pytorch_fp32][wer]:.2f}). On the same Mac it ran
  {speed[orig_over_fp16]:.1f}× faster.
- **Much better at Tamil than general Whisper models.** On {fp16[clips]:,} clips of real, mostly
  unscripted Tamil speech it had never heard in training, it made {fp16[wer]:.0f} word errors per
  100 words, against {turbo[wer]:.0f} for whisper-large-v3-turbo. It's a hard test, and
  [the benchmark](#benchmark-indicvoices-tamil) explains why both numbers are high.
- **Small and quick.** {fp16[weights_gb]:.2f} GB, and a median of {speed[fp16][seconds_median]:.2f}
  s per clip on an M5, against {speed[other16][seconds_median]:.2f} s for the medium model.

## fit
**A good fit if:**

- you want Tamil dictation or transcription on a Mac with Apple Silicon, and speed or memory
  matter more to you than the last few points of accuracy;
- you want it offline and private: the audio never leaves your machine;
- the speech is Tamil as spoken in Tamil Nadu, which is what it was tested on;
- your clips are up to 30 seconds long.

**Not a good fit if:**

- you want the best accuracy this series offers for Tamil: use
  [{other[repo_id]}](https://huggingface.co/{other[repo_id]});
- you need English words in English letters: it writes them in Tamil script ("ஸ்கூல்", not
  "school");
- many of your clips are a single short word: on very short clips it sometimes invents a
  news-reader sentence (see [Where it falls short](#where-it-falls-short));
- your recordings are longer than 30 seconds, or the speech is Sri Lankan Tamil: neither was
  tested;
- you're not on Apple Silicon: use [the original]({m[source_url]}) instead.

## sizes
### Small or medium?

The same benchmark clips for accuracy, and one speed session for speed:

| | WER | CER | Loops | Real-time factor | Median s per clip | Peak memory | Weights |
|---|---|---|---|---|---|---|---|
| **Small (this model)** | **{fp16[wer]:.2f}** | **{fp16[cer]:.2f}** | {fp16[loops]} | {speed[fp16][rtf]:.3f} | {speed[fp16][seconds_median]:.2f} | {speed[fp16][memory_peak_gb]:.2f} GB | {fp16[weights_gb]:.2f} GB |
| [Medium](https://huggingface.co/{other[repo_id]}) | {other[run][wer]:.2f} | {other[run][cer]:.2f} | {other[run][loops]} | {speed[other16][rtf]:.3f} | {speed[other16][seconds_median]:.2f} | {speed[other16][memory_peak_gb]:.2f} GB | {other[run][weights_gb]:.2f} GB |

Small makes {other[vs][diff_points]:.2f} more word errors per 100 words (95% CI
{other[vs][ci95][0]:.2f} to {other[vs][ci95][1]:.2f}) and runs {speed[other16_over_fp16]:.1f}×
as fast. It also loops more often ({fp16[loops]} clips against {other[run][loops]}),
{fp16[loops_by_duration][<2 s]} of them on clips under 2 s, where the token cap is low.

## why_high
**Why the WER is high.** This is a hard test, and the conversion didn't lose accuracy
([checked below](#is-it-the-same-model)). Most clips are casual speech. The model often writes
the spoken form ("நீங்க") where the reference has the written one ("நீங்கள்"). And Tamil words
are long, so one wrong suffix makes the whole word wrong. CER, at {fp16[cer]:.2f}, gives a better
sense of how close the output is. The useful numbers are the comparisons on the same clips. Each
one comes with a 95% interval from a paired bootstrap that resamples speakers, since one
speaker's clips aren't independent.

## vs_other
- **Against the medium model:** this model's WER minus medium's is
  {other[vs][diff_points]:+.2f} points (95% CI {other[vs][ci95][0]:+.2f} to
  {other[vs][ci95][1]:+.2f}), on the same {fp16[clips]:,} clips.

## weak
- **Conversation and very short clips.** WER is {fp16[by_scenario][Conversation][wer]:.2f} on
  conversation against {fp16[by_scenario][Read][wer]:.2f} on read text, and
  {fp16[by_duration][<2 s][wer]:.2f} on clips under 2 s. The model drops words far more often
  than it adds them ({fp16[sub_del_ins][1]:,} deletions against {fp16[sub_del_ins][2]:,}
  insertions), mostly short ones: "தான்", "ஆ", and "சார்" and "மேம்" (sir, ma'am).
- **Made-up news sentences on short clips.** Of its {fp16[loops]} loops,
  {fp16[loops_by_duration][<2 s]} are on clips under 2 s. On many of them it starts a sentence
  in the style of a news bulletin, such as "இதனையடுத்து…" ("Following this…") or "இது தொடர்பாக…"
  ("In this regard…"), that nobody said, and runs until the token cap stops it. This probably
  comes from the radio news bulletins in its training data (Shrutilipi). The medium model loops
  on {other[run][loops_by_duration][<2 s]} clips under 2 s.
- **News-desk notes.** On a few longer clips, the output starts with an editor's note such as
  "சவுண்ட் பைட் … முப்பத்து ஏழு செகண்ட்ஸ்" ("sound bite … thirty-seven seconds") before the
  real speech, likely from the same source.
- **It writes what it hears, not the written form:** "நீங்க" where the reference has "நீங்கள்".
  Against the `verbatim` reference, which keeps spoken forms, WER is {fp16[wer_verbatim]:.2f}.
- **English words come out in Tamil script** ("ஸ்கூல்", not "school"), as in the reference.
  {fp16[outputs_with_latin]} of its {fp16[clips]:,} outputs had a Latin letter.
- **Not tested:** audio longer than 30 s, and Tamil from outside Tamil Nadu (Sri Lankan Tamil,
  for example).
- **Not comparable to AI4Bharat's own IndicVoices scores.** Their models were trained on
  IndicVoices' training split, and this one wasn't.
