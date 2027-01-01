Hand-checked parts of the whisper-tamil-small-mlx card. Every number is a format field
filled from the results; the words around them were written after reading the outputs
(JOURNAL.md, "Reading Tamil small's errors"). Sections start with "## name".

## why_made
I made it for [Pesu](https://github.com/Abishek-V/pesu), a Tamil dictation app for the Mac.

## links
[Listen to it on 40 Tamil clips](https://huggingface.co/spaces/abysss2/whisper-tamil-mlx-showcase) ·
[Try it on your Mac](https://github.com/Abishek-V/whisper-tamil-mlx-showcase#try-it-on-your-mac)

## good
- Tamil dictation or transcription on an Apple Silicon Mac, with nothing sent anywhere
- Clips up to 30 seconds
- Cases where speed and memory matter more than the last few points of accuracy. Medium makes
  about {other[vs][diff_points]:.1f} fewer errors per 100 words.

## notfor
- Very short or silent clips: it sometimes makes up a news-style sentence nobody said
- English words in English letters: it writes "ஸ்கூல்", not "school"
- Recordings over 30 seconds, or Sri Lankan Tamil: I haven't tested either
- Machines without Apple Silicon: use [the original]({m[source_url]})

## why_high
**Why the WER is high.** This is a hard test, and the conversion didn't lose accuracy
(see "Is it the same as the original?"). Most clips are casual speech. The model often writes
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
