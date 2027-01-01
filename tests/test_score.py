from indic_whisper_mlx.data import bucket, stratified_sample
from indic_whisper_mlx.decoding import (
    clean_transcript,
    collapse_repeats,
    decode_options,
    longest_repeat,
    sample_len,
)
from indic_whisper_mlx.score import (
    edits,
    normalize,
    other_script,
    paired_bootstrap,
    rate,
    score_clips,
    summarize,
)

TA = "TAMIL"  # the Tamil script name (Language.script)


def test_normalize_strips_punctuation_tags_and_zero_width():
    assert normalize("வணக்கம், உலகம்!") == "வணக்கம் உலகம்"
    assert normalize("ஒன்று <unintelligible> இரண்டு", strip_tags=True) == "ஒன்று இரண்டு"
    assert normalize("ஒன்று <unintelligible>") == "ஒன்று unintelligible"  # outputs keep tags
    assert normalize("க\u200dா School.") == "கா school"
    assert normalize("\u0b95\u0bc6\u200d\u0bbe") == "\u0b95\u0bca"  # NFC after ZWJ removal
    assert normalize("  ") == ""


def test_normalize_is_nfc():
    decomposed = "\u0b95\u0bc6\u0bbe"  # க + ெ + ா  -> கொ
    assert normalize(decomposed) == "\u0b95\u0bca"


def test_edits_counts_words_and_chars():
    e = edits("அ ஆ இ", "அ இ ஈ")
    assert e["ref_words"] == 3
    assert e["word_errors"] == 2  # one deletion + one insertion, or two substitutions
    assert e["ref_chars"] == 5  # code points, spaces included
    empty = edits("அ ஆ", "")
    assert empty["word_errors"] == 2 and empty["del"] == 2


def test_rate_is_corpus_level():
    rows = [{"word_errors": 1, "ref_words": 1}, {"word_errors": 0, "ref_words": 9}]
    assert rate(rows) == 0.1  # not the mean of per-clip rates (0.5)


def test_repeats_and_cleanup():
    looped = "நான் வந்தேன் சரி சரி சரி சரி சரி ச"
    assert longest_repeat(looped) == 5
    assert collapse_repeats(looped) == "நான் வந்தேன் சரி சரி"
    assert longest_repeat("ஒரு இரண்டு ஒரு இரண்டு ஒரு இரண்டு ஒரு இரண்டு") == 4
    assert longest_repeat("") == 0
    assert clean_transcript("офிச்ல போனேன்", TA) == "போனேன்"
    assert other_script("офிச்ல", TA) and not other_script("office போனேன்", TA)


def test_decode_options():
    assert sample_len(4.0) == 124 and sample_len(16.0) == 424
    assert sample_len(17.0) == 445 and sample_len(30.0) == 445 and sample_len(100) == 445
    assert decode_options("default", 5.0) == {}
    assert decode_options("stable", 2.0) == {
        "temperature": 0.0, "condition_on_previous_text": False, "sample_len": 74}


def test_buckets():
    assert bucket(0.5) == "<2 s" and bucket(2.0) == "2–5 s" and bucket(29.99) == "20–30 s"


def _meta(i, ref, scenario="Read", duration=3.0):
    return {"id": f"c{i}", "normalized": ref, "verbatim": ref, "scenario": scenario,
            "duration": duration}


def _rec(i, text, seconds=0.5, decodes=None):
    return {"id": f"c{i}", "text": text, "text_raw": text, "seconds": seconds,
            "decodes": decodes or [{"t": 0.0, "n": 5, "cap": 99, "hit_cap": False}]}


def test_score_and_summary():
    meta = [_meta(0, "அ ஆ இ"), _meta(1, "<unintelligible>"), _meta(2, "ஈ உ", "Extempore", 12)]
    run = {
        "c0": _rec(0, "அ ஆ இ"),
        "c1": _rec(1, "ம்"),
        "c2": _rec(2, "ஈ ஈ ஈ ஈ", seconds=11.0,
                   decodes=[{"t": 0.0, "n": 99, "cap": 99, "hit_cap": True}]),
    }
    rows = score_clips(run, meta, TA)
    s = summarize(rows)
    assert s["scored_clips"] == 2 and s["clips"] == 3
    assert s["empty_ref_outputs"] == {"c1": "ம்"}
    assert s["ref_words"] == 5
    assert s["wer"] == 60.0  # c2: 1 hit + 1 substitution + 2 insertions = 3 of 5 words
    assert s["loops"] == 1 and s["loops_cap"] == 1 and s["loops_repeat"] == 1
    assert s["hangs"] == 1
    assert s["by_scenario"]["Read"]["wer"] == 0.0


def test_paired_bootstrap_identical_runs():
    meta = [_meta(i, "அ ஆ இ") for i in range(20)]
    run = {f"c{i}": _rec(i, "அ ஆ") for i in range(20)}
    rows = score_clips(run, meta, TA)
    b = paired_bootstrap(rows, rows, n=200)
    assert b["diff_points"] == 0 and b["ci95"] == [0, 0]


def test_stratified_sample_is_proportional_and_fixed():
    meta = ([_meta(i, "அ", "Read", 1.0) for i in range(30)]
            + [_meta(100 + i, "அ", "Conversation", 7.0) for i in range(70)])
    a = stratified_sample(meta, 10, seed=0)
    assert len(a) == 10 and a == stratified_sample(meta, 10, seed=0)
    assert sum(x.startswith("c1") and len(x) == 4 for x in a) == 7


def test_paired_bootstrap_resamples_speakers():
    meta = [dict(_meta(i, "அ ஆ இ ஈ"), speaker_id=f"s{i % 3}") for i in range(12)]
    good = {f"c{i}": _rec(i, "அ ஆ இ ஈ") for i in range(12)}
    bad = {f"c{i}": _rec(i, "அ ஆ இ" if i % 3 == 0 else "அ ஆ இ ஈ") for i in range(12)}
    a, b = score_clips(good, meta, TA), score_clips(bad, meta, TA)
    r = paired_bootstrap(a, b, n=500)
    assert r["speakers"] == 3
    assert r["diff_points_exact"] == 100 * 4 / 48  # 4 deletions over 48 words
    lo, hi = r["ci95"]
    assert 0 <= lo <= r["diff_points"] <= hi


def test_repeat_in_reference_is_not_a_loop():
    meta = [_meta(0, "ஆமா ஆமா ஆமா ஆமா சரி"), _meta(1, "சரி")]
    run = {"c0": _rec(0, "ஆமா ஆமா ஆமா ஆமா சரி"), "c1": _rec(1, "சரி. சரி. சரி. சரி.")}
    rows = score_clips(run, meta, TA)
    assert not rows[0]["loop_repeat"]  # the speaker really said it four times
    assert rows[1]["loop_repeat"]  # punctuation no longer hides a repeat


def test_kept_tokens_last_decode_per_window():
    from indic_whisper_mlx.score import kept_decodes

    decodes = [{"t": 0.0, "n": 40}, {"t": 0.2, "n": 30}, {"t": 0.4, "n": 20},  # window 1
               {"t": 0.0, "n": 10}]  # window 2
    assert [c["n"] for c in kept_decodes(decodes)] == [20, 10]


def test_cap_counts_only_on_kept_decode():
    meta = [_meta(0, "அ ஆ இ"), _meta(1, "அ ஆ இ")]
    retried = [{"t": 0.0, "n": 99, "cap": 99, "hit_cap": True},   # capped, then retried
               {"t": 0.2, "n": 3, "cap": 99, "hit_cap": False}]   # the kept decode
    kept_capped = [{"t": 0.0, "n": 3, "cap": 99, "hit_cap": False},
                   {"t": 0.2, "n": 99, "cap": 99, "hit_cap": True}]
    run = {"c0": _rec(0, "அ ஆ இ", decodes=retried), "c1": _rec(1, "அ ஆ இ", decodes=kept_capped)}
    s = summarize(score_clips(run, meta, TA))
    assert s["loops_cap"] == 1 and s["cap_hits_retried"] == 1 and s["fallback_clips"] == 2
