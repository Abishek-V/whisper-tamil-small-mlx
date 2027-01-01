"""Score benchmark runs against IndicVoices references: WER, CER, loops, hangs, speed.

Normalisation (references and outputs alike): zero-width characters removed; Unicode NFC;
punctuation and symbols replaced by spaces; Latin letters lowercased; whitespace collapsed.
References also lose their tags (e.g. `<unintelligible>`). Model outputs keep anything
bracketed (e.g. a hallucinated "[Music]"), which then counts against them.

WER and CER are corpus-level: total edits over total reference words (or characters, which
are Unicode code points, spaces included), computed with jiwer. Clips whose reference is
empty after normalisation are left out of WER and CER and reported separately.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import jiwer

from indic_whisper_mlx.data import DURATION_BUCKETS, bucket
from indic_whisper_mlx.decoding import MLX_DEFAULT_SAMPLE_LEN, longest_repeat

LOOP_REPEATS = 4  # a 1–4 word phrase this many times back to back counts as a loop
HANG_SECONDS = 10.0  # one clip (≤30 s of audio) taking longer than this counts as a hang

_TAG = re.compile(r"<[^>]*>|\[[^\]]*\]")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
_LATIN = re.compile(r"[A-Za-z]")
_DIGIT = re.compile(r"\d")


def normalize(text: str, strip_tags: bool = False) -> str:
    text = unicodedata.normalize("NFC", (text or "").translate(_ZERO_WIDTH))
    if strip_tags:
        text = _TAG.sub(" ", text)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.lower().split())


def other_script(text: str, script: str) -> bool:
    """True if the text has a letter or mark that is neither in `script` nor Latin."""
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            if not unicodedata.name(ch, "").startswith((script, "LATIN")):
                return True
    return False


def edits(ref: str, hyp: str) -> dict:
    """Word and character edit counts for one clip (both already normalised; ref non-empty)."""
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    return {
        "ref_words": w.hits + w.substitutions + w.deletions,
        "word_errors": w.substitutions + w.deletions + w.insertions,
        "sub": w.substitutions, "del": w.deletions, "ins": w.insertions,
        "ref_chars": c.hits + c.substitutions + c.deletions,
        "char_errors": c.substitutions + c.deletions + c.insertions,
    }


def rate(rows: Iterable[dict], errors: str = "word_errors", total: str = "ref_words") -> float:
    rows = list(rows)
    denom = sum(r[total] for r in rows)
    return sum(r[errors] for r in rows) / denom if denom else float("nan")


def load_run(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return {(r := json.loads(line))["id"]: r for line in f if line.strip()}


def score_clips(run: dict[str, dict], meta: list[dict], script: str,
                ids: Iterable[str] | None = None, field: str = "text") -> list[dict]:
    """One row per clip: metadata, edit counts against `normalized` and `verbatim`, flags.
    `script` is the language's Unicode script name (Language.script)."""
    wanted = set(ids) if ids is not None else None
    rows = []
    for m in meta:
        if wanted is not None and m["id"] not in wanted:
            continue
        r = run.get(m["id"])
        if r is None:
            raise KeyError(f"{m['id']} missing from run")
        hyp = normalize(r[field])
        raw = r["text_raw"]
        ref = normalize(m["normalized"], strip_tags=True)
        kept = kept_decodes(r["decodes"])
        row = {
            "id": m["id"], "speaker": m.get("speaker_id", m["id"]), "scenario": m["scenario"],
            "duration": m["duration"], "bucket": bucket(m["duration"]), "seconds": r["seconds"],
            "hyp": hyp, "ref_empty": False,
            # Repeats are counted on the normalised raw output (punctuation can't hide one),
            # and not counted when the reference itself repeats that much.
            "loop_repeat": (longest_repeat(normalize(raw)) >= LOOP_REPEATS
                            and longest_repeat(ref) < LOOP_REPEATS),
            # A cap hit counts only in a decode that was kept: a capped decode that fallback
            # then replaced is not in the output (it is counted apart, as cap_retried).
            "hit_cap": any(c["hit_cap"] for c in kept),
            "cap_retried": any(c["hit_cap"] for c in r["decodes"])
            and not any(c["hit_cap"] for c in kept),
            "fallback": any(c["t"] > 0 for c in r["decodes"]),
            "hang": r["seconds"] > HANG_SECONDS,
            "has_digit": bool(_DIGIT.search(raw)),
            "has_latin": bool(_LATIN.search(raw)),
            "other_script": other_script(raw, script),
            "empty_out": not hyp,
            # Tokens of the decodes that were kept: with a fallback, only the last decode of
            # each window counts (that is the window's output).
            "tokens": sum(c["n"] for c in kept),
            "tokens_window_max": max((c["n"] for c in kept), default=0),
        }
        row["loop"] = row["loop_repeat"] or row["hit_cap"]
        if not ref:
            row["ref_empty"] = True
        else:
            row.update(edits(ref, hyp))
            v = edits(normalize(m["verbatim"], strip_tags=True) or ref, hyp)
            row.update({"v_" + k: v[k] for k in ("ref_words", "word_errors")})
        rows.append(row)
    return rows


def kept_decodes(decodes: list[dict]) -> list[dict]:
    """The decode kept for each window. A window starts with a decode at temperature 0; any
    decodes after it, until the next window, are fallback retries, and mlx-whisper keeps the
    last one."""
    kept: list[dict] = []
    for c in decodes:
        if c["t"] == 0.0 or not kept:
            kept.append(c)
        else:
            kept[-1] = c
    return kept


def pct(x: float) -> float | None:
    return None if x != x else round(100 * x, 2)  # NaN (nothing to score) -> None


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if not r["ref_empty"]]
    secs = sorted(r["seconds"] for r in rows)
    audio = sum(r["duration"] for r in rows)

    def q(p: float) -> float:
        return secs[min(len(secs) - 1, int(p * len(secs)))]

    def wc(sub: list[dict]) -> dict:
        return {"clips": len(sub), "words": sum(r["ref_words"] for r in sub),
                "wer": pct(rate(sub)), "cer": pct(rate(sub, "char_errors", "ref_chars"))}

    out = {
        "clips": len(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "scored_clips": len(scored),
        "audio_hours": round(audio / 3600, 3),
        "ref_words": sum(r["ref_words"] for r in scored),
        "wer": pct(rate(scored)),
        "cer": pct(rate(scored, "char_errors", "ref_chars")),
        "wer_verbatim": pct(rate(scored, "v_word_errors", "v_ref_words")),
        "sub_del_ins": [sum(r[k] for r in scored) for k in ("sub", "del", "ins")],
        "by_scenario": {s: wc([r for r in scored if r["scenario"] == s])
                        for s in sorted({r["scenario"] for r in scored})},
        "by_duration": {name: wc([r for r in scored if r["bucket"] == name])
                        for _, _, name in DURATION_BUCKETS},
        "rtf": round(sum(secs) / audio, 4),
        "seconds_median": round(statistics.median(secs), 3),
        "seconds_p95": round(q(0.95), 3),
        "seconds_max": round(secs[-1], 3),
        "seconds_total": round(sum(secs), 1),
        "loops": sum(r["loop"] for r in rows),
        "loops_repeat": sum(r["loop_repeat"] for r in rows),
        "loops_cap": sum(r["hit_cap"] for r in rows),
        "cap_hits_retried": sum(r["cap_retried"] for r in rows),
        "loops_by_duration": {name: sum(r["loop"] for r in rows if r["bucket"] == name)
                              for _, _, name in DURATION_BUCKETS},
        "cap_hits_by_duration": {name: sum(r["hit_cap"] for r in rows if r["bucket"] == name)
                                 for _, _, name in DURATION_BUCKETS},
        "hangs": sum(r["hang"] for r in rows),
        "fallback_clips": sum(r["fallback"] for r in rows),
        "empty_outputs": sum(r["empty_out"] for r in rows),
        "outputs_with_digits": sum(r["has_digit"] for r in rows),
        "outputs_with_latin": sum(r["has_latin"] for r in rows),
        "outputs_with_other_script": sum(r["other_script"] for r in rows),
        "empty_ref_outputs": {r["id"]: r["hyp"] for r in rows if r["ref_empty"]},
    }
    # Tokens the model wrote per second of audio (clips of 2 s or more, where the rate means
    # something), against the cap of 24 + 25 per second.
    tps = sorted(r["tokens"] / r["duration"] for r in rows if r["duration"] >= 2)
    if tps:
        out["tokens_per_second_median"] = round(statistics.median(tps), 1)
        out["tokens_per_second_p99"] = round(tps[min(len(tps) - 1, int(0.99 * len(tps)))], 1)
    out["tokens_window_max"] = max((r["tokens_window_max"] for r in rows), default=0)
    # Clips whose output needed more tokens than mlx-whisper's built-in cap (used when no
    # sample_len is given): with default settings, their end would be cut off.
    out["clips_over_default_cap"] = sum(r["tokens_window_max"] > MLX_DEFAULT_SAMPLE_LEN
                                        for r in rows)
    return out


def paired_bootstrap(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0) -> dict:
    """WER(b) − WER(a) in points, with a 95% interval from a paired bootstrap that resamples
    speakers (all of a speaker's clips together: clips of one speaker are not independent)."""
    if [x["id"] for x in a] != [y["id"] for y in b]:
        raise ValueError("runs are not aligned")
    by_speaker: dict[str, list[int]] = {}
    for i, x in enumerate(a):
        if not x["ref_empty"]:
            by_speaker.setdefault(x["speaker"], []).append(i)
    # Per speaker: reference words, errors in a, errors in b.
    sums = [(sum(a[i]["ref_words"] for i in idx), sum(a[i]["word_errors"] for i in idx),
             sum(b[i]["word_errors"] for i in idx)) for _, idx in sorted(by_speaker.items())]
    words = sum(w for w, _, _ in sums)
    point = 100 * (sum(eb for _, _, eb in sums) - sum(ea for _, ea, _ in sums)) / words
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [sums[rng.randrange(len(sums))] for _ in sums]
        w = sum(x[0] for x in sample)
        diffs.append(100 * (sum(x[2] for x in sample) - sum(x[1] for x in sample)) / w)
    diffs.sort()
    return {"diff_points": round(point, 2), "diff_points_exact": point,
            "ci95": [round(diffs[int(0.025 * n)], 2), round(diffs[int(0.975 * n) - 1], 2)],
            "speakers": len(sums)}
