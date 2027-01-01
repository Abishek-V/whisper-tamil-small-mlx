"""How many Whisper tokens a language's references need per second of audio, and the slope
of the stable preset's token cap (24 + slope × seconds, at most 445 per window) it calls for.

Scripts tokenise very differently in Whisper's byte-level vocabulary, so the slope, first set
to 25 for Tamil, is set per language before any run. The rule keeps Tamil's headroom: Tamil
references need a median 15.6 tokens per second and the slope is 25, i.e. 1.6 times the
median. The suggested slope for a language is 1.6 times its median, rounded up. Measured on
the references, so it needs no model. References longer than 445 tokens can't fit one
window whatever the slope: they are counted, as a stated limit.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from indic_whisper_mlx.data import load_meta
from indic_whisper_mlx.decoding import MAX_SAMPLE_LEN
from indic_whisper_mlx.languages import Language
from indic_whisper_mlx.score import normalize

HEADROOM = 1.6  # Tamil's: slope 25 over a median of 15.6 reference tokens per second


def _q(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def measure(lang: Language, out: Path | None = None) -> dict:
    from mlx_whisper.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(True, num_languages=99, language=lang.code, task="transcribe")
    rates, lengths = [], []
    for m in load_meta(lang):
        ref = normalize(m["normalized"], strip_tags=True)
        if not ref:
            continue
        n = len(tokenizer.encode(" " + ref))
        lengths.append(n)
        if m["duration"] >= 2:
            rates.append(n / m["duration"])
    median = statistics.median(rates)
    suggested = math.ceil(round(HEADROOM * median, 6))
    result = {
        "language": lang.name,
        "clips": len(lengths),
        "tokens_per_second_median": round(median, 1),
        "tokens_per_second_p95": round(_q(rates, 0.95), 1),
        "tokens_per_second_p99": round(_q(rates, 0.99), 1),
        "longest_reference_tokens": max(lengths),
        "references_over_window_limit": sum(n > MAX_SAMPLE_LEN for n in lengths),
        "suggested_tokens_per_second": suggested,
        "configured_tokens_per_second": lang.tokens_per_second,
        "ok": lang.tokens_per_second is not None and lang.tokens_per_second >= suggested,
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return result
