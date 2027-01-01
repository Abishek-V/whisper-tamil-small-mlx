"""How many Whisper tokens a language's references need per second of audio, against the
stable preset's cap (24 + 25 per second, at most 445 per window).

Scripts tokenise very differently in Whisper's byte-level vocabulary, so the cap, first set
for Tamil, is checked per language before any run: a reference that needs more tokens than
the cap allows would be cut off. Measured on the references, so it needs no model.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from indic_whisper_mlx.data import load_meta
from indic_whisper_mlx.decoding import sample_len
from indic_whisper_mlx.languages import Language
from indic_whisper_mlx.score import normalize

MIN_HEADROOM = 1.5  # warn if the cap is less than 1.5× the 99th-percentile reference


def _q(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def measure(lang: Language, out: Path | None = None) -> dict:
    from mlx_whisper.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(True, num_languages=99, language=lang.code, task="transcribe")
    rates, headroom, over = [], [], 0
    longest = 0
    for m in load_meta(lang):
        ref = normalize(m["normalized"], strip_tags=True)
        if not ref:
            continue
        n = len(tokenizer.encode(" " + ref))
        longest = max(longest, n)
        cap = sample_len(m["duration"])
        headroom.append(cap / n)
        over += n > cap
        if m["duration"] >= 2:
            rates.append(n / m["duration"])
    result = {
        "language": lang.name,
        "clips": len(headroom),
        "tokens_per_second_median": round(statistics.median(rates), 1),
        "tokens_per_second_p95": round(_q(rates, 0.95), 1),
        "tokens_per_second_p99": round(_q(rates, 0.99), 1),
        "longest_reference_tokens": longest,
        "references_over_cap": over,
        "cap_headroom_p01": round(_q(headroom, 0.01), 2),  # 1% of clips have less headroom
        "ok": _q(headroom, 0.01) >= MIN_HEADROOM,
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return result
