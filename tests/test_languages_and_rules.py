"""Script checks for every language, the release rules, and run-name parsing."""

from datetime import UTC, datetime

import pytest

from indic_whisper_mlx import config
from indic_whisper_mlx.decoding import clean_transcript, foreign
from indic_whisper_mlx.languages import get
from indic_whisper_mlx.report import counterpart, parse_run
from indic_whisper_mlx.rules import evaluate
from indic_whisper_mlx.score import normalize, other_script

WORDS = {"tamil": "வணக்கம்", "hindi": "नमस्ते", "telugu": "నమస్కారం", "kannada": "ನಮಸ್ಕಾರ",
         "gujarati": "નમસ્તે"}


@pytest.mark.parametrize("name", sorted(WORDS))
def test_own_script_and_latin_pass_other_scripts_fail(name):
    script = get(name).script
    word = WORDS[name]
    assert not other_script(f"{word} office 42", script)
    assert not foreign(word, script)
    for other, w in WORDS.items():
        if other != name:
            assert other_script(w, script), (name, other)
            assert foreign(w, script)
    assert other_script("아 반가워요", script) and other_script("הלו", script)
    assert clean_transcript(f"{word} הלו {word} {word} {word} {word}", script) == \
        f"{word} {word}"


def test_devanagari_normalisation():
    # The danda is punctuation and goes; a nukta letter and its decomposed form compare equal.
    assert normalize("नमस्ते। आप कैसे हैं?") == "नमस्ते आप कैसे हैं"
    assert normalize("\u095b") == normalize("\u091c\u093c")  # ज़ (precomposed vs decomposed)
    assert normalize("क\u200dष") == "कष"  # zero-width joiner removed


def _spec(**kw):
    s = config.load("tamil-small")
    return s if not kw else type(s)(**{**s.__dict__, **kw})


def test_rules_pass_for_tamil_small():
    r = evaluate(_spec(), "apache-2.0", datetime(2023, 4, 24, tzinfo=UTC), [])
    assert r["ok"] and r["problems"] == []


def test_rules_catch_licence_and_date():
    r = evaluate(_spec(), "cc-by-nc-4.0", datetime(2024, 6, 1, tzinfo=UTC), ["x/y-mlx"])
    assert not r["ok"] and len(r["problems"]) == 2
    assert r["existing_mlx_versions"] == ["x/y-mlx"]
    ok = evaluate(_spec(date_override="checked: training data listed, no IndicVoices"),
                  "apache-2.0", datetime(2024, 6, 1, tzinfo=UTC), [])
    assert ok["ok"]


def test_run_names():
    assert parse_run("small-8bit-stable") == ("small", "8bit", "stable")
    assert parse_run("turbo-default") == ("turbo", None, "default")
    assert counterpart("small-fp16-default") == "small-fp16-stable"
    assert counterpart("turbo-default") == "turbo-stable"
    assert parse_run("large-v2-fp16-default") == ("large-v2", "fp16", "default")
    for bad in ("small-pytorch-fp32", "notes", "small-fp16-padded"):
        with pytest.raises(ValueError):
            parse_run(bad)


def test_token_cap_slope_is_per_language():
    from indic_whisper_mlx.decoding import decode_options, sample_len

    assert get("tamil").tokens_per_second == 25  # the Tamil release's cap, unchanged
    assert sample_len(4.0, 50) == 224 and sample_len(10.0, 50) == 445
    assert decode_options("stable", 2.0, 40)["sample_len"] == 104
    for name in ("hindi", "telugu", "kannada", "gujarati"):
        assert get(name).tokens_per_second is None  # measured in Phase 2 first
