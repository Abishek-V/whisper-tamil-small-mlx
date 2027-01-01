import unicodedata
from pathlib import Path

import pytest

from indic_whisper_mlx import config
from indic_whisper_mlx.languages import LANGUAGES, get

# One ordinary letter from each script, to check the Unicode facts in languages.py.
LETTERS = {"tamil": "க", "hindi": "क", "telugu": "క", "kannada": "ಕ", "gujarati": "ક"}


def test_every_language_has_a_letter_sample():
    assert set(LETTERS) == set(LANGUAGES)


@pytest.mark.parametrize("name", sorted(LANGUAGES))
def test_script_name_and_block_match_unicode(name):
    lang = get(name)
    ch = LETTERS[name]
    assert unicodedata.name(ch).startswith(lang.script)
    assert lang.in_block(ch)
    # Every named letter or mark in the block belongs to the script.
    for cp in range(lang.block[0], lang.block[1] + 1):
        n = unicodedata.name(chr(cp), "")
        if n and unicodedata.category(chr(cp))[0] in "LM":
            assert n.startswith(lang.script), (name, hex(cp), n)


def test_language_codes_are_whispers():
    from mlx_whisper.tokenizer import LANGUAGES as WHISPER

    for lang in LANGUAGES.values():
        assert lang.code in WHISPER
        assert WHISPER[lang.code] == lang.name


def test_get_is_case_insensitive_and_rejects_unknown():
    assert get("Tamil").code == "ta"
    with pytest.raises(KeyError):
        get("klingon")


def test_the_repo_configs_load():
    small = config.load("tamil-small")
    assert small.language.name == "tamil" and small.size == "small"
    assert small.model_dir("fp16") == Path("models/whisper-tamil-small-mlx")
    assert small.model_dir("8bit") == Path("models/whisper-tamil-small-mlx-8bit")
    assert small.run_name("4bit") == "small-4bit-stable"
    assert small.results_dir == Path("results/tamil")
    assert config.load("tamil-medium").release is False
    assert set(config.specs_for("tamil")) == {"small", "medium"}
    assert "turbo" in config.baselines()


def test_config_rejects_missing_and_unknown_keys(tmp_path):
    p = tmp_path / "x-small.toml"
    p.write_text('language = "tamil"\nsize = "small"\n')
    with pytest.raises(ValueError, match="missing"):
        config.load(p)
    full = (Path("configs/tamil-small.toml").read_text() + 'typo_key = 1\n')
    p.write_text(full)
    with pytest.raises(ValueError, match="unknown keys"):
        config.load(p)


def test_model_dir_rejects_unknown_variant():
    with pytest.raises(ValueError):
        config.load("tamil-small").model_dir("2bit")
