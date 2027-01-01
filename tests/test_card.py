"""Card rendering: notes files, markers and the refusal to leave anything unfilled."""

import pytest

from indic_whisper_mlx.card import notes, render


def test_notes_sections(tmp_path):
    p = tmp_path / "n.md"
    p.write_text("intro ignored\n## hook\nLine {m[x]}.\n\n## weak\n- a\n- b\n")
    assert notes(p) == {"hook": "Line {m[x]}.", "weak": "- a\n- b"}
    with pytest.raises(SystemExit, match="missing"):
        notes(tmp_path / "absent.md")


def test_render_fills_fields_and_notes():
    text = render("# {m[x]}\n<!--NOTE:hook-->\n", {"m": {"x": "T", "y": 2}},
                  {"hook": "y is {m[y]}"})
    assert text == "# T\ny is 2\n"


def test_render_refuses_unfilled_markers_and_fields():
    with pytest.raises(SystemExit, match="unfilled"):
        render("<!--NOTE:missing-->", {}, {})
    with pytest.raises(KeyError):
        render("{nothing}", {}, {})
