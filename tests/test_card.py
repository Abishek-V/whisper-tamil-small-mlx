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


def test_quantised_section_reports_pass_and_fail():
    from indic_whisper_mlx import config
    from indic_whisper_mlx.card import quantised_section

    spec = config.load("configs/tamil-small.toml")
    run = {"wer": 60.0, "weights_gb": 0.5, "loops": 10, "hangs": 0}
    ctx = {"fp16": run, "summary": {"gate_points": 0.5},
           "q8": {**run, "wer": 60.1, "weights_gb": 0.26},
           "gate8": {"pass": True, "diff_points": 0.1, "ci95": [0.0, 0.2], "loops": [10, 9],
                     "hangs": [0, 0]},
           "q4": {**run, "wer": 62.0, "weights_gb": 0.14, "loops": 12},
           "gate4": {"pass": False, "diff_points": 2.0, "ci95": [1.8, 2.2], "loops": [10, 12],
                     "hangs": [0, 0]}}
    text = quantised_section(spec, ctx)
    assert "whisper-tamil-small-mlx-8bit" in text and "**4-bit: not released.**" in text
    assert "whisper-tamil-small-mlx-4bit" not in text
    assert "+2.00 points" in text and "at most +0.5" in text
