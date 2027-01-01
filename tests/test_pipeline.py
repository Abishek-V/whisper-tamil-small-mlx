"""End to end on synthetic data: a tiny random model converted, quantised, benchmarked on
generated audio, scored and reported. The numbers mean nothing (the model is random); the test
checks that every piece fits together and that the report has what the cards need."""

import json

import pytest
from synthetic import tiny_whisper, write_dataset

from indic_whisper_mlx import config, data
from indic_whisper_mlx.decoding import sample_len
from indic_whisper_mlx.languages import get

TEXTS = ["ஒன்று இரண்டு", "மூன்று", "நான்கு ஐந்து ஆறு", "<unintelligible>", "ஏழு எட்டு",
         "ஒன்பது", "பத்து பதினொன்று", "சரி சரி", "ஆமா", "இல்லை", "வணக்கம்", "நன்றி"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")
    write_dataset(tmp_path / "data", "tamil", TEXTS)
    data.LOCAL_ROOT = tmp_path / "data"
    return tmp_path


def test_end_to_end(world):
    from indic_whisper_mlx.bench import run as bench
    from indic_whisper_mlx.convert import convert_model, quantize
    from indic_whisper_mlx.report import build

    lang = get("tamil")
    spec = config.load("tamil-small")
    convert_model(tiny_whisper(), spec.model_dir("fp16"))
    quantize(spec.model_dir("fp16"), spec.model_dir("8bit"), 8)

    meta = data.load_meta(lang)
    assert [m["id"] for m in meta][:2] == ["clip000.flac", "clip001.flac"]
    sample = data.stratified_sample(meta, 6)
    res = spec.results_dir
    (res).mkdir(parents=True)
    (res / "sample500.txt").write_text("\n".join(sample) + "\n")

    clips = res / "clips"
    bench(str(spec.model_dir("fp16")), "stable", clips / "small-fp16-stable.jsonl", lang)
    bench(str(spec.model_dir("8bit")), "stable", clips / "small-8bit-stable.jsonl", lang)
    bench(str(spec.model_dir("fp16")), "default", res / "sample500" / "small-fp16-default.jsonl",
          lang, ids=sample)
    bench(str(spec.model_dir("fp16")), "stable", res / "speed" / "s1" / "small-fp16-stable.jsonl",
          lang, ids=sample)

    rec = json.loads((clips / "small-fp16-stable.jsonl").read_text().splitlines()[0])
    assert {"id", "duration", "seconds", "text_raw", "text", "n_windows", "decodes"} <= set(rec)
    assert [d["cap"] for d in rec["decodes"]] == [sample_len(rec["duration"])] * len(
        rec["decodes"])  # the stable preset's cap, one greedy decode per window
    meta_file = json.loads((clips / "small-fp16-stable.meta.json").read_text())
    assert meta_file["settings"]["language"] == "ta"
    assert meta_file["sessions"][0]["clips"] == len(TEXTS)

    # A resume with other settings is refused.
    with pytest.raises(SystemExit):
        bench(str(spec.model_dir("fp16")), "default", clips / "small-fp16-stable.jsonl", lang)

    s = build(lang)
    assert s["scored_on_clips"] == len(TEXTS)
    assert set(s["runs"]) == {"small-fp16-stable", "small-8bit-stable"}
    r = s["runs"]["small-fp16-stable"]
    assert r["scored_clips"] == len(TEXTS) - 1  # the <unintelligible>-only clip is left out
    assert r["weights_gb"] > 0 and "raw_without_cleanup" in r
    g = s["gate"]["small-8bit-stable"]
    assert set(g) >= {"diff_points", "ci95", "loops", "hangs", "pass"}
    e = s["sample500"]["small-fp16-default"]
    assert e["clips"] == 6 and e["against"] == "small-fp16-stable"
    assert "fallback_vs_stable" in e and "minus_stable" in e
    sp = s["speed"]["s1"]["runs"]["small-fp16-stable"]
    assert sp["identical_to_full_run"] == 6  # greedy decoding is deterministic
    assert (res / "report.md").read_text().startswith("# IndicVoices Tamil")


def test_pipeline_steps_and_speed_runs(world):
    from indic_whisper_mlx.pipeline import speed_runs, steps

    spec = config.load("tamil-small")
    names = [n for n, _, _ in steps(spec)]
    assert names[:5] == ["check", "convert", "quantize", "sample", "tokens"]
    assert {"bench-fp16", "bench-8bit", "bench-4bit", "bench-turbo", "parity", "numeric",
            "default-sample", "speed", "score", "release"} <= set(names)
    assert "release" not in [n for n, _, _ in steps(config.load("tamil-medium"))]
    for v in config.VARIANTS:
        spec.model_dir(v).mkdir(parents=True)
    assert speed_runs(spec) == ["small-fp16-stable", "small-8bit-stable", "small-4bit-stable",
                                "turbo-stable", "small-pytorch-fp32"]


def test_bench_refuses_a_language_without_a_token_cap(world):
    from indic_whisper_mlx.bench import run as bench

    with pytest.raises(SystemExit, match="token cap"):
        bench("unused", "stable", world / "x.jsonl", get("telugu"))


def test_speed_session_is_fixed_once_started(world, monkeypatch):
    from indic_whisper_mlx import pipeline

    lang = get("tamil")
    res = config.RESULTS / "tamil"
    res.mkdir(parents=True)
    (res / "sample500.txt").write_text("clip000.flac\n")
    calls = []
    monkeypatch.setattr(pipeline, "iwm", lambda *a: calls.append(a))
    pipeline.speed_session(lang, "s", ["small-fp16-stable", "small-pytorch-fp32"])
    assert [c[0] for c in calls] == ["bench", "parity"]
    with pytest.raises(SystemExit, match="started with runs"):
        pipeline.speed_session(lang, "s", ["small-fp16-stable"])
    m = res / "speed" / "s" / "session.json"
    m.write_text(m.read_text().replace(json.loads(m.read_text())["date"], "2000-01-01"))
    with pytest.raises(SystemExit, match="different days"):
        pipeline.speed_session(lang, "s", ["small-fp16-stable", "small-pytorch-fp32"])
