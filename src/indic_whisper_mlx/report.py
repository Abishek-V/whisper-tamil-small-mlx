"""Build results/<language>/summary.json and report.md from every run of that language.

Layout of results/<language>/:
- clips/<run>.jsonl        full-split runs; run names are `<size>-<variant>-<decode>` for the
                           converted models (small-fp16-stable) and `<baseline>-<decode>` for
                           the baselines (turbo-stable)
- sample500.txt            the fixed stratified 500-clip sample
- sample500/<run>.jsonl    extra runs on the sample (e.g. default decoding)
- parity/<size>-pytorch-fp32.jsonl   the original checkpoint on the sample
- speed/<session>/<run>.jsonl        one back-to-back speed session on the sample

Every full-split run is scored on the same clips. Comparisons are paired bootstraps over
speakers; speed ratios come only from runs of one session.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from indic_whisper_mlx import config
from indic_whisper_mlx.data import DURATION_BUCKETS, load_meta
from indic_whisper_mlx.decoding import MLX_DEFAULT_SAMPLE_LEN
from indic_whisper_mlx.languages import Language
from indic_whisper_mlx.score import (
    HANG_SECONDS,
    LOOP_REPEATS,
    load_run,
    paired_bootstrap,
    score_clips,
    summarize,
)

GATE_POINTS = 0.5  # fixed before testing: at most +0.5 WER points against float16


DECODES = ("stable", "default")


def parse_run(name: str) -> tuple[str, str | None, str]:
    """(model, variant, decode) of a run name, read from the right so a size may contain a
    hyphen: "small-8bit-stable" -> ("small", "8bit", "stable"); "large-v2-fp16-default" ->
    ("large-v2", "fp16", "default"); "turbo-stable" -> ("turbo", None, "stable")."""
    head, _, decode = name.rpartition("-")
    if not head or decode not in DECODES:
        raise ValueError(f"unrecognised run name {name!r}")
    model, _, variant = head.rpartition("-")
    if model and variant in config.VARIANTS:
        return model, variant, decode
    return head, None, decode


def known_run(name: str) -> bool:
    try:
        parse_run(name)
        return True
    except ValueError:
        return False


def counterpart(name: str, decode: str = "stable") -> str:
    model, variant, _ = parse_run(name)
    return f"{model}-{variant}-{decode}" if variant else f"{model}-{decode}"


def describe(name: str, lang: Language) -> str:
    model, variant, decode = parse_run(name)
    decoding = ("recommended (stable) decoding" if decode == "stable"
                else "mlx-whisper's default decoding")
    if variant is None:
        b = config.baselines().get(model)
        return f"{b.label if b else model}, {decoding}"
    return f"{lang.display} {model}, {variant}, {decoding}"


def weights_gb(name: str, lang: Language, meta_path: str | None) -> float | None:
    model, variant, _ = parse_run(name)
    specs = config.specs_for(lang.name)
    candidates = []
    if variant and model in specs:
        candidates.append(specs[model].model_dir(variant))
    if meta_path:
        candidates.append(Path(meta_path).expanduser())
    for folder in candidates:
        w = folder / "weights.safetensors"
        if w.exists():
            return round(w.stat().st_size / 1e9, 3)
    return None


def run_meta(path: Path) -> dict:
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text())
    sessions = meta.get("sessions", [])
    out = {"model_path": meta.get("model_path"),
           "weights_sha256": meta.get("settings", {}).get("weights_sha256"),
           "machine": meta.get("machine")}
    if sessions:
        out["mlx_peak_gb"] = max(s["mlx_peak_gb"] for s in sessions)
        out["process_max_rss_gb"] = max(s["process_max_rss_gb"] for s in sessions)
        out["sessions"] = len(sessions)
    return out


def default_analysis(d: list[dict], base: list[dict]) -> dict:
    """What mlx-whisper's default decoding did, clip by clip, against the stable run."""
    # Default decoding's own cap is 224 tokens. A kept capped decode on a clip whose stable
    # output needed more than 224 tokens, with no repeat, is long speech cut off, not a loop.
    long_speech = sum(x["hit_cap"] and b["tokens_window_max"] > MLX_DEFAULT_SAMPLE_LEN
                      and not b["loop_repeat"] for x, b in zip(d, base, strict=True))
    fb = [(x, b) for x, b in zip(d, base, strict=True) if x["fallback"] and not x["ref_empty"]]
    return {
        "cap_hits_long_speech": long_speech,
        "loops_other": sum(x["loop"] for x in d) - long_speech,
        "hangs_with_fallback": sum(x["hang"] and x["fallback"] for x in d),
        # Did the temperature retries help? Per retried clip, the kept output against the one
        # greedy pass of the recommended settings.
        "fallback_vs_stable": {
            "clips": len(fb),
            "more_errors": sum(x["word_errors"] > b["word_errors"] for x, b in fb),
            "fewer_errors": sum(x["word_errors"] < b["word_errors"] for x, b in fb)},
    }


def script_only(base_rows: list[dict], rows: list[dict]) -> dict:
    """Scored only on the clips where `rows` (a baseline) wrote nothing but the language's
    script: how much of its deficit the rule "digits, Latin and other scripts are always wrong"
    explains. (The references never contain them.)"""
    keep = [i for i, r in enumerate(rows)
            if not (r["has_digit"] or r["has_latin"] or r["other_script"])]
    r_rows, b_rows = [rows[i] for i in keep], [base_rows[i] for i in keep]
    return {"clips": len(keep), "scored_clips": sum(not r["ref_empty"] for r in r_rows),
            "wer": summarize(r_rows)["wer"], "base_wer": summarize(b_rows)["wer"],
            "minus_base": paired_bootstrap(b_rows, r_rows)}


def build(lang: Language, results: Path | None = None, require_full: bool = True) -> dict:
    results = results or config.RESULTS / lang.name
    clips_dir = results / "clips"
    meta = load_meta(lang)
    all_ids = [m["id"] for m in meta]
    summary: dict = {"language": lang.name, "clips_in_split": len(meta),
                     "loop_repeats": LOOP_REPEATS, "hang_seconds": HANG_SECONDS,
                     "gate_points": GATE_POINTS, "runs": {}, "skipped": {}}
    runs: dict[str, dict] = {}
    for path in sorted(clips_dir.glob("*.jsonl")):
        if not known_run(path.stem):
            summary["skipped"][path.stem] = "not a run name (<size>-<variant>-<decode>)"
            continue
        run = load_run(path)
        if require_full and any(i not in run for i in all_ids):
            summary["skipped"][path.stem] = f"incomplete: {len(run)}/{len(all_ids)} clips"
            continue
        runs[path.stem] = run
    # Full mode: every scored run covers the whole split. Partial mode: every run is scored on
    # the clips all of them share, so their numbers stay comparable.
    ids = [i for i in all_ids if all(i in r for r in runs.values())]
    summary["scored_on_clips"] = len(ids)
    rows: dict[str, list[dict]] = {}
    for name, run in runs.items():
        rows[name] = score_clips(run, meta, lang.script, ids)
        s = summarize(rows[name])
        m = run_meta(clips_dir / f"{name}.jsonl")
        s.update(description=describe(name, lang), decode=parse_run(name)[2], **m,
                 weights_gb=weights_gb(name, lang, m.get("model_path")))
        s["raw_without_cleanup"] = {
            k: summarize(score_clips(run, meta, lang.script, ids, field="text_raw"))[k]
            for k in ("wer", "cer", "wer_verbatim")}
        summary["runs"][name] = s

    sizes = [n.removesuffix("-fp16-stable") for n in rows if n.endswith("-fp16-stable")]
    summary["gate"] = {}
    for size in sizes:
        base_name = f"{size}-fp16-stable"
        b = summary["runs"][base_name]
        for variant in config.QUANTISED:
            name = f"{size}-{variant}-stable"
            if name not in rows:
                continue
            q = summary["runs"][name]
            boot = paired_bootstrap(rows[base_name], rows[name])
            passed = (boot["diff_points_exact"] <= GATE_POINTS and q["loops"] <= b["loops"]
                      and q["hangs"] <= b["hangs"])
            summary["gate"][name] = {**boot, "loops": [b["loops"], q["loops"]],
                                     "hangs": [b["hangs"], q["hangs"]], "pass": passed}

    # Paired comparisons: runs[X]["vs"][Y] = WER(X) − WER(Y). Each size's float16 against the
    # other sizes, default decoding against its stable run, baselines against every size.
    for name in rows:
        model, variant, decode = parse_run(name)
        others = []
        if variant == "fp16" and decode == "stable":
            others = [f"{s}-fp16-stable" for s in sizes if s != model]
        elif variant and decode != "stable":
            others = [counterpart(name)]
        elif variant is None:
            others = [f"{s}-fp16-stable" for s in sizes]
        vs = {o: paired_bootstrap(rows[o], rows[name]) for o in others if o in rows}
        if vs:
            summary["runs"][name]["vs"] = vs
        if variant and decode != "stable" and counterpart(name) in rows:
            summary["runs"][name].update(default_analysis(rows[name], rows[counterpart(name)]))
        if variant is None:
            summary["runs"][name]["script_only"] = {
                f"{s}-fp16-stable": script_only(rows[f"{s}-fp16-stable"], rows[name])
                for s in sizes}

    summary["dataset"] = dataset_facts(meta)
    summary["parity"] = parity(results, meta, lang, runs)
    summary["sample500"] = sample_runs(results, meta, lang, runs)
    summary["speed"] = speed_sessions(results, meta, lang, runs)

    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (results / "report.md").write_text(render(summary, lang))
    print(f"wrote {results / 'summary.json'} and {results / 'report.md'}")
    return summary


def dataset_facts(meta: list[dict]) -> dict:
    """Who is in the split, for the cards (clip counts and shares of clips)."""
    def share(key: str, value: str) -> float | None:
        vals = [m.get(key) for m in meta if m.get(key) is not None]
        return round(100 * sum(v == value for v in vals) / len(vals), 1) if vals else None

    return {"clips": len(meta), "speakers": len({m["speaker_id"] for m in meta}),
            "districts": len({m["district"] for m in meta if m.get("district")}),
            "rural_clip_pct": share("area", "Rural"),
            "female_clip_pct": share("gender", "Female"),
            "audio_hours": round(sum(m["duration"] for m in meta) / 3600, 2)}


def parity(results: Path, meta: list[dict], lang: Language, runs: dict) -> dict:
    """The original PyTorch checkpoint against the MLX float16 conversion, per size."""
    out = {}
    for path in sorted((results / "parity").glob("*-pytorch-fp32.jsonl")):
        size = path.stem.removesuffix("-pytorch-fp32")
        mx_run = runs.get(f"{size}-fp16-stable")
        if mx_run is None:
            continue
        pt = load_run(path)
        ids = [m["id"] for m in meta if m["id"] in pt and m["id"] in mx_run]
        pt_rows = score_clips(pt, meta, lang.script, ids)
        mx_rows = score_clips(mx_run, meta, lang.script, ids)
        pt_raw = score_clips(pt, meta, lang.script, ids, field="text_raw")
        mx_raw = score_clips(mx_run, meta, lang.script, ids, field="text_raw")
        meta_path = path.with_suffix(".meta.json")
        out[size] = {
            "clips": len(ids),
            "pytorch_fp32": {k: summarize(pt_rows)[k] for k in ("wer", "cer", "loops")},
            "mlx_fp16": {k: summarize(mx_rows)[k] for k in ("wer", "cer", "loops")},
            "pytorch_fp32_raw_wer": summarize(pt_raw)["wer"],
            "mlx_fp16_raw_wer": summarize(mx_raw)["wer"],
            "identical_outputs": sum(x["hyp"] == y["hyp"] for x, y in zip(pt_rows, mx_rows,
                                                                          strict=True)),
            "mlx_minus_pytorch": paired_bootstrap(pt_rows, mx_rows),
            "meta": json.loads(meta_path.read_text()) if meta_path.exists() else {},
        }
    return out


SAMPLE_KEYS = ("wer", "cer", "wer_verbatim", "loops", "loops_repeat", "loops_cap",
               "cap_hits_retried", "hangs", "fallback_clips", "empty_outputs",
               "outputs_with_latin", "outputs_with_other_script", "outputs_with_digits", "rtf",
               "seconds_median", "seconds_p95", "seconds_max", "clips")


def sample_runs(results: Path, meta: list[dict], lang: Language, runs: dict) -> dict:
    """Extra runs on the 500-clip sample, each against its stable counterpart from the full
    split, on the same clips."""
    out = {}
    for path in sorted((results / "sample500").glob("*.jsonl")):
        name = path.stem
        if not known_run(name):
            continue
        base_name = counterpart(name)
        if base_name not in runs:
            continue
        run = load_run(path)
        ids = [m["id"] for m in meta if m["id"] in run]
        r_rows = score_clips(run, meta, lang.script, ids)
        b_rows = score_clips(runs[base_name], meta, lang.script, ids)
        entry = {
            "clips": len(ids), "against": base_name,
            "run": {k: summarize(r_rows)[k] for k in SAMPLE_KEYS},
            "stable": {k: summarize(b_rows)[k] for k in SAMPLE_KEYS},
            "minus_stable": paired_bootstrap(b_rows, r_rows),
            **default_analysis(r_rows, b_rows),
        }
        out[name] = entry
    return out


def timing(run: dict[str, dict], ids: list[str]) -> dict:
    secs = [run[i]["seconds"] for i in ids]
    audio = sum(run[i]["duration"] for i in ids)
    ordered = sorted(secs)
    return {"transcribe_seconds": round(sum(secs), 1), "audio_seconds": round(audio, 1),
            "rtf": round(sum(secs) / audio, 4), "seconds_median": round(statistics.median(secs), 3),
            "seconds_p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
            "seconds_max": round(ordered[-1], 3), "hangs": sum(s > HANG_SECONDS for s in secs)}


def speed_sessions(results: Path, meta: list[dict], lang: Language, runs: dict) -> dict:
    """Each back-to-back speed session: timing and memory per run on the same clips, time
    ratios between every pair, and whether each run reproduced its full-split transcripts."""
    out = {}
    for session in sorted(p for p in (results / "speed").glob("*") if p.is_dir()):
        loaded = {p.stem: load_run(p) for p in sorted(session.glob("*.jsonl"))}
        loaded = {k: v for k, v in loaded.items() if v}  # an empty file: nothing to time
        if not loaded:
            continue
        ids = [m["id"] for m in meta if all(m["id"] in r for r in loaded.values())]
        if not ids:
            continue
        manifest = session / "session.json"
        entry: dict = {"clips": len(ids), "runs": {}, "time_ratio": {},
                       "manifest": json.loads(manifest.read_text()) if manifest.exists() else {}}
        for name, run in loaded.items():
            t = timing(run, ids)
            m = json.loads(session.joinpath(f"{name}.meta.json").read_text()) \
                if session.joinpath(f"{name}.meta.json").exists() else {}
            if m.get("sessions"):
                t["memory_peak_gb"] = m["sessions"][-1]["mlx_peak_gb"]
                t["started"] = m["sessions"][-1]["started"]
                t["thermal"] = [m["sessions"][-1].get("thermal_start"),
                                m["sessions"][-1].get("thermal_end")]
            elif "mps_current_allocated_max_gb" in m:  # the PyTorch original
                t["memory_peak_gb"] = m["mps_current_allocated_max_gb"]
                t["memory_held_gb"] = m["mps_driver_allocated_max_gb"]
                t["started"] = m.get("started")
            if name in runs:  # determinism: the same transcripts as the full-split run?
                t["identical_to_full_run"] = sum(run[i]["text"] == runs[name][i]["text"]
                                                 for i in ids)
            entry["runs"][name] = t
        for a in loaded:
            entry["time_ratio"][a] = {
                b: round(entry["runs"][a]["transcribe_seconds"]
                         / entry["runs"][b]["transcribe_seconds"], 3)
                for b in loaded if b != a}
        # Same text as the MLX float16 run of the same size (for the original: parity again).
        for name in loaded:
            if name.endswith("-pytorch-fp32"):
                mx_name = f"{name.removesuffix('-pytorch-fp32')}-fp16-stable"
                if mx_name in loaded:
                    entry["runs"][name]["identical_text_to_mlx_fp16"] = sum(
                        loaded[name][i]["text"] == loaded[mx_name][i]["text"] for i in ids)
        out[session.name] = entry
    return out


def _f(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render(s: dict, lang: Language) -> str:
    runs = s["runs"]
    L = [f"# IndicVoices {lang.display} (validation) results", "",
         f"Clips in split: {s['clips_in_split']}; runs scored on {s['scored_on_clips']} "
         "(WER and CER leave out clips whose reference is empty). "
         "WER/CER in %, against the `normalized` "
         "reference unless marked verbatim. Outputs scored after the loop cleanup unless "
         f"marked raw. Loop: a 1–4 word phrase repeated ≥{s['loop_repeats']} times back to "
         "back (and not in the reference), or a window whose kept decode hit the token cap. "
         f"Hang: one clip >{s['hang_seconds']:.0f} s. Differences are computed before "
         "rounding; 95% intervals come from a paired bootstrap over speakers. Real-time "
         "factors in the first table come from different sessions: compare speeds only "
         "within a speed session (below).",
         "", "| run | WER | CER | WER verbatim | RTF | median s/clip | p95 s | max s | loops "
         "| hangs | MLX peak GB | weights GB |", "|---" * 12 + "|"]
    for name, r in runs.items():
        L.append(f"| {name} | {_f(r['wer'])} | {_f(r['cer'])} | {_f(r['wer_verbatim'])} | "
                 f"{_f(r['rtf'], 3)} | {_f(r['seconds_median'], 2)} | {_f(r['seconds_p95'], 2)} "
                 f"| {_f(r['seconds_max'], 1)} | {r['loops']} | {r['hangs']} | "
                 f"{_f(r.get('mlx_peak_gb'))} | {_f(r.get('weights_gb'))} |")
    if s["skipped"]:
        L += ["", "Not scored: " + ", ".join(f"{k} ({v})" for k, v in s["skipped"].items())]
    raws = {n: r["raw_without_cleanup"] for n, r in runs.items() if "raw_without_cleanup" in r}
    if raws:
        L += ["", "Without the cleanup (raw output): " + "; ".join(
            f"{n} WER {_f(w['wer'])}, CER {_f(w['cer'])}, WER verbatim {_f(w['wer_verbatim'])}"
            for n, w in raws.items()) + "."]

    for title, key, names in (("By scenario (WER / CER)", "by_scenario", None),
                              ("By clip duration (WER / CER)", "by_duration",
                               [n for _, _, n in DURATION_BUCKETS])):
        if not runs:
            break
        first = next(iter(runs.values()))
        cols = names or list(first[key])
        L += ["", f"## {title}", "",
              "| run | " + " | ".join(f"{c} ({first[key][c]['clips']} clips, "
                                      f"{first[key][c]['words']} words)" for c in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for name, r in runs.items():
            L.append(f"| {name} | " + " | ".join(
                f"{_f(r[key][c]['wer'])} / {_f(r[key][c]['cer'])}" for c in cols) + " |")

    L += ["", "## Output checks", "",
          "| run | sub / del / ins | fallback clips | empty outputs | with digits | with Latin "
          "| other script | loops (repeat / cap) | capped decodes later retried |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        L.append(f"| {name} | {' / '.join(map(str, r['sub_del_ins']))} | {r['fallback_clips']} "
                 f"| {r['empty_outputs']} | {r['outputs_with_digits']} | "
                 f"{r['outputs_with_latin']} | {r['outputs_with_other_script']} | "
                 f"{r['loops_repeat']} / {r['loops_cap']} | {r['cap_hits_retried']} |")

    if s["gate"]:
        L += ["", f"## Gate (WER at most +{GATE_POINTS} points vs the same size's float16, no "
              "more loops or hangs)", "", "| variant | WER diff (points) | 95% CI | loops "
              "fp16→q | hangs fp16→q | pass |", "|---|---|---|---|---|---|"]
        for name, g in s["gate"].items():
            L.append(f"| {name} | {g['diff_points']:+.2f} | [{g['ci95'][0]:+.2f}, "
                     f"{g['ci95'][1]:+.2f}] | {g['loops'][0]}→{g['loops'][1]} | "
                     f"{g['hangs'][0]}→{g['hangs'][1]} | {'yes' if g['pass'] else 'no'} |")
    pairs = [(n, o, v) for n, r in runs.items() for o, v in r.get("vs", {}).items()]
    if pairs:
        L += ["", "## Paired comparisons (WER of the run minus WER of the other)", ""]
        L += [f"- {n} − {o}: {v['diff_points']:+.2f} points, 95% CI [{v['ci95'][0]:+.2f}, "
              f"{v['ci95'][1]:+.2f}]" for n, o, v in pairs]
    for n, r in runs.items():
        for base, so in r.get("script_only", {}).items():
            L += ["", f"Clips where {n} wrote only {lang.display} script ({so['clips']}): "
                  f"{n} WER {_f(so['wer'])}, {base} {_f(so['base_wer'])} "
                  f"({so['minus_base']['diff_points']:+.2f} points, 95% CI "
                  f"[{so['minus_base']['ci95'][0]:+.2f}, {so['minus_base']['ci95'][1]:+.2f}])."]

    for size, p in s.get("parity", {}).items():
        L += ["", f"## PyTorch original vs MLX float16, {size} ({p['clips']} clips, "
              "stratified sample)", "",
              "| | WER | CER | loops | raw WER |", "|---|---|---|---|---|",
              f"| PyTorch fp32 (transformers) | {_f(p['pytorch_fp32']['wer'])} | "
              f"{_f(p['pytorch_fp32']['cer'])} | {p['pytorch_fp32']['loops']} | "
              f"{_f(p['pytorch_fp32_raw_wer'])} |",
              f"| MLX fp16 (this conversion) | {_f(p['mlx_fp16']['wer'])} | "
              f"{_f(p['mlx_fp16']['cer'])} | {p['mlx_fp16']['loops']} | "
              f"{_f(p['mlx_fp16_raw_wer'])} |", "",
              f"Identical normalised outputs: {p['identical_outputs']} of {p['clips']}. "
              f"MLX − PyTorch: {p['mlx_minus_pytorch']['diff_points']:+.2f} WER points, 95% CI "
              f"[{p['mlx_minus_pytorch']['ci95'][0]:+.2f}, "
              f"{p['mlx_minus_pytorch']['ci95'][1]:+.2f}]."]

    if s.get("sample500"):
        L += ["", "## Extra runs on the 500-clip sample (against the stable run, same clips)",
              "", "| run | WER | stable WER | Δ (95% CI) | loops | stable loops | hangs | "
              "fallback clips |", "|---|---|---|---|---|---|---|---|"]
        for n, e in s["sample500"].items():
            d = e["minus_stable"]
            L.append(f"| {n} | {_f(e['run']['wer'])} | {_f(e['stable']['wer'])} | "
                     f"{d['diff_points']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] | "
                     f"{e['run']['loops']} | {e['stable']['loops']} | {e['run']['hangs']} | "
                     f"{e['run']['fallback_clips']} |")

    for sess, e in s.get("speed", {}).items():
        L += ["", f"## Speed session {sess} ({e['clips']} clips, back to back)", "",
              "| run | RTF | median s | p95 s | max s | memory peak GB | same text as full run |",
              "|---|---|---|---|---|---|---|"]
        for n, t in e["runs"].items():
            L.append(f"| {n} | {_f(t['rtf'], 3)} | {_f(t['seconds_median'])} | "
                     f"{_f(t['seconds_p95'])} | {_f(t['seconds_max'], 1)} | "
                     f"{_f(t.get('memory_peak_gb'))} | {t.get('identical_to_full_run', '—')} |")

    empty = {n: r["empty_ref_outputs"] for n, r in runs.items() if r["empty_ref_outputs"]}
    if empty:
        L += ["", "## Clips with an empty reference (not scored): what each run wrote", ""]
        for n, outs in empty.items():
            L.append(f"- {n}: " + "; ".join(f"`{k}` → “{v}”" for k, v in outs.items()))
    return "\n".join(L) + "\n"


def table(lang: Language, runs: dict[str, Path], baseline: str | None = None) -> str:
    """A compact markdown comparison of any run files, scored on the clips they all share,
    with a speaker-level paired bootstrap against `baseline` (default: the first run)."""
    meta = load_meta(lang)
    loaded = {name: load_run(path) for name, path in runs.items()}
    ids = [m["id"] for m in meta if all(m["id"] in r for r in loaded.values())]
    rows = {name: score_clips(r, meta, lang.script, ids) for name, r in loaded.items()}
    base = baseline or next(iter(runs))
    L = [f"Scored on {len(ids)} shared clips; WER/CER in % vs `normalized`, after cleanup.", "",
         "| run | WER | CER | WER verbatim | raw WER | Δ WER vs " + base + " (95% CI, by speaker) "
         "| loops | hangs | RTF | median s | p95 s |", "|---" * 11 + "|"]
    for name, r in rows.items():
        s = summarize(r)
        raw = summarize(score_clips(loaded[name], meta, lang.script, ids,
                                    field="text_raw"))["wer"]
        if name == base:
            delta = "—"
        else:
            b = paired_bootstrap(rows[base], r)
            delta = f"{b['diff_points']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]"
        L.append(f"| {name} | {_f(s['wer'])} | {_f(s['cer'])} | {_f(s['wer_verbatim'])} | "
                 f"{_f(raw)} | {delta} | {s['loops']} | {s['hangs']} | {_f(s['rtf'], 3)} | "
                 f"{_f(s['seconds_median'])} | {_f(s['seconds_p95'])} |")
    return "\n".join(L) + "\n"
