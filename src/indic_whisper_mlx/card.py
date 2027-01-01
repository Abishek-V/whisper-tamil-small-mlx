"""Render the model cards and assemble the upload folders, filling every number from the
results files.

Templates (cards/*.template.md) are Python format strings over one context dict built here,
e.g. `{fp16[wer]:.2f}` or `{m[display]}`; literal braces are written `{{` and `}}`. What only
reading the outputs can tell (the model's weak spots, who it suits) lives in
cards/notes/<config key>.md: sections that start with a line `## <name>`, format strings over
the same context, put in at the template's `<!--NOTE:name-->` markers. Rendering refuses to
leave any marker or field unfilled, so a card can't drift from the results.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from indic_whisper_mlx import config
from indic_whisper_mlx.config import GITHUB_REPO, HF_USER, ModelSpec
from indic_whisper_mlx.convert import INFO_FILE, copy_model

CARDS = Path("cards")


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def other_size(spec: ModelSpec, summary: dict) -> ModelSpec | None:
    """The first other size of this language named in compare_with that has results."""
    specs = config.specs_for(spec.language.name)
    for key in spec.compare_with:
        if key in specs and key != spec.size and f"{key}-fp16-stable" in summary["runs"]:
            return specs[key]
    return None


def context(spec: ModelSpec) -> dict:
    res = spec.results_dir
    summary = _load(res / "summary.json")
    if not summary:
        raise SystemExit(f"no {res / 'summary.json'}: run `iwm score {spec.language.name}`")
    runs, size = summary["runs"], spec.size
    fp16 = runs[f"{size}-fp16-stable"]
    check = _load(res / f"{size}-check.json")
    conversion = _load(spec.model_dir("fp16") / INFO_FILE)
    tokens = _load(res / "tokens.json")
    m = {
        "lang": spec.language.name, "display": spec.language.display,
        "code": spec.language.code, "size": size, "Size": size.capitalize(),
        "source": spec.source, "source_url": f"https://huggingface.co/{spec.source}",
        "revision": spec.revision, "revision_short": spec.revision[:7],
        "author": spec.author, "lab": spec.lab, "licence": spec.licence,
        "base": spec.base, "base_url": f"https://huggingface.co/{spec.base}",
        "repo": spec.release_repo("fp16"), "repo_id": f"{HF_USER}/{spec.release_repo('fp16')}",
        "hf_user": HF_USER, "github": f"https://github.com/{GITHUB_REPO}",
        "training_data": spec.training_data, "original_scores": spec.original_scores,
        "revision_date": (check.get("revision_date") or "")[:10],
        "revision_month": _month(check.get("revision_date")),
        "existing_mlx": ", ".join(check.get("existing_mlx_versions", [])) or "none",
        "params_m": round(conversion.get("parameters", 0) / 1e6),
        "positions_diff": conversion.get("positions_max_abs_diff_vs_sinusoids", 0.0),
        "tps": spec.language.tokens_per_second,
        "ref_tps_median": tokens.get("tokens_per_second_median"),
        "empty_refs": fp16["clips"] - fp16["scored_clips"],
    }
    name = spec.source.split("/")[-1]
    *first, last = spec.author.split()
    m |= {"source_name": name, "year": m["revision_date"][:4],
          "author_bib": f"{last}, {' '.join(first)}" if first else last,
          "bib_key": f"{last.lower()}{m['revision_date'][:4]}{name.replace('-', '')}"}
    ctx: dict = {"m": m, "summary": summary, "fp16": fp16, "runs": runs}
    for v in config.QUANTISED:
        name = f"{size}-{v}-stable"
        if name in runs:
            ctx[f"q{v[0]}"] = runs[name]
            ctx[f"gate{v[0]}"] = summary["gate"][name]
    if "turbo-stable" in runs:
        t = runs["turbo-stable"]
        ctx["turbo"] = t
        ctx["vs_turbo"] = t["vs"][f"{size}-fp16-stable"]
        ctx["so_turbo"] = t["script_only"][f"{size}-fp16-stable"]
    samples = summary.get("sample500", {})
    if f"{size}-fp16-default" in samples:
        ctx["dflt"] = samples[f"{size}-fp16-default"]
    if "turbo-default" in samples:
        ctx["turbo_dflt"] = samples["turbo-default"]
    if size in summary.get("parity", {}):
        ctx["parity"] = summary["parity"][size]
    ctx["numeric"] = _load(res / f"{size}-numeric.json")
    other = other_size(spec, summary)
    if other:
        o = runs[f"{other.size}-fp16-stable"]
        ctx["other"] = {"size": other.size, "Size": other.size.capitalize(),
                        "repo_id": f"{HF_USER}/{other.release_repo('fp16')}",
                        "run": o, "vs": fp16["vs"][f"{other.size}-fp16-stable"]}
    sp = summary.get("speed", {}).get(size)
    if sp:
        ctx["speed"] = speed_context(sp, size, other.size if other else None)
    return ctx


def _month(iso: str | None) -> str:
    if not iso:
        return ""
    import calendar

    y, mo = iso[:4], int(iso[5:7])
    return f"{calendar.month_name[mo]} {y}"


def speed_context(sp: dict, size: str, other: str | None) -> dict:
    """Aliases into the speed session, and the ratios a card quotes."""
    r, ratio = sp["runs"], sp["time_ratio"]
    out = {"clips": sp["clips"], "runs": r,
           "date": (sp.get("manifest") or {}).get("date", "")}
    names = {"fp16": f"{size}-fp16-stable", "q8": f"{size}-8bit-stable",
             "q4": f"{size}-4bit-stable", "orig": f"{size}-pytorch-fp32",
             "turbo": "turbo-stable"}
    if other:
        names |= {"other16": f"{other}-fp16-stable", "other8": f"{other}-8bit-stable"}
    for alias, name in names.items():
        if name in r:
            out[alias] = r[name]
    fp = names["fp16"]

    def x(a: str, b: str) -> float | None:
        return ratio.get(a, {}).get(b)

    # "N× faster" numbers: the slower run's time over the faster one's, same session.
    out["orig_over_fp16"] = x(names["orig"], fp)
    out["fp16_over_q8"] = x(fp, names["q8"])
    if other:
        out["other16_over_fp16"] = x(names["other16"], fp)
        out["other8_over_q8"] = x(names["other8"], names["q8"])
    out["turbo_over_fp16"] = x(names["turbo"], fp)
    return out


def quantised_section(spec: ModelSpec, ctx: dict) -> str:
    """The float16 card's note on the smaller versions, from the gate results."""
    lines = []
    base = ctx["fp16"]
    for variant, bits in config.QUANTISED.items():
        q, g = ctx.get(f"q{variant[0]}"), ctx.get(f"gate{variant[0]}")
        if q is None or g is None:
            continue
        ci = f"95% CI {g['ci95'][0]:+.2f} to {g['ci95'][1]:+.2f}"
        hangs = (f", and {q['hangs']} hangs against {g['hangs'][0]}"
                 if q["hangs"] != g["hangs"][0] else "")
        repo = spec.release_repo(variant)
        if g["pass"]:
            lines.append(f"- **{bits}-bit:** [{HF_USER}/{repo}](https://huggingface.co/{HF_USER}/"
                         f"{repo}), {q['weights_gb']:.2f} GB. WER {q['wer']:.2f} against "
                         f"{base['wer']:.2f} for float16 ({g['diff_points']:+.2f} points, {ci}), "
                         f"and {q['loops']} loops against {g['loops'][0]}{hangs}.")
        else:
            lines.append(f"- **{bits}-bit: not released.** It is {q['weights_gb']:.2f} GB, but "
                         f"its WER was {q['wer']:.2f} ({g['diff_points']:+.2f} points, {ci}), "
                         f"with {q['loops']} loops against {g['loops'][0]}{hangs}. That fails "
                         f"the bar set before testing: at most +{ctx['summary']['gate_points']} "
                         f"WER points against float16, and no more loops or hangs.")
    if not lines:
        return "Not made for this model.\n"
    return ("Both were quantised from the float16 conversion and run on the same benchmark:\n\n"
            + "\n".join(lines) + "\n")


def _row(label: str, r: dict) -> str:
    return (f"| {label} | {r['wer']:.2f} | {r['cer']:.2f} | {r['wer_verbatim']:.2f} | "
            f"{r['loops']} | {r['hangs']} |")


def main_table(spec: ModelSpec, ctx: dict) -> str:
    """This model, its other size and turbo on the full split (accuracy only: speeds come
    from the one speed session)."""
    rows = ["| | WER | CER | WER (verbatim) | Loops | Hangs |", "|---|---|---|---|---|---|",
            _row("**This model, recommended settings**", ctx["fp16"]).replace(
                f"| {ctx['fp16']['wer']:.2f} | {ctx['fp16']['cer']:.2f} |",
                f"| **{ctx['fp16']['wer']:.2f}** | **{ctx['fp16']['cer']:.2f}** |", 1)]
    if "other" in ctx:
        o = ctx["other"]
        rows.append(_row(f"[{o['repo_id'].split('/')[-1]}](https://huggingface.co/{o['repo_id']}) "
                         f"({o['size']}), recommended settings", o["run"]))
    if "turbo" in ctx:
        rows.append(_row("[whisper-large-v3-turbo](https://huggingface.co/mlx-community/"
                         "whisper-large-v3-turbo), recommended settings", ctx["turbo"]))
    return "\n".join(rows)


def _labels(ctx: dict) -> list[tuple[str, dict]]:
    out = [("This model", ctx["fp16"])]
    if "other" in ctx:
        out.append((f"{ctx['other']['Size']} ({ctx['other']['repo_id'].split('/')[-1]})",
                    ctx["other"]["run"]))
    if "turbo" in ctx:
        out.append(("whisper-large-v3-turbo", ctx["turbo"]))
    return out


def breakdown(ctx: dict) -> str:
    from indic_whisper_mlx.data import DURATION_BUCKETS

    f = ctx["fp16"]
    scen = [s for s in ("Read", "Extempore", "Conversation") if s in f["by_scenario"]]
    scen += [s for s in f["by_scenario"] if s not in scen]
    durs = [n for _, _, n in DURATION_BUCKETS]
    out = []
    for key, cols, heads in (("by_scenario", scen, scen),
                             ("by_duration", durs, ["under 2 s", *durs[1:]])):
        out += ["| | " + " | ".join(heads) + " |", "|---" * (len(cols) + 1) + "|",
                "| Clips (reference words) | " + " | ".join(
                    f"{f[key][c]['clips']:,} ({f[key][c]['words']:,})" for c in cols) + " |"]
        for label, r in _labels(ctx):
            out.append(f"| {label} | " + " | ".join(
                f"{r[key][c]['wer']:.2f} / {r[key][c]['cer']:.2f}" for c in cols) + " |")
        out.append("")
    return "\n".join(out).rstrip()


def speed_table(spec: ModelSpec, ctx: dict) -> str:
    sp = ctx.get("speed")
    if not sp:
        raise SystemExit("no speed session for this model: run the speed step")
    runs = ctx["runs"]
    size = spec.size
    rows_spec = [("fp16", "This model, float16", f"{size}-fp16-stable"),
                 ("q8", "This model, 8-bit", f"{size}-8bit-stable"),
                 ("q4", "This model, 4-bit", f"{size}-4bit-stable")]
    if "other" in ctx:
        o = ctx["other"]["size"]
        rows_spec += [("other16", f"{o.capitalize()}, float16", f"{o}-fp16-stable"),
                      ("other8", f"{o.capitalize()}, 8-bit", f"{o}-8bit-stable")]
    rows_spec += [("turbo", "whisper-large-v3-turbo", "turbo-stable"),
                  ("orig", "The original (PyTorch, float32)", None)]
    out = [f"One session on {sp['date']}: the same {sp['clips']} clips (a stratified sample of "
           "the benchmark), each model warmed up first, one after another with the GPU to "
           "itself. In earlier tests, speeds varied by up to about 20% between sessions on "
           "this Mac, so only "
           "numbers from one session are compared.", "",
           "| | Weights | Peak memory | Real-time factor | Median s per clip | 95th percentile s |",
           "|---|---|---|---|---|---|"]
    for alias, label, run in rows_spec:
        t = sp.get(alias)
        if t is None:
            continue
        gate = ctx["summary"].get("gate", {}).get(run or "")
        if gate is not None and not gate["pass"]:
            label += " (not released)"
        w = runs.get(run, {}).get("weights_gb") if run else None
        weights = f"{w:.2f} GB" if w else "—"
        mem = f"{t['memory_peak_gb']:.2f} GB" if t.get("memory_peak_gb") else "—"
        out.append(f"| {label} | {weights} | {mem} | {t['rtf']:.3f} | "
                   f"{t['seconds_median']:.2f} | {t['seconds_p95']:.2f} |")
    out += ["", "<sub>Real-time factor = processing time ÷ audio length (0.1 = 6 s per minute "
            "of audio). Peak memory: MLX's peak allocation; for PyTorch, the tensors in use on the "
            "GPU, a narrower measure, so the two aren't directly comparable.</sub>"]
    return "\n".join(out)


def quantized_speed(ctx: dict, variant: str) -> str:
    """The quantised card's speed paragraph, from the one speed session."""
    sp = ctx["speed"]
    q, f = sp.get(f"q{variant[0]}"), sp.get("fp16")
    if not q or not f:
        return ""
    less = 100 * (1 - q["transcribe_seconds"] / f["transcribe_seconds"])
    return (f"**Speed.** In one back-to-back session on {sp['clips']} clips, the 8-bit version "
            f"took {less:.0f}% less time than float16 (real-time factor {q['rtf']:.3f} against "
            f"{f['rtf']:.3f}; median {q['seconds_median']:.2f} s against "
            f"{f['seconds_median']:.2f} s per clip), with a peak of "
            f"{q.get('memory_peak_gb', 0):.2f} GB of memory against "
            f"{f.get('memory_peak_gb', 0):.2f} GB.")


def notes(path: Path) -> dict[str, str]:
    """Sections of a notes file: `## name` lines start each one."""
    if not path.exists():
        raise SystemExit(f"{path} is missing: write the hand-checked notes for this model")
    out, name = {}, None
    for line in path.read_text().splitlines(keepends=True):
        mt = re.match(r"^## (\S+)\s*$", line)
        if mt:
            name = mt.group(1)
            out[name] = ""
        elif name:
            out[name] += line
    return {k: v.strip("\n") for k, v in out.items()}


def render(template: str, ctx: dict, note_texts: dict[str, str]) -> str:
    text = template.format(**ctx)
    for name, body in note_texts.items():
        text = text.replace(f"<!--NOTE:{name}-->", body.format(**ctx))
    left = [ln for ln in text.splitlines() if "<!--" in ln]
    if left:
        raise SystemExit(f"unfilled markers: {left}")
    return text


SPEED_NAMES = ("fp16", "8bit")


def speed_session(summary: dict, needed: list[str]) -> dict:
    """The newest speed session that timed every run in `needed` (so a card never mixes
    sessions)."""
    for _, sess in sorted(summary.get("speed", {}).items(), reverse=True):
        if all(n in sess["runs"] for n in needed):
            return sess
    raise SystemExit(f"no speed session timed all of {needed}")


def released(summary: dict, size: str, variant: str) -> bool:
    if variant == "fp16":
        return f"{size}-fp16-stable" in summary["runs"]
    g = summary.get("gate", {}).get(f"{size}-{variant}-stable")
    return bool(g and g["pass"])


def variant_context(spec: ModelSpec, ctx: dict, variant: str) -> dict:
    """What the top of one card says: headline, the opening lines and the at-a-glance table."""
    summary, m, size = ctx["summary"], ctx["m"], spec.size
    run = ctx["fp16"] if variant == "fp16" else ctx[f"q{variant[0]}"]
    repo = spec.release_repo(variant)
    other = ctx.get("other")
    rows = [(size, "8bit"), (size, "fp16")]
    if other:
        rows.append((other["size"], "8bit" if released(summary, other["size"], "8bit")
                     else "fp16"))
    rows = [(sz, v) for sz, v in rows if released(summary, sz, v)]
    names = [f"{sz}-{v}-stable" for sz, v in rows] + ["turbo-stable"]
    sess = speed_session(summary, names)
    date = (sess.get("manifest") or {}).get("date", "")
    fp, q8 = summary["runs"][f"{size}-fp16-stable"], summary["runs"].get(f"{size}-8bit-stable")
    faster = (sess["time_ratio"][f"{size}-fp16-stable"][f"{size}-8bit-stable"]
              if q8 and released(summary, size, "8bit") else None)

    def link(sz: str, v: str) -> str:
        r = f"{HF_USER}/{config.specs_for(m['lang'])[sz].release_repo(v)}"
        return f"https://huggingface.co/{r}"

    table = ["| | Size | Time per clip (median) | Word errors per 100 words |", "|---|---|---|---|"]
    for sz, v in rows:
        r, t = summary["runs"][f"{sz}-{v}-stable"], sess["runs"][f"{sz}-{v}-stable"]
        label = f"{sz.capitalize()}, {'8-bit' if v == '8bit' else 'float16'}"
        cells = [f"{r['weights_gb']:.2f} GB", f"{t['seconds_median']:.2f} s", f"{r['wer']:.2f}"]
        if sz == size and v == variant:
            table.append(f"| **{label} (this one)** | " + " | ".join(f"**{c}**" for c in cells)
                         + " |")
        else:
            table.append(f"| [{label}]({link(sz, v)}) | " + " | ".join(cells) + " |")
    tr, tt = summary["runs"]["turbo-stable"], sess["runs"]["turbo-stable"]
    table.append(f"| [whisper-large-v3-turbo](https://huggingface.co/mlx-community/"
                 f"whisper-large-v3-turbo) | {tr['weights_gb']:.2f} GB | "
                 f"{tt['seconds_median']:.2f} s | {tr['wer']:.2f} |")
    table += ["", f"Error rates are from {fp['clips']:,} clips of everyday {m['display']} "
              "speech (IndicVoices), none of it in the model's training data; lower is better. "
              f"Times are medians from one session of {sess['clips']} clips on an M5 Mac "
              f"({date}). The rates are high because most clips are casual talk, so compare "
              "the rows rather than reading one number on its own."]

    def half(a: float, b: float) -> str:
        r = a / b
        return "about half the size of" if 0.45 <= r <= 0.6 else f"{100 * r:.0f}% of the size of"

    disp = m["display"]
    if variant == "fp16":
        headline = (f"{disp} speech-to-text that runs on your Mac, offline. This is the float16 "
                    f"version, {fp['weights_gb']:.2f} GB.")
        if faster:
            headline += (f" The [8-bit version]({link(size, '8bit')}) is "
                         f"{half(q8['weights_gb'], fp['weights_gb'])} this one and "
                         f"{faster:.2f}× as fast, with the same accuracy, so most people will "
                         "want that one.")
        kind = "MLX conversion"
        did = ("I converted it to MLX, checked that it gives the same transcripts as the "
               f"original, and tested it on {disp} speech that wasn't in its training data.")
        tags = ""
    else:
        bits = config.QUANTISED[variant]
        headline = (f"{disp} speech-to-text that runs on your Mac, offline. It's "
                    f"{run['weights_gb']:.2f} GB, {half(run['weights_gb'], fp['weights_gb'])} "
                    f"the float16 version and {faster:.2f}× as fast, with the same accuracy.")
        kind = f"{bits}-bit MLX conversion"
        did = (f"I converted it to MLX, quantised it, and tested it on {disp} speech that "
               "wasn't in its training data.")
        tags = f"- {bits}-bit\n- int{bits}\n"
    intro = "The evidence behind the numbers above."
    if variant != "fp16":
        intro += (" These sections cover the float16 version unless they say "
                  f"{config.QUANTISED[variant]}-bit.")
    return {"details_intro": intro,
            "repo": repo, "repo_id": f"{HF_USER}/{repo}", "run": run, "headline": headline,
            "kind": kind, "did": did, "extra_tags": tags, "glance": "\n".join(table)}


def fold(md: str) -> str:
    """Each `## Title` section becomes a closed <details> block; Credits stays open."""
    parts = re.split(r"(?m)^## (.+)$", md)
    out = [parts[0].strip("\n")] if parts[0].strip() else []
    for title, body in zip(parts[1::2], parts[2::2], strict=True):
        body = body.strip("\n")
        if title.startswith("Credits"):
            out.append(f"## {title}\n\n{body}")
        else:
            out.append(f"<details>\n<summary><b>{title}</b></summary>\n\n{body}\n\n</details>")
    return "\n\n".join(out) + "\n"


def esc(t: str) -> str:
    """Generated text is put in like a note, so its literal braces are doubled."""
    return t.replace("{", "{{").replace("}", "}}")


FLOAT16_LABELS = [("**This model, recommended settings**", "**Float16, recommended settings**"),
                  ("| This model, float16 |", "| Float16 |"),
                  ("| This model, 8-bit |", "| 8-bit |"),
                  ("| This model, 4-bit", "| 4-bit"), ("| This model |", "| Float16 |"),
                  ("| This model, mlx-whisper", "| Float16, mlx-whisper")]


def render_top(spec: ModelSpec, ctx: dict, variant: str, note_texts: dict[str, str],
               rest: str, cards: Path = CARDS) -> str:
    v = variant_context(spec, ctx, variant)
    if variant != "fp16":  # on a quantised card, "this model" in the evidence would mislead
        for a, b in FLOAT16_LABELS:
            rest = rest.replace(a, b)
    notes_v = {**note_texts, "glance": esc(v["glance"]), "rest": esc(rest)}
    return render((cards / "card.template.md").read_text(), {**ctx, "v": v}, notes_v)


def render_cards(spec: ModelSpec, cards: Path = CARDS) -> dict[str, str]:
    """{variant: card text} for the float16 card and every quantised variant that passed."""
    ctx = context(spec)
    note_texts = notes(cards / "notes" / f"{spec.key}.md")
    note_texts["quantised"] = esc(quantised_section(spec, ctx))
    note_texts["quantized_speed"] = esc(quantized_speed(ctx, "8bit"))
    note_texts["main_table"] = esc(main_table(spec, ctx))
    note_texts["breakdown"] = esc(breakdown(ctx))
    extra = note_texts.get("speed_extra", "")
    note_texts["speed"] = esc(speed_table(spec, ctx)) + (f"\n\n{extra}" if extra else "")
    evidence = fold(render((cards / "evidence.template.md").read_text(), ctx, note_texts))
    out = {"fp16": render_top(spec, ctx, "fp16", note_texts, evidence, cards)}
    for variant in config.QUANTISED:
        g = ctx.get(f"gate{variant[0]}")
        if g and g["pass"]:
            out[variant] = render_top(spec, ctx, variant, note_texts, evidence, cards)
    return out


def upload_commands(spec: ModelSpec, folders: list[Path]) -> str:
    lines = [f"# {spec.release_name}: upload commands (run them yourself, after reviewing)",
             "", "1. Make the GitHub repo public first (the cards link its code):", "",
             "```sh", f"gh repo edit {GITHUB_REPO} --visibility public "
             "--accept-visibility-change-consequences", "```", "",
             "2. Upload as private, check each page on huggingface.co, then make it public:", "",
             "```sh", f'cd "{Path.cwd()}"']
    for f in folders:
        lines.append(f"uv run hf upload {HF_USER}/{f.name} {f} . --private \\\n"
                     f"  --commit-message \"MLX conversion of {spec.source}\"")
    lines += ["# check the pages, then:"]
    lines += [f"uv run hf repos settings {HF_USER}/{f.name} --public" for f in folders]
    lines += ["```", ""]
    return "\n".join(lines)


def models_table(results: Path | None = None) -> str:
    """The README's table: every model with results, from each language's summary.json.
    Speeds come from the newest speed session that timed the model."""
    results = results or config.RESULTS
    rows = []
    for summary_path in sorted(results.glob("*/summary.json")):
        s = json.loads(summary_path.read_text())
        specs = config.specs_for(s["language"])
        for size, spec in sorted(specs.items(), key=lambda kv: kv[0] != "small"):
            r = s["runs"].get(f"{size}-fp16-stable")
            if r is None:
                continue
            sessions = [v for _, v in sorted(s.get("speed", {}).items())
                        if f"{size}-fp16-stable" in v["runs"]]
            rtf = f"{sessions[-1]['runs'][f'{size}-fp16-stable']['rtf']:.3f}" if sessions else "—"
            g = s.get("gate", {}).get(f"{size}-8bit-stable")
            q8 = ("—" if g is None else
                  f"[{r8['weights_gb']:.2f} GB](https://huggingface.co/{HF_USER}/"
                  f"{spec.release_repo('8bit')})" if g["pass"] and (r8 := s["runs"].get(
                      f"{size}-8bit-stable")) else "failed the bar")
            repo = spec.release_repo("fp16")
            rows.append(f"| {spec.language.display} | {size} | [{HF_USER}/{repo}]"
                        f"(https://huggingface.co/{HF_USER}/{repo}) | [{spec.source}]"
                        f"(https://huggingface.co/{spec.source}) | {r['wer']:.2f} | "
                        f"{r['cer']:.2f} | {rtf} | {r['weights_gb']:.2f} GB | {q8} |")
    head = ["## Models", "",
            "WER and CER in % on the IndicVoices validation split of each language (lower is "
            "better), float16, recommended settings. Real-time factor: processing time ÷ audio "
            "length on an Apple M5, from one back-to-back session per language.", "",
            "| Language | Size | MLX conversion | Original | WER | CER | Real-time factor | "
            "Weights | 8-bit |", "|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(head + rows) + "\n"


def update_readme(readme: Path = Path("README.md")) -> None:
    start, end = "<!-- MODELS -->\n", "<!-- /MODELS -->"
    text = readme.read_text()
    if start not in text or end not in text:
        raise SystemExit(f"{readme} lacks the MODELS markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(head + start + models_table() + end + tail)
    print(f"updated {readme}")


def release(spec: ModelSpec, out: Path = Path("release"), cards: Path = CARDS) -> list[Path]:
    """Render the cards and assemble one upload folder per released model."""
    if not spec.release:
        raise SystemExit(f"{spec.key} is not released from this repo (release = false)")
    texts = render_cards(spec, cards)
    folders = []
    for variant, text in texts.items():
        folder = out / spec.release_repo(variant)
        copy_model(spec.model_dir(variant), folder)
        shutil.copy2("LICENSE", folder / "LICENSE")  # Apache-2.0 §4(a)
        (folder / "README.md").write_text(text)
        folders.append(folder)
        print(f"wrote {folder}")
    (out / f"UPLOAD-{spec.key}.md").write_text(upload_commands(spec, folders))
    print(f"wrote {out / f'UPLOAD-{spec.key}.md'}")
    update_readme()
    return folders
