"""`iwm run <config>`: every step for one model, in order. Each step has a test for "already
done", so the command can be rerun after an interruption and continues where it stopped.

Runs that use the GPU go one at a time, each in its own process (a fresh model load, and no
memory left over from the previous run), as the Tamil release did. Long runs are best started
under `caffeinate -i -s -m` so the Mac doesn't sleep.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from indic_whisper_mlx import config
from indic_whisper_mlx.config import ModelSpec
from indic_whisper_mlx.languages import Language


def iwm(*args: str) -> None:
    """Run an `iwm` command in a fresh Python process; stop the pipeline if it fails."""
    cmd = [sys.executable, "-m", "indic_whisper_mlx.cli", *args]
    print(f"== {datetime.now():%Y-%m-%d %H:%M:%S} iwm {' '.join(args)}", flush=True)
    subprocess.run(cmd, check=True)


def line_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def complete(path: Path, ids: list[str]) -> bool:
    return set(ids) <= line_ids(path)


def all_ids(lang: Language) -> list[str]:
    from indic_whisper_mlx.data import load_meta

    return [m["id"] for m in load_meta(lang)]


def sample_ids(lang: Language) -> list[str]:
    path = config.RESULTS / lang.name / "sample500.txt"
    return [x for x in path.read_text().split() if x] if path.exists() else []


def speed_runs(spec: ModelSpec) -> list[str]:
    """What the speed session of `spec` times, back to back: its own variants, the other
    sizes of its language (float16 and 8-bit, where converted), the baselines, and the
    original PyTorch checkpoint."""
    runs = [spec.run_name(v) for v in config.VARIANTS if spec.model_dir(v).is_dir()]
    others = config.specs_for(spec.language.name)
    bases = config.baselines()
    for key in spec.compare_with:
        if key in others and key != spec.size:
            runs += [others[key].run_name(v) for v in ("fp16", "8bit")
                     if others[key].model_dir(v).is_dir()]
        elif key in bases:
            runs.append(f"{key}-stable")
    return runs + [f"{spec.size}-pytorch-fp32"]


def speed_session(lang: Language, session: str, runs: list[str]) -> None:
    """Time `runs` one after another on the 500-clip sample, into speed/<session>/.

    A session is one sitting: its run list is fixed in session.json when it starts, and a
    finished session can't be extended (start a new one instead). A run interrupted halfway
    is started again from scratch, so no run's timing spans two processes. Resuming an
    interrupted session on another day is refused unless `allow_resume` (the ratios would mix
    days)."""
    from indic_whisper_mlx.report import parse_run

    folder = config.RESULTS / lang.name / "speed" / session
    ids = sample_ids(lang)
    if not ids:
        raise SystemExit(f"no sample yet: run `iwm sample {lang.name}` first")
    manifest = folder / "session.json"
    today = datetime.now().date().isoformat()
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if m["runs"] != runs:
            raise SystemExit(f"speed session {session} was started with runs {m['runs']}; "
                             "start a new session for a different list")
        if m["date"] != today:
            raise SystemExit(f"speed session {session} started on {m['date']}; timings from "
                             "different days can't be compared: start a new session")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"runs": runs, "date": today,
                                        "started": datetime.now().isoformat(timespec="seconds"),
                                        "clips": len(ids)}, indent=2))
    specs = config.specs_for(lang.name)
    for name in runs:
        out = folder / f"{name}.jsonl"
        if complete(out, ids):
            continue
        for p in (out, out.with_suffix(".meta.json")):  # never resume a timed run
            p.unlink(missing_ok=True)
        if name.endswith("-pytorch-fp32"):
            spec = specs[name.removesuffix("-pytorch-fp32")]
            iwm("parity", spec.key, "--warmup", "--out", str(out))
            continue
        model, variant, decode = parse_run(name)
        if variant is None:
            iwm("bench", "--baseline", model, "--language", lang.name, "--decode", decode,
                "--sample", "--out", str(out))
        else:
            iwm("bench", specs[model].key, "--variant", variant, "--decode", decode, "--sample",
                "--out", str(out))


def steps(spec: ModelSpec, with_speed: bool = True) -> list[tuple[str, Callable[[], bool],
                                                                   Callable[[], None]]]:
    """(name, done?, do) for every step of `iwm run`."""
    lang, key, res = spec.language, spec.key, spec.results_dir
    out: list[tuple[str, Callable[[], bool], Callable[[], None]]] = []

    def check_done() -> bool:
        p = res / f"{spec.size}-check.json"
        return p.exists() and json.loads(p.read_text()).get("ok", False)

    out.append(("check", check_done, lambda: iwm("check", key)))
    out.append(("convert", lambda: (spec.model_dir("fp16") / "weights.safetensors").exists(),
                lambda: iwm("convert", key)))
    out.append(("quantize", lambda: all((spec.model_dir(v) / "weights.safetensors").exists()
                                        for v in config.QUANTISED),
                lambda: iwm("quantize", key)))
    out.append(("sample", lambda: bool(sample_ids(lang)), lambda: iwm("sample", lang.name)))
    out.append(("tokens", lambda: (res / "tokens.json").exists()
                and json.loads((res / "tokens.json").read_text())["ok"],
                lambda: iwm("tokens", lang.name)))
    for v in config.VARIANTS:
        path = res / "clips" / f"{spec.run_name(v)}.jsonl"
        out.append((f"bench-{v}", lambda p=path: complete(p, all_ids(lang)),
                    lambda v=v: iwm("bench", key, "--variant", v)))
    for b in (k for k in spec.compare_with if k in config.baselines()):
        path = res / "clips" / f"{b}-stable.jsonl"
        out.append((f"bench-{b}", lambda p=path: complete(p, all_ids(lang)),
                    lambda b=b: iwm("bench", "--baseline", b, "--language", lang.name)))
    parity_path = res / "parity" / f"{spec.size}-pytorch-fp32.jsonl"
    out.append(("parity", lambda: complete(parity_path, sample_ids(lang)),
                lambda: iwm("parity", key)))
    out.append(("numeric", lambda: (res / f"{spec.size}-numeric.json").exists(),
                lambda: iwm("numeric", key)))
    default_path = res / "sample500" / f"{spec.run_name('fp16', 'default')}.jsonl"
    out.append(("default-sample", lambda: complete(default_path, sample_ids(lang)),
                lambda: iwm("bench", key, "--decode", "default", "--sample")))
    if with_speed:
        folder = res / "speed" / spec.size

        def speed_done() -> bool:  # a finished session counts, whatever exists since
            m = folder / "session.json"
            return m.exists() and all(complete(folder / f"{r}.jsonl", sample_ids(lang))
                                      for r in json.loads(m.read_text())["runs"])

        out.append(("speed", speed_done,
                    lambda: iwm("speed", lang.name, *speed_runs(spec), "--session", spec.size)))
    out.append(("score", lambda: False, lambda: iwm("score", lang.name)))
    if spec.release:
        out.append(("release", lambda: False, lambda: iwm("release", key)))
    return out


def run_all(spec: ModelSpec, until: str | None = None, with_speed: bool = True) -> None:
    todo = steps(spec, with_speed)
    names = [n for n, _, _ in todo]
    if until and until not in names:
        raise SystemExit(f"unknown step {until!r}; steps: {', '.join(names)}")
    for name, done, do in todo:
        if done():
            print(f"-- {name}: done", flush=True)
        else:
            do()
        if name == until:
            break
