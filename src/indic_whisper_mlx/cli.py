"""Command line: `uv run iwm <command>`. Run `uv run iwm -h` for the list.

Most commands take a model config (a path, or a key such as `tamil-small`). `iwm run <config>`
does every step in order and skips the ones already done.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from indic_whisper_mlx import config, languages

SAMPLE_SIZE = 500


def sample_file(lang: languages.Language) -> Path:
    return config.RESULTS / lang.name / "sample500.txt"


def read_ids(path: str | Path | None) -> list[str] | None:
    return [x for x in Path(path).read_text().split() if x] if path else None


def cmd_check(a) -> None:
    from indic_whisper_mlx.rules import check

    spec = config.load(a.config)
    result = check(spec, spec.results_dir / f"{spec.size}-check.json")
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit("rule check failed: " + "; ".join(result["problems"]))


def cmd_convert(a) -> None:
    from indic_whisper_mlx.convert import convert

    spec = config.load(a.config)
    out = Path(a.out) if a.out else spec.model_dir("fp16")
    print(convert(out, spec.source, spec.revision, spec.weights_file,
                  keep_positions=not a.sinusoid_positions))


def cmd_quantize(a) -> None:
    from indic_whisper_mlx.convert import quantize

    spec = config.load(a.config)
    for bits in a.bits:
        variant = f"{bits}bit"
        print(quantize(spec.model_dir("fp16"), spec.model_dir(variant), bits, a.group_size))


def cmd_compare(a) -> None:
    from indic_whisper_mlx.convert import compare

    print(json.dumps(compare(Path(a.a), Path(a.b)), indent=2))


def cmd_sample(a) -> None:
    from indic_whisper_mlx.data import load_meta, stratified_sample

    lang = languages.get(a.language)
    ids = stratified_sample(load_meta(lang), a.n, a.seed)
    out = Path(a.out) if a.out else sample_file(lang)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} ids -> {out}")


def cmd_tokens(a) -> None:
    from indic_whisper_mlx.tokens import measure

    lang = languages.get(a.language)
    result = measure(lang, config.RESULTS / lang.name / "tokens.json")
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(f"set tokens_per_second for {lang.name} in languages.py to at least "
                         f"{result['suggested_tokens_per_second']}, then run this again")


def bench_target(a) -> tuple[languages.Language, str, str | None, str]:
    """(language, model folder or repo, revision, run name) for a bench or speed run."""
    if a.baseline:
        b = config.baselines()[a.baseline]
        return languages.get(a.language), b.repo, b.revision, f"{b.key}-{a.decode}"
    spec = config.load(a.config)
    return (spec.language, str(spec.model_dir(a.variant)), None,
            spec.run_name(a.variant, a.decode))


def cmd_bench(a) -> None:
    from indic_whisper_mlx.bench import run

    lang, model, revision, name = bench_target(a)
    if a.pad and not a.out:
        raise SystemExit("--pad needs --out: a padded run must not take the stable run's name")
    ids = read_ids(sample_file(lang) if a.sample else a.ids)
    if a.out:
        out = Path(a.out)
    else:
        sub = "sample500" if a.sample else "clips"
        out = config.RESULTS / lang.name / sub / f"{name}.jsonl"
    run(model, a.decode, out, lang, ids, a.limit, a.pad, revision)


def cmd_parity(a) -> None:
    from indic_whisper_mlx.parity import run

    spec = config.load(a.config)
    out = Path(a.out) if a.out else spec.results_dir / "parity" / f"{spec.size}-pytorch-fp32.jsonl"
    run(spec, read_ids(a.ids or sample_file(spec.language)), out, a.device, warmup=a.warmup)


def cmd_numeric(a) -> None:
    from indic_whisper_mlx.numeric import run

    spec = config.load(a.config)
    out = Path(a.out) if a.out else spec.results_dir / f"{spec.size}-numeric.json"
    run(spec, read_ids(a.ids or sample_file(spec.language)), out, a.device)


def cmd_speed(a) -> None:
    from indic_whisper_mlx.pipeline import speed_session

    session = a.session or date.today().isoformat()
    speed_session(languages.get(a.language), session, a.runs)


def cmd_score(a) -> None:
    from indic_whisper_mlx.report import build

    build(languages.get(a.language), require_full=not a.partial)


def cmd_table(a) -> None:
    from indic_whisper_mlx.report import table

    runs = dict(x.split("=", 1) for x in a.runs)
    print(table(languages.get(a.language), {k: Path(v) for k, v in runs.items()}, a.baseline))


def cmd_release(a) -> None:
    from indic_whisper_mlx.card import release

    release(config.load(a.config), Path(a.out))


def cmd_run(a) -> None:
    from indic_whisper_mlx.pipeline import run_all

    run_all(config.load(a.config), until=a.until, with_speed=not a.no_speed)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="iwm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    def with_config(name: str, help: str):
        s = sub.add_parser(name, help=help)
        s.add_argument("config", help="model config: path or key, e.g. tamil-small")
        return s

    s = with_config("check", "check licence, date and existing MLX versions on Hugging Face")
    s.set_defaults(func=cmd_check)

    s = with_config("convert", "convert the PyTorch original to MLX float16")
    s.add_argument("--out", help="output folder (default: models/<release name>)")
    s.add_argument("--sinusoid-positions", action="store_true",
                   help="drop the trained encoder position table")
    s.set_defaults(func=cmd_convert)

    s = with_config("quantize", "quantise the float16 MLX folder")
    s.add_argument("--bits", type=int, nargs="+", default=[8, 4], choices=[4, 8])
    s.add_argument("--group-size", type=int, default=64)
    s.set_defaults(func=cmd_quantize)

    s = sub.add_parser("compare", help="compare the weights of two MLX folders")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("sample", help="write the fixed stratified sample of clip ids")
    s.add_argument("language")
    s.add_argument("--n", type=int, default=SAMPLE_SIZE)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out")
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("tokens", help="reference tokens per second against the token cap")
    s.add_argument("language")
    s.set_defaults(func=cmd_tokens)

    s = sub.add_parser("bench", help="transcribe IndicVoices clips with an MLX model")
    s.add_argument("config", nargs="?", help="model config (or use --baseline)")
    s.add_argument("--variant", choices=config.VARIANTS, default="fp16")
    s.add_argument("--baseline", help="a baseline from configs/baselines.toml, e.g. turbo")
    s.add_argument("--language", help="with --baseline: the language")
    s.add_argument("--decode", choices=["stable", "default"], default="stable")
    s.add_argument("--pad", action="store_true", help="pad clips to 30 s with silence first")
    s.add_argument("--sample", action="store_true", help="only the 500-clip sample")
    s.add_argument("--ids", help="file of clip ids to transcribe (default: all)")
    s.add_argument("--out")
    s.add_argument("--limit", type=int, help="stop after this many new clips")
    s.set_defaults(func=cmd_bench)

    s = with_config("parity", "run the PyTorch original on the sample")
    s.add_argument("--ids")
    s.add_argument("--out")
    s.add_argument("--device")
    s.add_argument("--warmup", action="store_true", help="one untimed clip first (for timing)")
    s.set_defaults(func=cmd_parity)

    s = with_config("numeric", "teacher-forced logits: PyTorch vs the MLX variants")
    s.add_argument("--ids")
    s.add_argument("--out")
    s.add_argument("--device")
    s.set_defaults(func=cmd_numeric)

    s = sub.add_parser("speed", help="one back-to-back speed session on the sample")
    s.add_argument("language")
    s.add_argument("runs", nargs="+", help="run names, e.g. small-fp16-stable turbo-stable "
                   "small-pytorch-fp32")
    s.add_argument("--session", help="session name (default: today's date)")
    s.set_defaults(func=cmd_speed)

    s = sub.add_parser("score", help="score a language's runs: summary.json and report.md")
    s.add_argument("language")
    s.add_argument("--partial", action="store_true", help="also score incomplete runs")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("table", help="compare run files on their shared clips")
    s.add_argument("language")
    s.add_argument("runs", nargs="+", help="name=path/to/run.jsonl")
    s.add_argument("--baseline")
    s.set_defaults(func=cmd_table)

    s = with_config("release", "render the cards and assemble the upload folders")
    s.add_argument("--out", default="release")
    s.set_defaults(func=cmd_release)

    s = with_config("run", "every step for one model, skipping those already done")
    s.add_argument("--until", help="stop after this step")
    s.add_argument("--no-speed", action="store_true", help="skip the speed session")
    s.set_defaults(func=cmd_run)

    a = p.parse_args(argv)
    if a.func is cmd_bench:
        if a.baseline and not a.language:
            p.error("bench --baseline needs --language")
        if not a.baseline and not a.config:
            p.error("bench needs a config or --baseline")
    a.func(a)


if __name__ == "__main__":
    main()
