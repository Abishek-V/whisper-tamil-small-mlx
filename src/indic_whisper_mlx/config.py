"""Model configs: one TOML file per converted model (configs/<language>-<size>.toml), plus the
baseline models every language is compared with (configs/baselines.toml).

A model's dimensions are not in its config: they come from the model's own config.json when
it is converted.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from indic_whisper_mlx.languages import Language, get

HF_USER = "abysss2"  # the Hugging Face account the models are published under
GITHUB_REPO = "Abishek-V/whisper-tamil-small-mlx"
CONFIGS = Path("configs")
MODELS = Path("models")
RESULTS = Path("results")

VARIANTS = ("fp16", "8bit", "4bit")
QUANTISED = {"8bit": 8, "4bit": 4}

_REQUIRED = ("language", "size", "source", "revision", "author", "licence", "base",
             "base_revision", "release_name")


@dataclass(frozen=True)
class ModelSpec:
    key: str  # e.g. "tamil-small" (the config file's name)
    language: Language
    size: str  # "small", "medium", ...
    source: str  # the fine-tune on Hugging Face (transformers weights)
    revision: str  # pinned commit of `source`
    author: str
    licence: str  # Hugging Face licence id, e.g. "apache-2.0"
    base: str  # the OpenAI Whisper model it was fine-tuned from
    base_revision: str  # pinned commit of `base` (its generation config is used for parity)
    release_name: str  # Hugging Face repo name of the float16 conversion
    lab: str = ""
    compare_with: tuple[str, ...] = ()  # other sizes of this language, and baselines
    weights_file: str = "pytorch_model.bin"
    release: bool = True  # False: already published elsewhere (e.g. Tamil medium)
    date_override: str = ""  # a written reason to accept a source changed in 2024 or later
    training_data: str = ""  # as listed on the original card, for the credits
    original_scores: str = ""  # what the original card reports (not headlined: contaminated)
    extra: dict = field(default_factory=dict)

    def model_dir(self, variant: str = "fp16") -> Path:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        return MODELS / (self.release_name if variant == "fp16"
                         else f"{self.release_name}-{variant}")

    def release_repo(self, variant: str = "fp16") -> str:
        return self.model_dir(variant).name

    @property
    def results_dir(self) -> Path:
        return RESULTS / self.language.name

    def run_name(self, variant: str, decode: str = "stable") -> str:
        return f"{self.size}-{variant}-{decode}"


def load(path: str | Path) -> ModelSpec:
    """A ModelSpec from a config file, or from a config key such as "tamil-small"."""
    path = Path(path)
    if not path.suffix:
        path = CONFIGS / f"{path}.toml"
    data = tomllib.loads(path.read_text())
    missing = [k for k in _REQUIRED if not data.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    known = set(ModelSpec.__dataclass_fields__) - {"key", "extra"}
    extra = {k: v for k, v in data.items() if k not in known}
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    data["language"] = get(data["language"])
    data["compare_with"] = tuple(data.get("compare_with", ()))
    return ModelSpec(key=path.stem, **data)


@dataclass(frozen=True)
class Baseline:
    key: str  # e.g. "turbo"; its runs are named "<key>-<decode>"
    repo: str  # an MLX model on Hugging Face
    revision: str
    label: str  # for cards and reports
    url: str = ""


def baselines(path: Path = CONFIGS / "baselines.toml") -> dict[str, Baseline]:
    data = tomllib.loads(path.read_text())
    return {k: Baseline(key=k, **v) for k, v in data.items()}


def specs_for(language: str, configs: Path = CONFIGS) -> dict[str, ModelSpec]:
    """Every model config of a language, by size."""
    out = {}
    for p in sorted(configs.glob(f"{language}-*.toml")):
        s = load(p)
        out[s.size] = s
    return out
