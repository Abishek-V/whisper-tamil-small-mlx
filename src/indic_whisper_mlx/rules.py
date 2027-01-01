"""The release rules, checked against Hugging Face before a model is converted.

- The licence on the model's card must be the one in its config (someone read it).
- The pinned revision must predate IndicVoices (first released in March 2024; the rule uses
  2024-01-01 to be safe), or the benchmark would not be a clean test. A config can accept a
  later model only with a written `date_override` reason.
- Existing MLX versions of the same model are listed, for the card and to avoid duplicating
  someone's work.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from indic_whisper_mlx.config import ModelSpec

CUTOFF = datetime(2024, 1, 1, tzinfo=UTC)


def evaluate(spec: ModelSpec, licence: str | None, revision_date: datetime,
             mlx_versions: list[str]) -> dict:
    """The rule decisions from facts already fetched (kept apart so it can be tested)."""
    problems = []
    if (licence or "").lower() != spec.licence.lower():
        problems.append(f"licence on Hugging Face is {licence!r}, config says {spec.licence!r}")
    if revision_date >= CUTOFF and not spec.date_override:
        problems.append(f"revision dated {revision_date.date()} is not before "
                        f"{CUTOFF.date()}: IndicVoices may be in its training data")
    return {"source": spec.source, "revision": spec.revision, "licence": licence,
            "revision_date": revision_date.isoformat(), "date_override": spec.date_override,
            "existing_mlx_versions": mlx_versions, "problems": problems, "ok": not problems}


def check(spec: ModelSpec, out: Path | None = None) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(spec.source, revision=spec.revision)
    card = info.card_data.to_dict() if info.card_data else {}
    commits = {c.commit_id: c for c in api.list_repo_commits(spec.source)}
    if spec.revision not in commits:
        raise SystemExit(f"{spec.revision} is not a commit of {spec.source}")
    date = commits[spec.revision].created_at
    name = spec.source.split("/")[-1]
    mlx = sorted({m.id for q in (name, f"{spec.language.name}-{spec.size}")
                  for m in api.list_models(search=q, filter="mlx", limit=100)})
    result = evaluate(spec, card.get("license"), date, mlx)
    result["checked"] = datetime.now(UTC).isoformat(timespec="seconds")
    result["files"] = sorted(s.rfilename for s in (info.siblings or []))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return result
