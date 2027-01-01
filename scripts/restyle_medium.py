"""Restyle the published Tamil medium cards to the new layout, for the user to upload.

The medium models were converted and tested in ../whisper-tamil-mlx, so their evidence
sections are taken from the live cards on Hugging Face as they are (their numbers were filled
from that repo's results). The new top (headline, credit, at-a-glance table, good for / not
for) is rendered from this repo's results, like every other card.

    uv run python scripts/restyle_medium.py OUT_DIR
"""

import re
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from indic_whisper_mlx import config
from indic_whisper_mlx.card import context, fold, notes, render_top

RENAME = {"## Recommended settings, explained": "## Why these settings",
          "### Where it falls short": "## Where it falls short",
          "### Speed and memory": "## Speed and memory",
          "## Is it the same model?": "## Is it the same as the original?",
          "## What was changed": "## What I changed",
          "## Accuracy against the float16 version": "## The 8-bit version against float16",
          "## Smaller versions": "## The 8-bit and 4-bit versions"}


OLD_SESSION = ("These numbers are from the full benchmark run, when this card was first "
               "published. The table at the top comes from a later back-to-back session that also "
               "timed the small models; speeds on this Mac vary by a few percent between "
               "sessions, so compare rows within one table.\n\n")


def live(repo: str) -> str:
    return Path(hf_hub_download(repo, "README.md", force_download=True)).read_text()


def section(text: str, start: str, end: str | None = None) -> str:
    body = text[text.index(start):]
    return body[:body.index(end)] if end else body


def tidy(md: str) -> str:
    for a, b in RENAME.items():
        md = md.replace(a, b)
    md = md.replace("([why](#technical-notes))", '(see "Is it the same as the original?" for why)')
    md = re.sub(r"\[([^\]]+)\]\(#[^)]+\)", r"\1", md)  # links into folded sections
    md = md.replace("released after the\nmodel, so it can't have been trained on it)",
                    "released after the\nmodel and not in the original's list of training data)")
    md = md.replace(" (computed before rounding)", "")
    md = md.replace("  0 of its 5,276 outputs had a\n  Latin letter.",
                    "  None of its 5,276 outputs had a Latin letter.")
    md = md.replace("## Speed and memory\n\n", "## Speed and memory\n\n" + OLD_SESSION, 1)
    md = md.replace("Both were quantised from this one",
                    "Both were quantised from the float16 conversion")
    return md.replace("(checked below)", '(see "Is it the same as the original?")')


def main(out: Path) -> None:
    spec = config.load("configs/tamil-medium.toml")
    ctx = context(spec)
    note_texts = notes(Path("cards/notes/tamil-medium.md"))
    fp16_card = live(f"{config.HF_USER}/{spec.release_repo('fp16')}")
    evidence = section(fp16_card, "## Recommended settings, explained")
    for variant in ("fp16", "8bit"):
        rest = evidence
        if variant == "8bit":
            q = live(f"{config.HF_USER}/{spec.release_repo('8bit')}")
            rest = section(q, "## Accuracy against the float16 version",
                           "## Credits and licences") + "\n" + evidence
        text = render_top(spec, ctx, variant, note_texts, fold(tidy(rest)))
        path = out / spec.release_repo(variant) / "README.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
