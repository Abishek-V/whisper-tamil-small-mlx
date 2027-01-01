"""Print what to read by hand before writing a model's card notes: its loops (with the
reference), cap hits, outputs in another script, the most-deleted reference words, and the
clips where two runs differ most. Prints references, so the output stays local (never commit
it: IndicVoices references are gated).

    uv run python scripts/read_errors.py tamil small-fp16-stable [medium-fp16-stable]
"""

import sys
from collections import Counter

import jiwer

from indic_whisper_mlx import config, data, languages
from indic_whisper_mlx.score import load_run, normalize, score_clips

lang = languages.get(sys.argv[1])
name = sys.argv[2]
other = sys.argv[3] if len(sys.argv) > 3 else None
clips = config.RESULTS / lang.name / "clips"
meta = data.load_meta(lang)
by_id = {m["id"]: m for m in meta}
run = load_run(clips / f"{name}.jsonl")
ids = [m["id"] for m in meta if m["id"] in run]
rows = score_clips(run, meta, lang.script, ids)


def short(t: str, n: int = 140) -> str:
    return t if len(t) <= n else t[:n] + "…"


print(f"== {name}: {len(rows)} clips")
loops = [r for r in rows if r["loop"]]
print(f"\n== loops: {len(loops)} (repeat {sum(r['loop_repeat'] for r in loops)}, "
      f"cap {sum(r['hit_cap'] for r in loops)})")
kinds = Counter()
for r in loops:
    raw = run[r["id"]]["text_raw"]
    ref = normalize(by_id[r["id"]]["normalized"], strip_tags=True)
    words = normalize(raw).split()
    top = Counter(words).most_common(1)
    kinds[top[0][0] if top else ""] += 1
    print(f"- {r['id']} {r['duration']:.2f}s rep={r['loop_repeat']} cap={r['hit_cap']} "
          f"tokens={r['tokens']}\n    out: {short(raw)}\n    ref: {short(ref)}")
print("\nmost common word in looping outputs:", kinds.most_common(12))

print("\n== outputs with another script or Latin:")
for r in rows:
    if r["other_script"] or r["has_latin"] or r["has_digit"]:
        print(f"- {r['id']}: {short(run[r['id']]['text_raw'])}")

deleted, occur = Counter(), Counter()
for r in rows:
    if r["ref_empty"]:
        continue
    ref = normalize(by_id[r["id"]]["normalized"], strip_tags=True)
    out = jiwer.process_words(ref, r["hyp"])
    refw = ref.split()
    occur.update(refw)
    for chunk in out.alignments[0]:
        if chunk.type == "delete":
            deleted.update(refw[chunk.ref_start_idx:chunk.ref_end_idx])
total_del = sum(deleted.values())
print(f"\n== most-deleted reference words (of {total_del} deletions):")
for w, n in deleted.most_common(15):
    print(f"  {w}: {n} of {occur[w]}")

if other:
    orun = load_run(clips / f"{other}.jsonl")
    orows = {r["id"]: r for r in score_clips(orun, meta, lang.script, ids)}
    diffs = sorted((r["word_errors"] - orows[r["id"]]["word_errors"], r["id"])
                   for r in rows if not r["ref_empty"])
    same = sum(r["hyp"] == orows[r["id"]]["hyp"] for r in rows)
    worse = sum(d > 0 for d, _ in diffs)
    better = sum(d < 0 for d, _ in diffs)
    print(f"\n== against {other}: identical {same}, more errors on {worse}, fewer on {better}")
    for d, i in diffs[-8:][::-1]:
        print(f"- {i} +{d}\n    {name}: {short(run[i]['text_raw'])}\n"
              f"    {other}: {short(orun[i]['text_raw'])}\n"
              f"    ref: {short(normalize(by_id[i]['normalized'], strip_tags=True))}")
