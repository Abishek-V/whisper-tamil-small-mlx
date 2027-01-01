"""Exit 1 unless two run files have the same transcripts on every clip they share (and share
at least `min` clips). Used for the regression check against the Tamil medium release."""
import json
import sys

a, b = sys.argv[1], sys.argv[2]
need = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ra = {(r := json.loads(x))["id"]: r for x in open(a) if x.strip()}
rb = {(r := json.loads(x))["id"]: r for x in open(b) if x.strip()}
ids = sorted(set(ra) & set(rb))
same = sum(ra[i]["text_raw"] == rb[i]["text_raw"] and ra[i]["text"] == rb[i]["text"]
           for i in ids)
print(f"{same} of {len(ids)} transcripts identical ({a} vs {b})")
sys.exit(0 if len(ids) >= need and same == len(ids) else 1)
