"""Step 1b: enlarge the validation sample from 101 to ~300 issues (SWE-bench test minus Lite, stratified by
repository like Lite). The first 101 instances are kept unchanged; new ones are appended (seed 1)."""
import json
import random
import sys
from collections import defaultdict

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.data import INST_FILE

TARGET = 300

if __name__ == "__main__":
    from datasets import load_dataset
    cur = json.loads(INST_FILE.read_text())
    keep = ("instance_id", "repo", "base_commit", "problem_statement", "patch")
    used = {r["instance_id"] for r in cur["test"]} | {r["instance_id"] for r in cur["valid"]}
    full = [{k: r[k] for k in keep} for r in load_dataset("princeton-nlp/SWE-bench", split="test")
            if r["instance_id"] not in used]
    by_repo = defaultdict(list)
    for r in full:
        by_repo[r["repo"]].append(r)
    lite_count, have = defaultdict(int), defaultdict(int)
    for r in cur["test"]:
        lite_count[r["repo"]] += 1
    for r in cur["valid"]:
        have[r["repo"]] += 1
    rng = random.Random(1)
    extra = []
    for repo, cnt in sorted(lite_count.items()):
        k = max(0, round(cnt * TARGET / len(cur["test"])) - have[repo])
        pool = sorted(by_repo[repo], key=lambda r: r["instance_id"])
        extra.extend(rng.sample(pool, min(k, len(pool))))
    cur["valid"] = cur["valid"] + extra
    INST_FILE.write_text(json.dumps(cur))
    print("validation:", len(cur["valid"]), "added", len(extra), dict(sorted(defaultdict(int, {
        r: sum(x["repo"] == r for x in cur["valid"]) for r in lite_count}).items())))
