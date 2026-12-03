"""Step 1: download the benchmark, fetch sources, parse every snapshot and build the code graphs."""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.config import DATA
from budgetloc.data import fetch_missing_blobs, gold_locations, load_instances
from budgetloc.graph import snapshot_from_git


def work(inst):
    snap = snapshot_from_git(inst["repo"], inst["base_commit"])
    gold = gold_locations(snap, inst["patch"])
    return inst["instance_id"], snap.stats, {
        "files": [snap.node_id[v] for v in gold["files"]],
        "entities": [snap.node_id[v] for v in gold["entities"]],
        "functions": [snap.node_id[v] for v in gold["functions"]],
        "missing_files": gold["missing_files"], "module_level": gold["module_level"],
    }


if __name__ == "__main__":
    insts = load_instances()
    allinst = insts["test"] + insts["valid"]
    print({k: len(v) for k, v in insts.items()})
    by_repo = defaultdict(list)
    for r in allinst:
        by_repo[r["repo"]].append(r["base_commit"])
    for repo, commits in by_repo.items():
        t = time.time()
        n = fetch_missing_blobs(repo, sorted(set(commits)))
        print(f"{repo}: {len(set(commits))} commits, fetched {n} blobs in {time.time()-t:.0f}s", flush=True)
    stats, gold = {}, {}
    t = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, (iid, st, g) in enumerate(ex.map(work, allinst, chunksize=2)):
            stats[iid], gold[iid] = st, g
            if i % 25 == 0:
                print(i, iid, st, f"{time.time()-t:.0f}s", flush=True)
    (DATA / "snapshot_stats.json").write_text(json.dumps(stats))
    (DATA / "gold.json").write_text(json.dumps(gold))
    print("done", time.time() - t)
