"""Step 2: embed every code entity of every snapshot (deduplicated by content) and every issue."""
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.config import CACHE
from budgetloc.data import load_instances
from budgetloc.dense import EmbStore, encode, text_key
from budgetloc.graph import snapshot_from_git

if __name__ == "__main__":
    insts = load_instances()
    allinst = insts["test"] + insts["valid"]
    by_repo = defaultdict(list)
    for r in allinst:
        by_repo[r["repo"]].append(r)
    only = sys.argv[1:] or None
    t0 = time.time()
    for repo, rows in sorted(by_repo.items(), key=lambda kv: len(kv[1])):
        if only and repo not in only:
            continue
        store = EmbStore(repo)
        todo: dict[bytes, str] = {}
        for r in rows:
            snap = snapshot_from_git(r["repo"], r["base_commit"])
            for v in range(snap.n):
                t = snap.embed_text(v)
                k = text_key(t)
                if k not in store and k not in todo:
                    todo[k] = t
            snap._parsed.clear()
        print(f"[{time.time()-t0:6.0f}s] {repo}: {len(rows)} snapshots, {len(todo)} new texts", flush=True)
        n = store.ensure(list(todo.values()),
                         log=lambda a, b: print(f"[{time.time()-t0:6.0f}s]   {a}/{b}", flush=True))
    q = encode([r["problem_statement"] for r in allinst], batch_size=8, max_tokens=1024)
    np.savez(CACHE / "queries.npz", ids=np.array([r["instance_id"] for r in allinst]), vecs=q)
    print("done", time.time() - t0)
