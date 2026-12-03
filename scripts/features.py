"""Step 3: per-issue retrieval features (BM25, dense similarity, symbol mentions) over all graph nodes."""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.config import CACHE, DATA
from budgetloc.data import load_instances
from budgetloc.dense import EmbStore, text_key
from budgetloc.graph import snapshot_from_git
from budgetloc.retrieve import bm25_scores, mention_scores

FEAT = CACHE / "feat"
FEAT.mkdir(parents=True, exist_ok=True)


def sparse_feats(inst):
    out = FEAT / f"{inst['instance_id']}.sparse.npz"
    if out.exists():
        return inst["instance_id"]
    snap = snapshot_from_git(inst["repo"], inst["base_commit"])
    q = inst["problem_statement"]
    be, bf = bm25_scores(snap, q)
    np.savez(out, bm25_ent=be, bm25_file=bf, mention=mention_scores(snap, q))
    return inst["instance_id"]


if __name__ == "__main__":
    insts = load_instances()
    allinst = insts["test"] + insts["valid"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, iid in enumerate(ex.map(sparse_feats, allinst, chunksize=2)):
            if i % 50 == 0:
                print(f"[{time.time()-t0:5.0f}s] sparse {i} {iid}", flush=True)
    if "--sparse-only" in sys.argv:
        sys.exit()
    qz = np.load(CACHE / "queries.npz")
    qvec = {i: v.astype(np.float32) for i, v in zip(qz["ids"], qz["vecs"])}
    by_repo = defaultdict(list)
    for r in allinst:
        by_repo[r["repo"]].append(r)
    for repo, rows in by_repo.items():
        store = EmbStore(repo)
        for r in rows:
            out = FEAT / f"{r['instance_id']}.dense.npy"
            if out.exists():
                continue
            snap = snapshot_from_git(r["repo"], r["base_commit"])
            keys = [text_key(snap.embed_text(v)) for v in range(snap.n)]
            missing = sum(k not in store for k in keys)
            if missing:
                print("WARNING missing embeddings", r["instance_id"], missing, flush=True)
            np.save(out, (store.get(keys) @ qvec[r["instance_id"]]).astype(np.float32))
        print(f"[{time.time()-t0:5.0f}s] dense {repo}", flush=True)
    print("done", time.time() - t0)
