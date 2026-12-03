"""Analysis: when the first stage misses a gold function, is it a graph neighbour of something it found?
For each split, over the gold functions that are NOT in the top-10 of stage 1, we measure how many lie in the
1-hop neighbourhood of the top-10 (by edge type) and how large that neighbourhood is. -> results/neighbors.json"""
import json
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.api import load_params
from budgetloc.bench import load_cases
from budgetloc.config import RESULTS
from budgetloc.graph import CLASS, FUNC
from budgetloc.pipeline import rank

K = 10


def analyse(cases, P):
    stats = {k: {"hit": 0, "size": []} for k in ("call/use neighbours", "same class", "any 1-hop", "same file")}
    missed, total, nfunc = 0, 0, []
    for c in cases:
        if not c.gold_funcs:
            continue
        snap = c.snap
        order = rank(snap, c.feats, replace(P, use_graph=False))["ent_order"]
        fo = [int(v) for v in order if snap.kind[v] == FUNC]
        top = set(fo[:K])
        E = snap.edges
        m = np.isin(E[:, 2], (2, 4))
        a, b = E[m, 0], E[m, 1]
        tl = list(top)
        nb = set(b[np.isin(a, tl)].tolist()) | set(a[np.isin(b, tl)].tolist())
        nb = {v for v in nb if snap.kind[v] == FUNC} - top
        par = {}
        mc = E[:, 2] == 0
        for x, y in zip(E[mc, 0].tolist(), E[mc, 1].tolist()):
            par[y] = x
        classes = {par[v] for v in top if v in par and snap.kind[par[v]] == CLASS}
        sib = {v for v, p in par.items() if p in classes and snap.kind[v] == FUNC} - top
        files = {int(snap.file_of[v]) for v in top}
        same_file = {int(v) for v in np.where(snap.kind == FUNC)[0] if int(snap.file_of[v]) in files} - top
        sets = {"call/use neighbours": nb, "same class": sib, "any 1-hop": nb | sib, "same file": same_file}
        nfunc.append(int((snap.kind == FUNC).sum()))
        for g in c.gold_funcs:
            total += 1
            if g in top:
                continue
            missed += 1
            for k, s in sets.items():
                stats[k]["hit"] += g in s
        for k, s in sets.items():
            stats[k]["size"].append(len(s))
    return {"gold": total, "missed": missed, "mean_functions": float(np.mean(nfunc)),
            "sets": {k: {"covered_pct": 100 * v["hit"] / max(missed, 1), "mean_size": float(np.mean(v["size"])),
                         "median_size": float(np.median(v["size"]))} for k, v in stats.items()}}


if __name__ == "__main__":
    P, _ = load_params()
    out = {}
    for split in ("valid", "test"):
        out[split] = analyse(load_cases(split), P)
        print(split, json.dumps(out[split], indent=1))
    (RESULTS / "neighbors.json").write_text(json.dumps(out))
