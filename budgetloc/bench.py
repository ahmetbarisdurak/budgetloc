"""Benchmark harness: load cached snapshots / features / gold labels and score rankings."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .config import CACHE, DATA
from .data import load_instances
from .graph import FILE, FUNC, Snapshot, snapshot_from_git
from .metrics import acc_at_k, mrr, recall_at_k

FEAT = CACHE / "feat"


@dataclass
class Case:
    inst: dict
    snap: Snapshot
    feats: dict
    gold_files: set
    gold_funcs: set


def load_cases(split: str, limit: int | None = None) -> list[Case]:
    insts = load_instances()[split]
    gold = json.loads((DATA / "gold.json").read_text())
    cases = []
    for r in insts[:limit]:
        snap = snapshot_from_git(r["repo"], r["base_commit"])
        n2i = {nid: i for i, nid in enumerate(snap.node_id)}
        z = np.load(FEAT / f"{r['instance_id']}.sparse.npz")
        feats = {k: z[k] for k in z.files}
        dp = FEAT / f"{r['instance_id']}.dense.npy"
        feats["dense"] = np.load(dp) if dp.exists() else np.zeros(snap.n, dtype=np.float32)
        g = gold[r["instance_id"]]
        cases.append(Case(r, snap, feats, {n2i[x] for x in g["files"]}, {n2i[x] for x in g["functions"]}))
    return cases


def func_order(case: Case, ent_order: np.ndarray) -> list[int]:
    return [int(v) for v in ent_order if case.snap.kind[v] == FUNC]


def score_case(case: Case, ent_order, file_order) -> dict:
    """Per-instance metrics. Function-level metrics are None when the patch edits no existing function."""
    fo = [int(v) for v in file_order[:50]]
    out = {"id": case.inst["instance_id"], "repo": case.inst["repo"]}
    for k in (1, 3, 5):
        out[f"file_acc@{k}"] = acc_at_k(fo, case.gold_files, k)
    out["file_mrr"] = mrr(fo, case.gold_files)
    if case.gold_funcs:
        uo = func_order(case, ent_order[:3000])
        for k in (1, 5, 10, 20):
            out[f"func_acc@{k}"] = acc_at_k(uo, case.gold_funcs, k)
        for k in (10, 50, 100):
            out[f"func_rec@{k}"] = recall_at_k(uo, case.gold_funcs, k)
        out["func_mrr"] = mrr(uo[:1000], case.gold_funcs)
    return out


def aggregate(rows: list[dict], func_only: bool = True) -> dict:
    """Mean metrics (in %). With `func_only`, every metric is computed on the instances whose gold patch
    edits at least one existing function (274 of the 300 Lite instances), as in LocAgent / CoRNStack."""
    sel = [r for r in rows if "func_acc@1" in r] if func_only else rows
    keys = [k for k in sel[0] if k not in ("id", "repo")] if func_only else \
        [k for k in rows[0] if k.startswith("file_")]
    return {"n": len(sel), **{k: 100.0 * float(np.mean([r[k] for r in sel])) for k in keys}}
