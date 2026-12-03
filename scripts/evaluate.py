"""Step 5: evaluate the LLM-free part of the system and write results/*.json.

  retrieval.json   retrievers, fusion and both graph stages on SWE-bench Lite and on the validation split
                   (bootstrap CIs, paired tests, per-repository breakdown)
  ablation.json    edge-type ablations of the PageRank stage
  budget.json      gold coverage of the context pack as a function of the token budget
The rank prior of the packer is fitted here, on the validation split only (data/pack_params.json).
"""
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.api import load_params, rank_prior
from budgetloc.bench import aggregate, load_cases, score_case
from budgetloc.config import DATA, RESULTS
from budgetloc.expand import pack_budget_aware, pack_rank_order
from budgetloc.graph import EDGE_NAMES
from budgetloc.metrics import bootstrap_ci, paired_bootstrap_p
from budgetloc.pipeline import Params, rank, top_functions
from budgetloc.rerank import load_model, rank_mode

BUDGETS = [500, 1000, 2000, 4000, 8000, 16000]
POOL = 300
MAIN = "ppr"   # the ranker whose output feeds the packer


def fit_prior(cases, orders):
    """P(rank-r function is gold) ~ a / (r + b)^c, least squares in log space on validation rankings."""
    hits, n = np.zeros(POOL), 0
    for c, o in zip(cases, orders):
        if not c.gold_funcs:
            continue
        n += 1
        for i, v in enumerate(top_functions(c.snap, o, POOL)):
            if int(v) in c.gold_funcs:
                hits[i] += 1
    edges = np.unique(np.round(np.logspace(0, np.log10(POOL), 16)).astype(int))
    xs, ys = [], []
    for lo, hi in zip(np.r_[0, edges[:-1]], edges):
        xs.append((lo + 1 + hi) / 2)
        ys.append(max(hits[lo:hi].sum(), 0.25) / ((hi - lo) * n))
    xs, ys = np.array(xs), np.array(ys)
    best = None
    for b in (0.0, 0.5, 1.0, 2.0, 4.0):
        A = np.c_[np.ones_like(xs), -np.log(xs + b)]
        coef, *_ = np.linalg.lstsq(A, np.log(ys), rcond=None)
        err = float(((A @ coef - np.log(ys)) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, {"a": float(np.exp(coef[0])), "b": b, "c": float(coef[1])})
    return best[1], {"rank": xs.tolist(), "p": ys.tolist()}


def systems(P):
    off = dict(use_graph=False, fw=None, f_rrf_k=None)
    return {
        "BM25": lambda c: rank(c.snap, c.feats, Params(1, 0, 0, **off)),
        "Dense": lambda c: rank(c.snap, c.feats, Params(0, 1, 0, **off)),
        "Mention": lambda c: rank(c.snap, c.feats, Params(0, 0, 1, **off)),
        "BM25+Dense": lambda c: rank(c.snap, c.feats, replace(P, w_mention=0, use_graph=False,
                                                                 fw=(P.fw[0], P.fw[1], 0.0) if P.fw else None)),
        "Hybrid": lambda c: rank_mode(c.snap, c.feats, P, "hyb"),
        "Hybrid+PPR": lambda c: rank_mode(c.snap, c.feats, P, "ppr"),
        "Hybrid+Reranker": lambda c: rank_mode(c.snap, c.feats, P, "rr", BUNDLE, inst_id=c.inst["instance_id"]),
    }


def line(name, m):
    print(f"{name:16s} file@1 {m['file_acc@1']:5.1f} @3 {m['file_acc@3']:5.1f} @5 {m['file_acc@5']:5.1f} | "
          f"func@1 {m['func_acc@1']:5.1f} @5 {m['func_acc@5']:5.1f} @10 {m['func_acc@10']:5.1f} "
          f"@20 {m['func_acc@20']:5.1f} mrr {m['func_mrr']:5.1f} R@100 {m['func_rec@100']:5.1f}", flush=True)


def retrieval_table(cases, P):
    table, per_inst, orders_by = {}, {}, {}
    for name, fn in systems(P).items():
        t = time.time()
        res = [fn(c) for c in cases]
        sec = (time.time() - t) / len(cases)
        rows = [score_case(c, r["ent_order"], r["file_order"]) for c, r in zip(cases, res)]
        orders_by[name] = [r["ent_order"] for r in res]
        per_inst[name] = rows
        m = aggregate(rows)
        sel = [r for r in rows if "func_acc@1" in r]
        m["ci"] = {k: [100 * x for x in bootstrap_ci([r[k] for r in sel])]
                   for k in ("file_acc@1", "file_acc@5", "func_acc@1", "func_acc@5", "func_acc@10", "func_mrr")}
        m["all"] = aggregate(rows, func_only=False)
        m["rank_seconds"] = sec
        table[name] = m
        line(name, m)
    sig = {}
    pairs = [("Hybrid", "Dense"), ("Hybrid", "BM25"), ("Hybrid", "BM25+Dense"), ("Hybrid+PPR", "Hybrid"),
             ("Hybrid+Reranker", "Hybrid"), ("Hybrid+Reranker", "Hybrid+PPR")]
    keys = ("file_acc@1", "file_acc@3", "file_acc@5", "file_mrr", "func_acc@1", "func_acc@5", "func_acc@10",
            "func_acc@20", "func_mrr", "func_rec@50", "func_rec@100")
    for a, b in pairs:
        ra = [r for r in per_inst[a] if "func_acc@1" in r]
        rb = [r for r in per_inst[b] if "func_acc@1" in r]
        sig[f"{a} vs {b}"] = {k: {"delta": 100 * float(np.mean([x[k] - y[k] for x, y in zip(ra, rb)])),
                                  "p": paired_bootstrap_p([r[k] for r in ra], [r[k] for r in rb])} for k in keys}
    return table, per_inst, orders_by, sig


if __name__ == "__main__":
    P, extra = load_params()
    BUNDLE = load_model()
    RESULTS.mkdir(exist_ok=True)
    out = {"params": asdict(P)}

    # ---- validation: same table (for the appendix) and the rank prior of the packer
    valid = load_cases("valid")
    print("== validation:", len(valid), "| with gold functions:", sum(bool(c.gold_funcs) for c in valid))
    vt, _, v_orders, vsig = retrieval_table(valid, P)
    out["valid"] = {"table": vt, "significance": vsig}
    name_of = {"hyb": "Hybrid", "ppr": "Hybrid+PPR", "rr": "Hybrid+Reranker"}
    prior, curve = fit_prior(valid, v_orders[name_of[MAIN]])
    extra["prior"] = prior
    (DATA / "pack_params.json").write_text(json.dumps({"beta": extra["beta"], "prior": prior, "curve": curve}))
    print("rank prior (validation):", prior)
    del valid, v_orders

    cases = load_cases("test")
    print("== test:", len(cases), "| with gold functions:", sum(bool(c.gold_funcs) for c in cases))
    table, per_inst, orders_by, sig = retrieval_table(cases, P)
    for k, v in sig.items():
        print(" ", k, {m: (round(x["delta"], 1), round(x["p"], 3)) for m, x in v.items()
                       if m in ("file_acc@1", "func_acc@5", "func_acc@10", "func_mrr", "func_rec@100")})
    per_repo = defaultdict(dict)
    for name in ("BM25", "Dense", "Hybrid", "Hybrid+PPR"):
        by = defaultdict(list)
        for r in per_inst[name]:
            if "func_acc@1" in r:
                by[r["repo"]].append(r)
        for repo, rr in by.items():
            per_repo[repo][name] = {"n": len(rr), "file_acc@1": 100 * np.mean([r["file_acc@1"] for r in rr]),
                                    "func_acc@10": 100 * np.mean([r["func_acc@10"] for r in rr])}
    out["test"] = {"table": table, "significance": sig, "per_repo": per_repo}
    (RESULTS / "retrieval.json").write_text(json.dumps(out, default=float))
    (RESULTS / "per_instance.json").write_text(json.dumps(per_inst, default=float))

    # ---- edge-type ablations of the PageRank stage
    def run(Q):
        rows = []
        for c in cases:
            r = rank(c.snap, c.feats, Q)
            rows.append(score_case(c, r["ent_order"], r["file_order"]))
        return aggregate(rows)

    abl = {"full": {k: v for k, v in table["Hybrid+PPR"].items() if not isinstance(v, dict)},
           "no graph": {k: v for k, v in table["Hybrid"].items() if not isinstance(v, dict)}}
    for t, ename in enumerate(EDGE_NAMES):
        abl[f"- {ename}"] = run(replace(P, edge_w=tuple((0.0, 0.0) if i == t else x for i, x in enumerate(P.edge_w))))
    abl["only contains"] = run(replace(P, edge_w=tuple(x if i == 0 else (0.0, 0.0) for i, x in enumerate(P.edge_w))))
    abl["forward edges only"] = run(replace(P, edge_w=tuple((x[0], 0.0) for x in P.edge_w)))
    for k, m in abl.items():
        print(f"abl {k:20s} file@1 {m['file_acc@1']:5.1f} @5 {m['file_acc@5']:5.1f} func@5 {m['func_acc@5']:5.1f} "
              f"@10 {m['func_acc@10']:5.1f} mrr {m['func_mrr']:5.1f} R@100 {m['func_rec@100']:5.1f}", flush=True)
    (RESULTS / "ablation.json").write_text(json.dumps(abl, default=float))

    # ---- coverage under a token budget
    cov = defaultdict(dict)
    per_cov = defaultdict(dict)
    for B in BUDGETS:
        acc = defaultdict(lambda: defaultdict(list))
        for i, c in enumerate(cases):
            if not c.gold_funcs:
                continue
            for rk, sysname in name_of.items():
                o = top_functions(c.snap, orders_by[sysname][i], POOL)
                packs = {f"{rk}-full": pack_rank_order(c.snap, o, B),
                         f"{rk}-sig": pack_rank_order(c.snap, o, B, fidelity=1)}
                for beta in (0.3, 0.5, 0.7):
                    packs[f"{rk}-mf{int(beta*100)}"] = pack_budget_aware(c.snap, o, rank_prior(len(o), prior), B, beta)
                for pn, pk in packs.items():
                    d = pk.as_dict()
                    a = acc[pn]
                    a["cover_all"].append(float(all(g in d for g in c.gold_funcs)))
                    a["cover_any"].append(float(any(g in d for g in c.gold_funcs)))
                    a["cover_all_full"].append(float(all(d.get(g) == 2 for g in c.gold_funcs)))
                    a["recall"].append(np.mean([g in d for g in c.gold_funcs]))
                    a["items"].append(len(pk.nodes))
                    a["n_full"].append(sum(f == 2 for f in pk.fidelity))
                    a["tokens"].append(pk.tokens)
        for pn, a in acc.items():
            cov[pn][B] = {k: float(np.mean(v)) * (100 if k.startswith(("cover", "recall")) else 1) for k, v in a.items()}
            per_cov[pn][B] = a["cover_all"]
        print(B, {pn: round(cov[pn][B]["cover_all"], 1) for pn in cov if pn.startswith(MAIN)}, flush=True)
    covsig = {}
    for B in BUDGETS:
        a, b = per_cov[f"{MAIN}-mf50"][B], per_cov[f"{MAIN}-full"][B]
        covsig[B] = {"delta": 100 * float(np.mean(np.array(a) - np.array(b))), "p": paired_bootstrap_p(a, b)}
    (RESULTS / "budget.json").write_text(json.dumps({"coverage": cov, "mf50_vs_full": covsig}))
    print("mf50 vs full:", {B: (round(v["delta"], 1), round(v["p"], 4)) for B, v in covsig.items()})
