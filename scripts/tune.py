"""Step 4: choose hyper-parameters on the validation sample (300 SWE-bench issues disjoint from Lite).
The test set is never touched here.

  stage 1a  entity-level fusion weights      criterion: function MRR + Acc@5 + Acc@10
  stage 1b  file-level fusion weights        criterion: file MRR + Acc@1 + Acc@5
  stage 2   personalised-PageRank parameters criterion: as 1a (coordinate ascent, two sweeps)
"""
import itertools
import json
import sys
from dataclasses import asdict, replace

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.bench import aggregate, load_cases, score_case
from budgetloc.config import DATA
from budgetloc.pipeline import Params, rank


def evaluate(cases, P):
    rows = []
    for c in cases:
        r = rank(c.snap, c.feats, P)
        rows.append(score_case(c, r["ent_order"], r["file_order"]))
    return aggregate(rows)


def crit_func(m):
    return m["func_mrr"] + m["func_acc@5"] + m["func_acc@10"]


def crit_file(m):
    return m["file_mrr"] + m["file_acc@1"] + m["file_acc@5"]


def show(tag, m):
    print(f"{tag:40s} file@1 {m['file_acc@1']:5.1f} @3 {m['file_acc@3']:5.1f} @5 {m['file_acc@5']:5.1f} mrr {m['file_mrr']:5.1f} | "
          f"func@1 {m['func_acc@1']:5.1f} @5 {m['func_acc@5']:5.1f} @10 {m['func_acc@10']:5.1f} "
          f"mrr {m['func_mrr']:5.1f} R@50 {m['func_rec@50']:5.1f} R@100 {m['func_rec@100']:5.1f}", flush=True)


if __name__ == "__main__":
    cases = load_cases("valid")
    print("validation instances:", len(cases), "with gold functions:", sum(bool(c.gold_funcs) for c in cases))
    log = []
    for name, P in (("BM25", Params(1, 0, 0, use_graph=False)), ("Dense", Params(0, 1, 0, use_graph=False)),
                    ("Mention", Params(0, 0, 1, use_graph=False)), ("RRF 1:1:1", Params(use_graph=False))):
        m = evaluate(cases, P)
        show(name, m)
        log.append({"stage": "baseline", "name": name, "metrics": m})
    # ---- stage 1a: entity-level fusion
    best, best_m = None, None
    for wb, wd, wm, k in itertools.product([0.5, 1.0], [1.0, 1.5, 2.0, 3.0], [0.25, 0.5, 1.0], [20.0, 60.0]):
        P = Params(w_bm25=wb, w_dense=wd, w_mention=wm, rrf_k=k, use_graph=False)
        m = evaluate(cases, P)
        show(f"ent bm25={wb} dense={wd} men={wm} k={k:.0f}", m)
        log.append({"stage": "fusion_ent", "params": asdict(P), "metrics": m})
        if best is None or crit_func(m) > crit_func(best_m):
            best, best_m = P, m
    print("-> entity fusion:", best.w_bm25, best.w_dense, best.w_mention, best.rrf_k)
    # ---- stage 1b: file-level fusion
    P, best_m = best, None
    for wb, wd, wm, k in itertools.product([0.5, 1.0], [1.0, 2.0, 3.0, 4.0], [0.5, 1.0], [10.0, 60.0]):
        Q = replace(best, fw=(wb, wd, wm), f_rrf_k=k)
        m = evaluate(cases, Q)
        show(f"file bm25={wb} dense={wd} men={wm} k={k:.0f}", m)
        log.append({"stage": "fusion_file", "params": asdict(Q), "metrics": m})
        if best_m is None or crit_file(m) > crit_file(best_m):
            P, best_m = Q, m
    print("-> file fusion:", P.fw, P.f_rrf_k)
    show("FIRST STAGE (validation)", best_m)
    # ---- stage 2: graph propagation (coordinate ascent, two sweeps)
    G = replace(P, use_graph=True, file_mix=0.0)
    g_m = evaluate(cases, G)
    show("ppr default", g_m)
    grid = {"alpha": [0.3, 0.5, 0.7, 0.85], "seed_k": [1.0, 3.0, 10.0, 30.0], "seed_n": [30, 100, 300],
            "file_seed": [0.0, 0.25, 0.5, 0.75], "file_mix": [0.0, 0.2, 0.35, 0.5]}
    for sweep in range(2):
        for name, values in grid.items():
            for v in values:
                Q = replace(G, **{name: v})
                m = evaluate(cases, Q)
                show(f"ppr[{sweep}] {name}={v}", m)
                log.append({"stage": f"graph{sweep}", "params": asdict(Q), "metrics": m})
                key = crit_file if name == "file_mix" else crit_func
                if key(m) > key(g_m):
                    G, g_m = Q, m
    show("PPR (validation)", g_m)
    (DATA / "params.json").write_text(json.dumps(asdict(G), indent=1))
    (DATA / "tune_log.json").write_text(json.dumps(log))
    print(json.dumps(asdict(G)))
