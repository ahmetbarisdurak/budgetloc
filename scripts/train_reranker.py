"""Step 4b: train the graph-aware re-ranker on the validation issues (never on SWE-bench Lite).

5-fold cross-validation over issues gives (i) an honest validation estimate, (ii) a feature-group ablation
and (iii) out-of-fold models, so that anything else tuned on validation sees out-of-sample rankings.
The final model is fitted on all validation issues and saved to data/reranker.pkl.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc import rerank as R
from budgetloc.api import load_params
from budgetloc.bench import aggregate, load_cases, score_case
from budgetloc.config import DATA
from budgetloc.graph import FILE
from budgetloc.pipeline import rank
from budgetloc.retrieve import file_aggregate, ranks, rrf

FOLDS = 5


def show(tag, m):
    print(f"{tag:34s} file@1 {m['file_acc@1']:5.1f} @3 {m['file_acc@3']:5.1f} @5 {m['file_acc@5']:5.1f} mrr {m['file_mrr']:5.1f} | "
          f"func@1 {m['func_acc@1']:5.1f} @5 {m['func_acc@5']:5.1f} @10 {m['func_acc@10']:5.1f} @20 {m['func_acc@20']:5.1f} "
          f"mrr {m['func_mrr']:5.1f} R@50 {m['func_rec@50']:5.1f} R@100 {m['func_rec@100']:5.1f}", flush=True)


def orders(case, cand, aux, prob, file_mix):
    snap = case.snap
    ent, fil = snap.kind != FILE, snap.kind == FILE
    e = aux["s_ent"] / max(float(aux["s_ent"].max()), 1e-12) * 1e-3 * ent
    e[cand] = 1 + prob
    e_idx = np.where(ent)[0]
    eo = e_idx[np.argsort(-e[e_idx], kind="stable")]
    pf = np.zeros(snap.n)
    pf[cand] = prob
    fs = rrf([ranks(aux["s_file"], fil), ranks(file_aggregate(snap, pf, how="max"), fil)], [1 - file_mix, file_mix], 10.0)
    f_idx = np.where(fil)[0]
    return eo, f_idx[np.argsort(-fs[f_idx], kind="stable")]


if __name__ == "__main__":
    P, _ = load_params()
    cases = load_cases("valid")
    t0 = time.time()
    data = []
    for c in cases:
        cand, X, aux = R.featurize(c.snap, c.feats, P)
        data.append((cand, X, np.array([int(v) in c.gold_funcs for v in cand]), aux))
    n_pos = int(sum(d[2].sum() for d in data))
    print(f"{len(cases)} issues, {sum(len(d[0]) for d in data)} candidates, {n_pos} positives, "
          f"featurized in {time.time()-t0:.0f}s", flush=True)
    perm = np.random.RandomState(0).permutation(len(cases))
    fold_of = np.empty(len(cases), dtype=int)
    for f in range(FOLDS):
        fold_of[perm[f::FOLDS]] = f

    def cv(mask, file_mix=0.5, keep_models=False, **kw):
        rows, models = [None] * len(cases), []
        for f in range(FOLDS):
            tr = np.where(fold_of != f)[0]
            model = R.fit(np.concatenate([data[i][1] for i in tr])[:, mask], np.concatenate([data[i][2] for i in tr]), **kw)
            models.append(model)
            for i in np.where(fold_of == f)[0]:
                cand, X, y, aux = data[i]
                eo, fo = orders(cases[i], cand, aux, model.predict_proba(X[:, mask])[:, 1], file_mix)
                rows[i] = score_case(cases[i], eo, fo)
        return (aggregate(rows), rows, models) if keep_models else aggregate(rows)

    out = {}
    base_rows = []
    for c in cases:
        r = rank(c.snap, c.feats, P.__class__(**{**P.__dict__, "use_graph": False}))
        base_rows.append(score_case(c, r["ent_order"], r["file_order"]))
    out["first stage"] = aggregate(base_rows)
    show("first stage", out["first stage"])
    full = R.feature_mask()
    best_fm, best = 0.5, None
    for fm in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = cv(full, file_mix=fm)
        show(f"re-ranker file_mix={fm}", m)
        key = m["file_mrr"] + m["file_acc@1"] + m["file_acc@5"]
        if best is None or key > best:
            best, best_fm = key, fm
    m_full, rows_full, fold_models = cv(full, file_mix=best_fm, keep_models=True)
    out["re-ranker"] = m_full
    show(f"RE-RANKER (cv, file_mix={best_fm})", m_full)
    for g in R.GROUPS:
        out[f"- {g}"] = cv(R.feature_mask([g]), file_mix=best_fm)
        show(f"  - {g}", out[f"- {g}"])
    out["- graph - prior"] = cv(R.feature_mask(["graph", "prior"]), file_mix=best_fm)
    show("  - graph - prior", out["- graph - prior"])
    final = R.fit(np.concatenate([d[1] for d in data]), np.concatenate([d[2] for d in data]))
    R.save_model(final, full, meta={"file_mix": best_fm, "n_issues": len(cases), "n_pos": n_pos},
                 fold_models=fold_models, fold_of={c.inst["instance_id"]: int(fold_of[i]) for i, c in enumerate(cases)})
    try:
        from sklearn.inspection import permutation_importance
        Xa, ya = np.concatenate([d[1] for d in data]), np.concatenate([d[2] for d in data])
        sub = np.random.RandomState(0).choice(len(ya), size=min(len(ya), 30000), replace=False)
        pi = permutation_importance(final, Xa[sub], ya[sub], n_repeats=3, random_state=0, scoring="average_precision")
        imp = sorted(zip(R.FEATURES, pi.importances_mean.tolist()), key=lambda t: -t[1])
        out["importance"] = imp
        print("importance:", [(k, round(v, 4)) for k, v in imp[:12]])
    except Exception as e:  # importance is only reported, never used
        print("importance failed:", repr(e))
    (DATA / "reranker_cv.json").write_text(json.dumps({"metrics": out, "file_mix": best_fm,
                                                        "per_instance": rows_full}, default=float))
    print("saved", R.MODEL_FILE)
