"""Graph-aware learned re-ranking of function candidates.

The first stage gives a fused ranking. Here every candidate function is described by a small vector of
*repository-agnostic* features (ranks and scores of the three retrievers at function / class / file level,
evidence on its graph neighbours, a few structural priors) and a gradient-boosted model, trained on the
validation issues only, predicts whether the function is edited by the fix.
"""
from __future__ import annotations

import pickle

import numpy as np
import scipy.sparse as sp

from .config import DATA
from .expand import ppr
from .graph import CLASS, CONTAINS, FILE, FUNC, INHERITS, INVOKES, USES, Snapshot
from .pipeline import Params, _seed, first_stage
from .retrieve import file_aggregate, ranks

MODEL_FILE = DATA / "reranker.pkl"

# feature groups (used by the ablation)
GROUPS = {
    "lexical": ["bm25_lr", "bm25_rel", "f_bm25_lr", "f_bm25_rel", "c_bm25_rel"],
    "dense": ["dense_lr", "dense_cos", "dense_gap", "f_dense_lr", "f_dense_gap", "c_dense_gap"],
    "mention": ["men", "men_lr", "f_men", "c_men"],
    "fused": ["fused_lr", "f_fused_lr"],
    "prior": ["is_method", "is_init", "is_private", "is_dunder", "is_nested", "log_tok", "log_nfunc_file"],
    "graph": ["ppr_lr", "caller_max", "caller_top", "callee_max", "callee_top", "use_max", "sib_max", "sib_top",
              "inh_max", "log_in", "log_out", "nb_top10", "file_top10"],
}
FEATURES = [f for g in GROUPS.values() for f in g]


def _adj(snap: Snapshot):
    """Typed adjacency (CSR, A[u, v] = 1 for an edge u -> v of the type), cached on the snapshot."""
    A = snap.__dict__.get("_adj")
    if A is None:
        E, n = snap.edges, snap.n
        A = {}
        for t in (CONTAINS, INVOKES, INHERITS, USES):
            m = E[:, 2] == t
            A[t] = sp.csr_matrix((np.ones(int(m.sum()), dtype=np.float32), (E[m, 0], E[m, 1])), shape=(n, n))
            A[t].data[:] = 1.0
        par = np.full(n, -1, dtype=np.int64)
        m = E[:, 2] == CONTAINS
        par[E[m, 1]] = E[m, 0]
        A["parent"] = par
        snap.__dict__["_adj"] = A
    return A


def _nb_max(A: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    """max over out-neighbours v of x[v] (0 when there is none)."""
    return np.asarray(A.multiply(x[None, :]).max(axis=1).todense()).ravel()


def _logrank(r: np.ndarray, cap: float) -> np.ndarray:
    return np.log(np.minimum(r, cap))


def candidate_pool(snap: Snapshot, s_ent: np.ndarray, n: int = 300, expand_top: int = 10) -> np.ndarray:
    """Top-n functions of the first stage, plus the call/use neighbours and class siblings' callers of the
    best `expand_top` functions (graph-guided expansion of the pool)."""
    funcs = np.where(snap.kind == FUNC)[0]
    order = funcs[np.argsort(-s_ent[funcs], kind="stable")]
    pool = order[:n]
    if expand_top:
        A = _adj(snap)
        top = order[:expand_top]
        ind = np.zeros(snap.n, dtype=np.float32)
        ind[top] = 1.0
        reach = np.zeros(snap.n, dtype=bool)
        for t in (INVOKES, USES):
            reach |= (A[t] @ ind > 0) | (A[t].T @ ind > 0)
        extra = np.where(reach & (snap.kind == FUNC))[0]
        extra = np.setdiff1d(extra, pool, assume_unique=False)
        extra = extra[np.argsort(-s_ent[extra], kind="stable")][:200]
        pool = np.concatenate([pool, extra])
    return pool


def featurize(snap: Snapshot, feats: dict, P: Params, cand: np.ndarray | None = None, n: int = 300,
              expand_top: int = 10):
    """Returns (candidate function nodes, feature matrix [len(cand), len(FEATURES)], aux dict)."""
    ent, fil = snap.kind != FILE, snap.kind == FILE
    func = snap.kind == FUNC
    s_ent, s_file = first_stage(snap, feats, P)
    if cand is None:
        cand = candidate_pool(snap, s_ent, n, expand_top)
    A = _adj(snap)
    par = A["parent"]
    N = float(snap.n)
    cap_e, cap_f = 3000.0, 300.0
    f = {}
    bm, de, me = feats["bm25_ent"].astype(np.float64), feats["dense"].astype(np.float64), feats["mention"].astype(np.float64)
    bm_max = max(float(bm[ent].max()), 1e-9) if ent.any() else 1.0
    de_top = float(de[ent].max()) if ent.any() else 0.0
    f["bm25_lr"] = _logrank(ranks(bm, ent), cap_e)
    f["bm25_rel"] = bm / bm_max
    f["dense_lr"] = _logrank(ranks(de, ent), cap_e)
    f["dense_cos"] = de
    f["dense_gap"] = de_top - de
    f["men"] = me
    f["men_lr"] = _logrank(ranks(me, ent), cap_e)
    r_fused = ranks(s_ent, ent)
    f["fused_lr"] = _logrank(r_fused, cap_e)
    # ---- file level (looked up through file_of)
    fnode = np.where(fil)[0]
    f2n = np.zeros(len(snap.files), dtype=np.int64)
    f2n[snap.file_of[fnode]] = fnode
    my_file = f2n[snap.file_of]
    fb = feats["bm25_file"].astype(np.float64)
    fd = file_aggregate(snap, np.maximum(de, 0) * ent, how="max")
    fm = file_aggregate(snap, me * ent, own=me, how="max")
    f["f_bm25_lr"] = _logrank(ranks(fb, fil), cap_f)[my_file]
    f["f_bm25_rel"] = (fb / max(float(fb.max()), 1e-9))[my_file]
    f["f_dense_lr"] = _logrank(ranks(fd, fil), cap_f)[my_file]
    f["f_dense_gap"] = de_top - fd[my_file]
    f["f_men"] = fm[my_file]
    f["f_fused_lr"] = _logrank(ranks(s_file, fil), cap_f)[my_file]
    # ---- parent class
    has_cls = (par >= 0) & (snap.kind[np.maximum(par, 0)] == CLASS)
    pc = np.maximum(par, 0)
    f["c_bm25_rel"] = np.where(has_cls, bm[pc] / bm_max, 0.0)
    f["c_dense_gap"] = np.where(has_cls, de_top - de[pc], 1.0)
    f["c_men"] = np.where(has_cls, me[pc], 0.0)
    # ---- structural priors
    name = snap.name
    f["is_method"] = has_cls.astype(np.float64)
    f["is_init"] = np.array([nm == "__init__" for nm in name], dtype=np.float64)
    f["is_dunder"] = np.array([nm.startswith("__") and nm.endswith("__") for nm in name], dtype=np.float64)
    f["is_private"] = np.array([nm.startswith("_") and not nm.startswith("__") for nm in name], dtype=np.float64)
    f["is_nested"] = ((par >= 0) & (snap.kind[pc] == FUNC)).astype(np.float64)
    f["log_tok"] = np.log1p(snap.tok_full.astype(np.float64))
    nfunc = np.bincount(snap.file_of[func], minlength=len(snap.files))
    f["log_nfunc_file"] = np.log1p(nfunc[snap.file_of].astype(np.float64))
    # ---- graph evidence: relevance of neighbours (normalised first-stage score, functions/classes only)
    x = (s_ent / max(float(s_ent.max()), 1e-12)) * ent
    top10 = np.zeros(snap.n); top10[np.where(ent & (r_fused <= 10))[0]] = 1.0
    top50 = np.zeros(snap.n); top50[np.where(ent & (r_fused <= 50))[0]] = 1.0
    inv, use, inh, con = A[INVOKES], A[USES], A[INHERITS], A[CONTAINS]
    f["callee_max"] = _nb_max(inv, x)
    f["caller_max"] = _nb_max(inv.T.tocsr(), x)
    f["callee_top"] = inv @ top50
    f["caller_top"] = inv.T @ top50
    f["use_max"] = np.maximum(_nb_max(use, x), _nb_max(use.T.tocsr(), x))
    # siblings: members of the same class
    cls_max = _nb_max(con, x)            # per container: best member
    cls_top = con @ top50
    f["sib_max"] = np.where(has_cls, cls_max[pc], 0.0)
    f["sib_top"] = np.where(has_cls, cls_top[pc] - top50, 0.0)
    # inheritance: overridden / overriding methods = same name in a base or derived class
    inh_sym = (inh + inh.T).tocsr()
    cls_nb_best = _nb_max(inh_sym, cls_max)
    f["inh_max"] = np.where(has_cls, cls_nb_best[pc], 0.0)
    f["log_in"] = np.log1p(np.asarray(inv.sum(0)).ravel() + np.asarray(use.sum(0)).ravel())
    f["log_out"] = np.log1p(np.asarray(inv.sum(1)).ravel() + np.asarray(use.sum(1)).ravel())
    und = (inv + inv.T + use + use.T).tocsr()
    f["nb_top10"] = und @ top10
    f["file_top10"] = np.bincount(snap.file_of, weights=top10, minlength=len(snap.files))[snap.file_of] - top10
    # personalised PageRank from the first-stage seeds
    p = (1 - P.file_seed) * _seed(s_ent, P.seed_n, P.seed_k) + P.file_seed * _seed(s_file, max(5, P.seed_n // 5), P.seed_k)
    pi = ppr(snap, p, P.alpha, P.edge_w)
    f["ppr_lr"] = _logrank(ranks(pi, func), cap_e)
    X = np.stack([np.asarray(f[k], dtype=np.float64)[cand] for k in FEATURES], axis=1).astype(np.float32)
    X[~np.isfinite(X)] = np.log(cap_e)
    return cand, X, {"s_ent": s_ent, "s_file": s_file, "pi": pi}


def feature_mask(drop_groups=()) -> np.ndarray:
    drop = {f for g in drop_groups for f in GROUPS[g]}
    return np.array([f not in drop for f in FEATURES])


def fit(X: np.ndarray, y: np.ndarray, seed: int = 0, **kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                  l2_regularization=1.0, random_state=seed)
    params.update(kw)
    return HistGradientBoostingClassifier(**params).fit(X, y)


def save_model(model, mask, meta=None, fold_models=None, fold_of=None):
    MODEL_FILE.write_bytes(pickle.dumps({"model": model, "mask": mask, "features": FEATURES, "meta": meta or {},
                                         "fold_models": fold_models or [], "fold_of": fold_of or {}}))


def load_model():
    if not MODEL_FILE.exists():
        return None
    return pickle.loads(MODEL_FILE.read_bytes())


def rerank(snap: Snapshot, feats: dict, P: Params, bundle, n: int = 300, expand_top: int = 10,
           file_mix: float | None = None, inst_id: str | None = None):
    """Entity and file rankings with the learned re-ranker on top of the first stage.
    For an issue that was part of the training data (`inst_id` in bundle["fold_of"]) the model of the
    cross-validation fold that did not see it is used, so validation rankings are never in-sample."""
    cand, X, aux = featurize(snap, feats, P, n=n, expand_top=expand_top)
    model = bundle["model"]
    fold = bundle.get("fold_of", {}).get(inst_id)
    if fold is not None:
        model = bundle["fold_models"][fold]
    if file_mix is None:
        file_mix = bundle.get("meta", {}).get("file_mix", 0.5)
    prob = model.predict_proba(X[:, bundle["mask"]])[:, 1]
    s_ent, s_file = aux["s_ent"], aux["s_file"]
    ent, fil = snap.kind != FILE, snap.kind == FILE
    e_score = s_ent / max(float(s_ent.max()), 1e-12) * 1e-3      # tail: first-stage order
    e_score = e_score * ent
    e_score[cand] = 1.0 + prob
    e_idx = np.where(ent)[0]
    e_order = e_idx[np.argsort(-e_score[e_idx], kind="stable")]
    # files: fuse the first-stage file ranking with the best re-ranked function of each file
    pf = np.zeros(snap.n)
    pf[cand] = prob
    f_best = file_aggregate(snap, pf, how="max")
    from .retrieve import rrf
    f_score = rrf([ranks(s_file, fil), ranks(f_best, fil)], [1 - file_mix, file_mix], 10.0)
    f_idx = np.where(fil)[0]
    f_order = f_idx[np.argsort(-f_score[f_idx], kind="stable")]
    return {"ent_order": e_order, "ent_score": e_score, "file_order": f_order, "file_score": f_score,
            "pi": aux["pi"], "cand": cand, "prob": prob}


def rank_mode(snap: Snapshot, feats: dict, P: Params, mode: str, bundle=None, inst_id: str | None = None) -> dict:
    """One entry point for the rankers compared in the paper:
    hyb = fused first stage, ppr = + personalised PageRank, rr = + learned graph-aware re-ranker."""
    from dataclasses import replace
    from .pipeline import rank
    if mode == "hyb":
        return rank(snap, feats, replace(P, use_graph=False))
    if mode == "ppr":
        return rank(snap, feats, replace(P, use_graph=True))
    if mode == "rr":
        return rerank(snap, feats, P, bundle if bundle is not None else load_model(), inst_id=inst_id)
    raise ValueError(mode)
