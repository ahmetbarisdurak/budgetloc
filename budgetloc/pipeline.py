"""The BudgetLoc ranking pipeline: fusion of first-stage retrievers -> graph propagation -> rankings."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .expand import DEFAULT_W, ppr
from .graph import CLASS, FILE, FUNC, Snapshot
from .retrieve import file_aggregate, ranks, rrf


@dataclass(frozen=True)
class Params:
    # first-stage fusion (reciprocal rank fusion weights)
    w_bm25: float = 1.0
    w_dense: float = 1.0
    w_mention: float = 1.0
    rrf_k: float = 60.0
    # file-level fusion: weights (bm25, dense, mention) and RRF constant; None = same as entity level
    fw: tuple | None = None
    f_rrf_k: float | None = None
    # graph propagation
    use_graph: bool = True
    alpha: float = 0.5            # restart probability (1.0 = no propagation)
    seed_n: int = 100             # number of entity seeds
    seed_k: float = 10.0          # seed mass ~ 1 / (seed_k + rank)
    file_seed: float = 0.5        # share of the restart mass placed on file nodes
    edge_w: tuple = DEFAULT_W
    # file-level ranking
    file_mix: float = 0.5         # weight of propagated evidence in the file ranking


def first_stage(snap: Snapshot, feats: dict, P: Params):
    """Fused first-stage scores for entity nodes and for file nodes."""
    ent = snap.kind != FILE
    fil = snap.kind == FILE
    s_ent = rrf([ranks(feats["bm25_ent"], ent), ranks(feats["dense"], ent), ranks(feats["mention"], ent)],
                [P.w_bm25, P.w_dense, P.w_mention], P.rrf_k)
    f_dense = file_aggregate(snap, np.maximum(feats["dense"], 0), how="max")
    f_men = file_aggregate(snap, feats["mention"] * ent, own=feats["mention"], how="max")
    s_file = rrf([ranks(feats["bm25_file"], fil), ranks(f_dense, fil), ranks(f_men, fil)],
                 list(P.fw) if P.fw is not None else [P.w_bm25, P.w_dense, P.w_mention],
                 P.f_rrf_k if P.f_rrf_k is not None else P.rrf_k)
    return s_ent, s_file


def _seed(scores: np.ndarray, n: int, k: float) -> np.ndarray:
    p = np.zeros_like(scores)
    idx = np.where(scores > 0)[0]
    top = idx[np.argsort(-scores[idx], kind="stable")[:n]]
    p[top] = 1.0 / (k + np.arange(1, len(top) + 1))
    s = p.sum()
    return p / s if s > 0 else p


def rank(snap: Snapshot, feats: dict, P: Params = Params()) -> dict:
    """Returns entity and file rankings (node indices, best first) with their scores."""
    s_ent, s_file = first_stage(snap, feats, P)
    ent = snap.kind != FILE
    fil = snap.kind == FILE
    if P.use_graph and P.alpha < 1.0:
        p = (1 - P.file_seed) * _seed(s_ent, P.seed_n, P.seed_k) + \
            P.file_seed * _seed(s_file, max(5, P.seed_n // 5), P.seed_k)
        pi = ppr(snap, p, P.alpha, P.edge_w)
        e_score = pi * ent
        # tie-break / tail: first-stage order for nodes the walk never reached
        e_score = e_score + 1e-9 * s_ent
        f_prop = file_aggregate(snap, pi * ent, own=pi * fil, how="sum")
        f_score = rrf([ranks(s_file, fil), ranks(f_prop, fil)], [1 - P.file_mix, P.file_mix], 10.0)
    else:
        pi = None
        e_score, f_score = s_ent, s_file
    e_idx = np.where(ent)[0]
    f_idx = np.where(fil)[0]
    e_order = e_idx[np.argsort(-e_score[e_idx], kind="stable")]
    f_order = f_idx[np.argsort(-f_score[f_idx], kind="stable")]
    return {"ent_order": e_order, "ent_score": e_score, "file_order": f_order, "file_score": f_score, "pi": pi}


def single_retriever(snap: Snapshot, feats: dict, which: str) -> dict:
    """Rankings of one first-stage retriever on its own (baselines)."""
    w = {"bm25": (1, 0, 0), "dense": (0, 1, 0), "mention": (0, 0, 1)}[which]
    return rank(snap, feats, Params(w_bm25=w[0], w_dense=w[1], w_mention=w[2], use_graph=False))


def top_functions(snap: Snapshot, ent_order: np.ndarray, n: int = 300) -> np.ndarray:
    """The n best-ranked function nodes (the candidate pool of the packer)."""
    o = ent_order[snap.kind[ent_order] == FUNC]
    return o[:n]
