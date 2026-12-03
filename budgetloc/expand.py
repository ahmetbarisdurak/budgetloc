"""Graph-guided expansion (personalised PageRank over the typed code graph) and budget-aware,
multi-fidelity context packing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .graph import CLASS, FILE, FUNC, Snapshot
from .text import count_tokens

# default edge weights: (forward, backward) per edge type
#                 contains     imports      invokes      inherits     uses
DEFAULT_W = ((1.0, 1.0), (0.3, 0.3), (1.0, 1.0), (1.0, 1.0), (0.5, 0.5))


def transition(snap: Snapshot, w=DEFAULT_W) -> sp.csr_matrix:
    """Column-stochastic transition matrix of the weighted, bidirected code graph."""
    key = ("_T", tuple(map(tuple, w)))
    cache = snap.__dict__.setdefault("_tcache", {})
    if key in cache:
        return cache[key]
    E = snap.edges
    n = snap.n
    fw = np.array([x[0] for x in w])[E[:, 2]]
    bw = np.array([x[1] for x in w])[E[:, 2]]
    A = sp.coo_matrix((np.concatenate([fw, bw]),
                       (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))),
                      shape=(n, n)).tocsr()          # A[u, v] = weight of walking u -> v
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    T = (sp.diags(inv) @ A).T.tocsr()                # T[v, u] = P(u -> v)
    cache[key] = (T, deg > 0)
    return cache[key]


def ppr(snap: Snapshot, p: np.ndarray, alpha: float = 0.5, w=DEFAULT_W, iters: int = 25) -> np.ndarray:
    """Personalised PageRank: pi = alpha * p + (1 - alpha) * T pi  (dangling mass returns to p)."""
    tot = p.sum()
    if tot <= 0:
        return p.astype(np.float64)
    p = p / tot
    if alpha >= 1.0:
        return p
    T, has_out = transition(snap, w)
    pi = p.copy()
    for _ in range(iters):
        dangling = pi[~has_out].sum()
        pi = alpha * p + (1 - alpha) * (T @ pi + dangling * p)
    return pi


# ------------------------------------------------------------------------------------- packing


@dataclass
class Pack:
    nodes: list[int]        # in presentation order
    fidelity: list[int]     # 1 = signature view, 2 = full source
    tokens: int             # estimated prompt tokens of the rendered pack

    def as_dict(self):
        return dict(zip(self.nodes, self.fidelity))


def item_costs(snap: Snapshot, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(signature-view cost, full-view cost) in tokens, including the per-item header."""
    hdr = np.array([count_tokens(snap.node_id[v]) + 6 for v in cand])
    c_sig = hdr + snap.tok_sig[cand]
    c_full = hdr + snap.tok_full[cand]
    return c_sig, np.maximum(c_full, c_sig)


def pack_rank_order(snap: Snapshot, order: np.ndarray, budget: int, fidelity: int = 2,
                    max_item: int | None = None) -> Pack:
    """Baseline packing: walk the ranking and add each item at a fixed fidelity while it fits."""
    c_sig, c_full = item_costs(snap, order)
    cost = c_full if fidelity == 2 else c_sig
    nodes, fid, used, misses = [], [], 0, 0
    for i, v in enumerate(order):
        c = int(cost[i])
        if used + c <= budget and (max_item is None or c <= max_item):
            nodes.append(int(v)); fid.append(fidelity); used += c; misses = 0
        else:
            misses += 1
            if misses >= 25 or budget - used < 15:
                break
    return Pack(nodes, fid, used)


def pack_budget_aware(snap: Snapshot, order: np.ndarray, value: np.ndarray, budget: int,
                      beta: float = 0.5) -> Pack:
    """Multi-fidelity packing as a multiple-choice knapsack, solved greedily by marginal value density.

    Every candidate v with relevance value p(v) offers two views:
        signature view : value beta * p(v),  cost c_sig(v)
        full view      : value        p(v),  cost c_full(v)
    We insert the incremental items (sig, then sig->full upgrade) in decreasing value/cost order.
    If the upgrade is denser than the signature item (tiny functions), the two are merged.
    """
    c_sig, c_full = item_costs(snap, order)
    items = []  # (density, idx, kind, cost, )   kind: 0 = sig, 1 = upgrade, 2 = full directly
    for i in range(len(order)):
        p, a, b = float(value[i]), float(c_sig[i]), float(c_full[i])
        if p <= 0:
            continue
        if b - a < 1e-9 or (1 - beta) * p / (b - a) >= beta * p / a:
            items.append((p / b, i, 2, b))
        else:
            items.append((beta * p / a, i, 0, a))
            items.append(((1 - beta) * p / (b - a), i, 1, b - a))
    items.sort(key=lambda t: -t[0])
    state = {}
    used = 0.0
    for dens, i, kind, cost in items:
        if used + cost > budget:
            continue
        if kind == 1 and state.get(i) != 1:
            continue
        state[i] = 1 if kind == 0 else 2
        used += cost
    idx = sorted(state)   # presentation order = relevance order
    return Pack([int(order[i]) for i in idx], [state[i] for i in idx], int(used))


def pack_relations(snap: Snapshot, nodes: list[int], max_refs: int = 4) -> dict[int, tuple[list[int], list[int]]]:
    """For every pack member: the pack members it calls/uses and the ones that call/use it, as
    1-based candidate numbers (at most `max_refs` each, best-ranked first)."""
    num = {v: k for k, v in enumerate(nodes, start=1)}
    E = snap.edges
    m = np.isin(E[:, 2], (2, 4)) & np.isin(E[:, 0], nodes) & np.isin(E[:, 1], nodes) & (E[:, 0] != E[:, 1])
    out_, in_ = {}, {}
    for a, b in zip(E[m, 0].tolist(), E[m, 1].tolist()):
        out_.setdefault(a, set()).add(num[b])
        in_.setdefault(b, set()).add(num[a])
    return {v: (sorted(out_.get(v, ()))[:max_refs], sorted(in_.get(v, ()))[:max_refs]) for v in nodes}


def _hint_line(rel: tuple[list[int], list[int]]) -> str:
    parts = []
    if rel[0]:
        parts.append("calls " + ", ".join(f"[{k}]" for k in rel[0]))
    if rel[1]:
        parts.append("called by " + ", ".join(f"[{k}]" for k in rel[1]))
    return ("# graph: " + "; ".join(parts)) if parts else ""


def hint_tokens(snap: Snapshot, pack: Pack) -> int:
    rel = pack_relations(snap, pack.nodes)
    return sum(count_tokens(h) + 1 for h in (_hint_line(rel[v]) for v in pack.nodes) if h)


def pack_with_hints(snap: Snapshot, make_pack, budget: int) -> Pack:
    """Build a pack whose rendering *including* the dependency hints fits the budget:
    pack, measure the hint lines, shrink the budget by that amount and repeat (at most 4 rounds)."""
    b = budget
    pack = make_pack(b)
    for _ in range(4):
        h = hint_tokens(snap, pack)
        if pack.tokens + h <= budget:
            break
        b = max(50, b - (pack.tokens + h - budget) - 5)
        pack = make_pack(b)
    pack.tokens += hint_tokens(snap, pack)
    return pack


def render_pack(snap: Snapshot, pack: Pack, hints: bool = False) -> tuple[str, dict[int, int]]:
    """Render a pack as an LLM prompt fragment. Returns (text, {candidate number -> node}).
    With `hints`, each candidate is followed by one line listing its call relations to other candidates."""
    lines, num2node = [], {}
    rel = pack_relations(snap, pack.nodes) if hints else None
    for k, (v, f) in enumerate(zip(pack.nodes, pack.fidelity), start=1):
        num2node[k] = v
        lines.append(f"[{k}] {snap.node_id[v]}")
        if rel is not None:
            h = _hint_line(rel[v])
            if h:
                lines.append(h)
        if f == 2:
            lines.append(snap.source(v))
        else:
            lines.append(snap.sig[v] or snap.name[v])
        lines.append("")
    return "\n".join(lines), num2node
