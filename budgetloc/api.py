"""High-level API: index a repository once, then localize natural-language queries under a token budget."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .config import DATA
from .dense import EmbStore, encode, text_key
from .expand import item_costs, pack_budget_aware, pack_rank_order, render_pack
from .graph import CLASS, EDGE_NAMES, FILE, FUNC, Snapshot, snapshot_from_dir, snapshot_from_git
from .pipeline import Params, rank, top_functions
from .retrieve import bm25_scores, mention_scores

KIND = {FILE: "file", CLASS: "class", FUNC: "function"}


def load_params() -> tuple[Params, dict]:
    """Tuned parameters (scripts/tune.py) and the rank->relevance prior (scripts/evaluate.py), if present."""
    P, extra = Params(), {"beta": 0.5, "prior": None}
    p = DATA / "params.json"
    if p.exists():
        d = json.loads(p.read_text())
        d["edge_w"] = tuple(tuple(x) for x in d["edge_w"])
        if d.get("fw") is not None:
            d["fw"] = tuple(d["fw"])
        P = Params(**d)
    p = DATA / "pack_params.json"
    if p.exists():
        extra.update(json.loads(p.read_text()))
    return P, extra


def rank_prior(n: int, prior: dict | None) -> np.ndarray:
    """P(candidate at rank r is an edit location), a power law fitted on the validation split."""
    a, b, c = (prior or {"a": 0.5, "b": 1.0, "c": 1.0}).values()
    return a / (np.arange(1, n + 1) + b) ** c


class Localizer:
    def __init__(self, snap: Snapshot, namespace: str, params: Params | None = None):
        self.snap = snap
        self.params, self.extra = load_params()
        if params is not None:
            self.params = params
        self.store = EmbStore(namespace)
        self._keys = [text_key(snap.embed_text(v)) for v in range(snap.n)]
        self.store.ensure([snap.embed_text(v) for v in range(snap.n) if self._keys[v] not in self.store])
        self.emb = self.store.get(self._keys)

    @classmethod
    def from_dir(cls, root: str | Path, **kw) -> "Localizer":
        root = Path(root).resolve()
        ns = "local__" + hashlib.sha1(str(root).encode()).hexdigest()[:10]
        return cls(snapshot_from_dir(root), ns, **kw)

    @classmethod
    def from_git(cls, repo: str, commit: str, **kw) -> "Localizer":
        return cls(snapshot_from_git(repo, commit), repo, **kw)

    def features(self, query: str) -> dict:
        be, bf = bm25_scores(self.snap, query)
        qv = encode([query], batch_size=1, max_tokens=1024)[0].astype(np.float32)
        return {"bm25_ent": be, "bm25_file": bf, "mention": mention_scores(self.snap, query),
                "dense": self.emb @ qv}

    def localize(self, query: str, budget: int = 4000, use_graph: bool = True, budget_aware: bool = True,
                 top: int = 30, pool: int = 300) -> dict:
        from dataclasses import replace
        t0 = time.time()
        snap = self.snap
        feats = self.features(query)
        res = rank(snap, feats, replace(self.params, use_graph=use_graph))
        order = top_functions(snap, res["ent_order"], pool)
        if budget_aware:
            pack = pack_budget_aware(snap, order, rank_prior(len(order), self.extra["prior"]), budget,
                                     self.extra["beta"])
        else:
            pack = pack_rank_order(snap, order, budget)
        fid = pack.as_dict()
        # the context pack as the model will read it: one entry per candidate, full source or signature
        c_sig, c_full = item_costs(snap, np.array(pack.nodes, dtype=int))
        items = [{"num": k + 1, "id": int(v), "node_id": snap.node_id[v], "fidelity": int(f),
                  "tokens": int(c_full[k] if f == 2 else c_sig[k]),
                  "text": snap.source(v) if f == 2 else (snap.sig[v] or snap.name[v])}
                 for k, (v, f) in enumerate(zip(pack.nodes, pack.fidelity))]
        show = list(dict.fromkeys([int(v) for v in order[:top]] + pack.nodes))
        rk = {int(v): i + 1 for i, v in enumerate(order)}
        nodes = [{
            "id": int(v), "node_id": snap.node_id[v], "kind": KIND[int(snap.kind[v])],
            "file": snap.files[int(snap.file_of[v])], "name": snap.qual[v] or snap.name[v],
            "lines": [int(snap.start[v]), int(snap.end[v])], "rank": rk.get(int(v)),
            "score": float(res["ent_score"][v]), "fidelity": fid.get(int(v), 0),
            "tokens": int(snap.tok_full[v]), "sig": snap.sig[v],
            "bm25": float(feats["bm25_ent"][v]), "dense": float(feats["dense"][v]),
            "mention": float(feats["mention"][v]),
        } for v in show]
        # induced subgraph over the shown nodes plus their files
        keep = set(show) | {int(f) for f in res["file_order"][:5]}
        file_node = {int(snap.file_of[v]): int(v) for v in np.where(snap.kind == FILE)[0]}
        keep |= {file_node[int(snap.file_of[v])] for v in show}
        E = snap.edges
        m = np.isin(E[:, 0], list(keep)) & np.isin(E[:, 1], list(keep))
        edges = [{"source": int(s), "target": int(d), "type": EDGE_NAMES[t]} for s, d, t in E[m]]
        extra_nodes = [{
            "id": v, "node_id": snap.node_id[v], "kind": "file", "file": snap.node_id[v],
            "name": snap.node_id[v], "lines": [1, int(snap.end[v])], "rank": None,
            "score": float(res["file_score"][v]), "fidelity": 0, "tokens": int(snap.tok_full[v]), "sig": snap.sig[v],
        } for v in sorted(keep - set(show))]
        files = [{"node_id": snap.node_id[int(v)], "score": float(res["file_score"][v])}
                 for v in res["file_order"][:10]]
        return {"nodes": nodes, "context_nodes": extra_nodes, "edges": edges, "files": files,
                "pack": {"tokens": pack.tokens, "budget": budget, "n_full": sum(f == 2 for f in pack.fidelity),
                         "n_sig": sum(f == 1 for f in pack.fidelity)},
                "pack_items": items, "pack_obj": pack, "order": [int(v) for v in order], "seconds": time.time() - t0,
                "stats": {**snap.stats, "nodes": snap.n, "edges": int(len(E))}}

    def llm_select(self, query: str, pack, order: list[int] | None = None) -> dict:
        """One call to the local model. With `order` (the retrieval ranking) the answer is fused with it."""
        from .llm import select
        text, num2node = render_pack(self.snap, pack)
        out = select(query, text, pack.tokens)
        out["nodes"] = [num2node[k] for k in out["locations"] if k in num2node]
        if order is not None:
            out["fused"] = fuse_answer(order, out["nodes"], self.extra.get("llm_fuse_w", 0.5))
        return out


def fuse_answer(order: list[int], selected: list[int], w: float, k: float = 10.0) -> list[int]:
    """Reciprocal-rank fusion of the retrieval order with the model's list (weight w, chosen on validation).

    Same rule as scripts/eval_llm.py: a location the model did not pick keeps its retrieval score, so one
    wrong answer cannot push a good candidate out of the top ten.
    """
    score = {v: 1.0 / (k + i) for i, v in enumerate(order, start=1)}
    for i, v in enumerate(dict.fromkeys(selected), start=1):
        score[v] = score.get(v, 0.0) + w / (k + i)
    return sorted(score, key=lambda v: -score[v])
