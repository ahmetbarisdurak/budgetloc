"""First-stage retrievers: BM25 (entity- and file-level), dense similarity, symbol mentions, and fusion."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .graph import CLASS, FILE, FUNC, Snapshot
from .text import bm25_terms

# ------------------------------------------------------------------------------------------ BM25


def _bm25(doc_terms: list[dict], extra: list[dict], q: dict[str, int], k1: float, b: float) -> np.ndarray:
    n = len(doc_terms)
    dl = np.fromiter((sum(d.values()) for d in doc_terms), dtype=np.float64, count=n)
    dl += np.fromiter((sum(e.values()) for e in extra), dtype=np.float64, count=n)
    avgdl = max(dl.mean(), 1.0) if n else 1.0
    qt = list(q)
    tf = np.zeros((n, len(qt)), dtype=np.float32)
    for i in range(n):
        d, e = doc_terms[i], extra[i]
        for j, t in enumerate(qt):
            c = d.get(t, 0) + e.get(t, 0)
            if c:
                tf[i, j] = c
    df = (tf > 0).sum(0)
    idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
    norm = k1 * (1 - b + b * dl / avgdl)
    return ((tf * (k1 + 1)) / (tf + norm[:, None])) @ idf.astype(np.float32)


def bm25_scores(snap: Snapshot, query: str, k1: float = 1.2, b: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Returns (entity-level scores over all nodes, file-level scores placed on file nodes)."""
    q = bm25_terms(query)
    ent_nodes = np.arange(snap.n)
    docs = [snap.terms(v) for v in ent_nodes]
    extra = [bm25_terms(snap.node_id[v]) for v in ent_nodes]
    s_ent = np.asarray(_bm25(docs, extra, q, k1, b), dtype=np.float32)
    file_nodes = np.where(snap.kind == FILE)[0]
    fdocs = [snap.parsed(int(snap.file_of[v])).terms for v in file_nodes]
    fextra = [bm25_terms(snap.node_id[v]) for v in file_nodes]
    s_file = np.zeros(snap.n, dtype=np.float32)
    s_file[file_nodes] = _bm25(fdocs, fextra, q, k1, b)
    return s_ent, s_file


# ------------------------------------------------------------------------------------- mentions

_PATH = re.compile(r"[\w\-./]*\w\.py\b")
_TRACE = re.compile(r'File "([^"]+\.py)", line \d+, in (\w+)')
_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")
_IDENT = re.compile(r"\b[A-Za-z_]\w{2,}\b")
_CODEY = re.compile(r"_|[a-z][A-Z]|[A-Z][a-z]+[A-Z]")


def mention_scores(snap: Snapshot, text: str) -> np.ndarray:
    """Symbolic matching of identifiers, dotted names, file paths and traceback frames in the issue
    against node names. Each distinct mention contributes 1/sqrt(#matching nodes)."""
    idx = getattr(snap, "_name_index", None)
    if idx is None:
        by_name, by_stem = defaultdict(list), defaultdict(list)
        for v in range(snap.n):
            if snap.kind[v] == FILE:
                by_stem[snap.name[v]].append(v)
            else:
                by_name[snap.name[v]].append(v)
        idx = snap._name_index = (by_name, by_stem)
    by_name, by_stem = idx
    s = np.zeros(snap.n, dtype=np.float32)

    def bump(nodes, w):
        if nodes and len(nodes) <= 40:
            for v in nodes:
                s[v] += w / math.sqrt(len(nodes))

    # traceback frames: file + function name
    for path, func in set(_TRACE.findall(text)):
        comps = path.replace("\\", "/").split("/")
        cands = [v for v in by_name.get(func, ()) if _suffix_match(snap.files[int(snap.file_of[v])], comps) >= 2]
        bump(cands, 3.0)
    # file paths
    for path in set(_PATH.findall(text)):
        comps = [c for c in path.split("/") if c and c != "."]
        if not comps:
            continue
        stem = comps[-1][:-3]
        best, best_n = [], 0
        for v in by_stem.get(stem, ()):
            k = _suffix_match(snap.node_id[v], comps)
            if k > best_n:
                best, best_n = [v], k
            elif k == best_n and k > 0:
                best.append(v)
        if best_n >= 2 or (best_n == 1 and len(best) == 1):
            bump(best, 3.0)
    # dotted names: Class.method, module.function, package.module
    dotted_parts = set()
    for d in set(_DOTTED.findall(text)):
        parts = d.split(".")
        if parts[-1] == "py":
            continue
        dotted_parts.update(parts)
        cands = [v for v in by_name.get(parts[-1], ())
                 if snap.qual[v].endswith(".".join(parts[-2:])) or
                 snap.files[int(snap.file_of[v])][:-3].replace("/", ".").endswith(".".join(parts[:-1]))]
        bump(cands, 2.0)
        for k in range(len(parts), 1, -1):   # module path (longest suffix that names a file)
            mods = [v for v in by_stem.get(parts[k - 1], ())
                    if _suffix_match(snap.node_id[v], parts[:k - 1] + [parts[k - 1] + ".py"]) >= 2]
            if mods:
                bump(mods, 2.0)
                break
    # plain identifiers that look like code
    cnt = Counter(_IDENT.findall(text))
    code_spans = " ".join(re.findall(r"`([^`\n]+)`", text))
    in_code = set(_IDENT.findall(code_spans))
    for name in cnt:
        if not (_CODEY.search(name) or name in in_code or name in dotted_parts):
            continue
        bump(by_name.get(name, ()), 1.0)
        if name in by_stem and (_CODEY.search(name) or name in dotted_parts):
            bump(by_stem[name], 0.5)
    return s


def _suffix_match(path: str, comps: list[str]) -> int:
    """Number of trailing path components shared by `path` and `comps`."""
    p = path.split("/")
    k = 0
    while k < len(p) and k < len(comps) and p[-1 - k] == comps[-1 - k]:
        k += 1
    return k


# --------------------------------------------------------------------------------------- fusion


def ranks(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """1-based rank of each masked node by descending score; non-positive scores and unmasked nodes get inf."""
    r = np.full(scores.shape[0], np.inf)
    idx = np.where(mask & (scores > 0))[0]
    order = idx[np.argsort(-scores[idx], kind="stable")]
    r[order] = np.arange(1, len(order) + 1)
    return r


def rrf(rank_lists: list[np.ndarray], weights: list[float], k: float = 60.0) -> np.ndarray:
    s = np.zeros(rank_lists[0].shape[0])
    for r, w in zip(rank_lists, weights):
        if w:
            s += w / (k + r)   # inf rank -> 0
    return s


def file_aggregate(snap: Snapshot, scores: np.ndarray, own: np.ndarray | None = None, how: str = "max") -> np.ndarray:
    """Lift node scores to file nodes (max or sum over the nodes of the file, plus an optional own score)."""
    out = np.zeros(snap.n, dtype=np.float64)
    file_nodes = np.where(snap.kind == FILE)[0]
    agg = np.zeros(len(snap.files))
    if how == "max":
        np.maximum.at(agg, snap.file_of, scores)
    else:
        np.add.at(agg, snap.file_of, scores)
    out[file_nodes] = agg[snap.file_of[file_nodes]]
    if own is not None:
        out[file_nodes] += own[file_nodes]
    return out
