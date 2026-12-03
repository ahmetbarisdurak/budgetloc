"""Repository snapshot -> heterogeneous code graph.

Nodes:  file, class, function (methods are functions whose parent is a class).
Edges:  contains (file->entity, class->member), imports (file->file/entity),
        invokes (entity->entity), inherits (class->class), uses (entity->entity, non-call reference).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import CACHE
from .gitio import BlobReader, is_test_path, list_dir_files, list_py_files, repo_git_dir
from .parse import ParsedFile, parse_blob, load_parsed

FILE, CLASS, FUNC = 0, 1, 2
CONTAINS, IMPORTS, INVOKES, INHERITS, USES = 0, 1, 2, 3, 4
EDGE_NAMES = ["contains", "imports", "invokes", "inherits", "uses"]
SNAP_VERSION = 3
SNAP_DIR = CACHE / "snap"


@dataclass
class Snapshot:
    files: list[str]
    shas: list[str]
    node_id: list[str]                 # "path" or "path::qual"
    kind: np.ndarray                   # FILE / CLASS / FUNC
    file_of: np.ndarray                # index into `files`
    name: list[str]                    # short name
    qual: list[str]                    # qualified name ("" for files)
    start: np.ndarray
    end: np.ndarray
    tok_full: np.ndarray               # tokens of the full-fidelity view
    tok_sig: np.ndarray                # tokens of the signature view
    sig: list[str]
    ent_idx: np.ndarray                # index of the entity inside its ParsedFile (-1 for files)
    edges: np.ndarray                  # (E, 3) int32: src, dst, type
    stats: dict = field(default_factory=dict)
    _parsed: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return len(self.node_id)

    def parsed(self, fi: int) -> ParsedFile:
        pf = self._parsed.get(fi)
        if pf is None:
            pf = load_parsed(self.shas[fi])
            self._parsed[fi] = pf
        return pf

    def source(self, v: int) -> str:
        """Full-fidelity source of node v (file head for file nodes, header+attributes for classes)."""
        from .parse import entity_source
        pf = self.parsed(int(self.file_of[v]))
        if self.kind[v] == FILE:
            return pf.head
        return entity_source(pf, pf.entities[int(self.ent_idx[v])])

    def terms(self, v: int) -> dict:
        pf = self.parsed(int(self.file_of[v]))
        if self.kind[v] == FILE:
            return pf.head_terms
        return pf.entities[int(self.ent_idx[v])].terms

    def embed_text(self, v: int) -> str:
        path = self.files[int(self.file_of[v])]
        if self.kind[v] == FILE:
            pf = self.parsed(int(self.file_of[v]))
            return f"{path}\n{pf.doc}\n{pf.head}"
        prefix = "class " if self.kind[v] == CLASS else ""
        return f"{path}\n{prefix}{self.qual[v]}\n{self.source(v)}"


# ----------------------------------------------------------------------------------------------
class _Resolver:
    def __init__(self, files: list[str], parsed: list[ParsedFile]):
        self.files, self.parsed = files, parsed
        pkg_dirs = {f.rsplit("/", 1)[0] if "/" in f else "" for f in files if f.endswith("__init__.py")}
        self.mod2file: dict[str, int] = {}
        self.pkg_of: list[list[str]] = []
        for fi, f in enumerate(files):
            comps = f[:-3].split("/")
            dirs, stem = comps[:-1], comps[-1]
            i = len(dirs)
            while i > 0 and "/".join(dirs[:i]) in pkg_dirs:
                i -= 1
            pkg = dirs[i:]
            mod = pkg if stem == "__init__" else pkg + [stem]
            self.pkg_of.append(pkg)
            if mod:
                self.mod2file.setdefault(".".join(mod), fi)
        self.modprefix = set()
        for m in self.mod2file:
            parts = m.split(".")
            for k in range(1, len(parts) + 1):
                self.modprefix.add(".".join(parts[:k]))
        self.defs: list[dict[str, int]] = [dict() for _ in files]
        self.imps: list[dict[str, tuple]] = [dict() for _ in files]
        self.stars: list[list[str]] = [[] for _ in files]
        self.members: dict[int, dict[str, int]] = {}
        self.bases: dict[int, list[int]] = {}
        self._memo: dict = {}

    def abs_module(self, fi: int, level: int, module: str) -> str | None:
        if level == 0:
            return module
        pkg = self.pkg_of[fi]
        if level - 1 > len(pkg):
            return None
        base = pkg[:len(pkg) - (level - 1)]
        return ".".join(base + ([module] if module else []))

    def add_imports(self, fi: int, pf: ParsedFile):
        tab = self.imps[fi]
        for spec in pf.imports:
            if spec[0] == "import":
                _, mod, asname = spec
                if asname:
                    tab[asname] = ("mod", mod)
                else:
                    tab.setdefault(mod.split(".")[0], ("mod", mod.split(".")[0]))
            else:
                _, level, module, name, asname = spec
                am = self.abs_module(fi, level, module)
                if am is None:
                    continue
                if name == "*":
                    self.stars[fi].append(am)
                else:
                    tab[asname or name] = ("from", am, name)

    def symbol(self, fi: int, name: str, depth: int = 0):
        key = (fi, name)
        if key in self._memo:
            return self._memo[key]
        self._memo[key] = None  # cycle guard
        res = None
        if name in self.defs[fi]:
            res = ("node", self.defs[fi][name])
        elif name in self.imps[fi]:
            spec = self.imps[fi][name]
            if spec[0] == "mod":
                if spec[1] in self.modprefix:
                    res = ("mod", spec[1])
            else:
                _, am, n = spec
                sub = f"{am}.{n}" if am else n
                if sub in self.modprefix:
                    res = ("mod", sub)
                elif am in self.mod2file and depth < 5:
                    tfi = self.mod2file[am]
                    res = self.symbol(tfi, n, depth + 1) or ("file", tfi)
        elif depth < 5:
            for am in self.stars[fi]:
                if am in self.mod2file:
                    res = self.symbol(self.mod2file[am], name, depth + 1)
                    if res:
                        break
        self._memo[key] = res
        return res

    def attr(self, target, attr: str):
        if target is None:
            return None
        if target[0] == "mod":
            sub = f"{target[1]}.{attr}"
            if sub in self.modprefix:
                return ("mod", sub)
            if target[1] in self.mod2file:
                return self.symbol(self.mod2file[target[1]], attr, 1)
            return None
        if target[0] == "node":
            v = self.lookup_member(target[1], attr)
            return ("node", v) if v is not None else None
        return None

    def dotted(self, fi: int, dotted: str):
        parts = dotted.split(".")
        t = self.symbol(fi, parts[0])
        for p in parts[1:]:
            if t is None:
                return None
            t = self.attr(t, p)
        return t

    def lookup_member(self, cls: int, name: str, depth: int = 0, seen=None):
        mem = self.members.get(cls)
        if mem is None:
            return None
        if name in mem:
            return mem[name]
        if depth >= 6:
            return None
        seen = seen or set()
        seen.add(cls)
        for b in self.bases.get(cls, ()):
            if b not in seen:
                r = self.lookup_member(b, name, depth + 1, seen)
                if r is not None:
                    return r
        return None


def build_snapshot(file_entries: list[tuple[str, str, ParsedFile]]) -> Snapshot:
    """file_entries: (path, sha, parsed) for every non-test Python file of the snapshot."""
    file_entries = sorted(file_entries, key=lambda x: x[0])
    files = [f for f, _, _ in file_entries]
    shas = [s for _, s, _ in file_entries]
    parsed = [p for _, _, p in file_entries]
    R = _Resolver(files, parsed)

    node_id, kind, file_of, name, qual, start, end = [], [], [], [], [], [], []
    tok_full, tok_sig, sig, ent_idx = [], [], [], []
    file_node: list[int] = []
    ent_node: list[dict[str, int]] = []
    for fi, (f, pf) in enumerate(zip(files, parsed)):
        file_node.append(len(node_id))
        node_id.append(f); kind.append(FILE); file_of.append(fi); name.append(f.rsplit("/", 1)[-1][:-3])
        qual.append(""); start.append(1); end.append(pf.n_lines)
        tok_full.append(pf.tok_full); tok_sig.append(8); sig.append(pf.doc); ent_idx.append(-1)
        q2n: dict[str, int] = {}
        for ei, e in enumerate(pf.entities):
            v = len(node_id)
            q2n[e.qual] = v
            node_id.append(f"{f}::{e.qual}"); kind.append(CLASS if e.kind == "class" else FUNC)
            file_of.append(fi); name.append(e.name); qual.append(e.qual); start.append(e.start); end.append(e.end)
            tok_full.append(e.tok_full); tok_sig.append(e.tok_sig); sig.append(e.sig); ent_idx.append(ei)
        ent_node.append(q2n)

    edges: set[tuple[int, int, int]] = set()
    method_index: dict[str, list[int]] = {}
    for fi, pf in enumerate(parsed):
        q2n = ent_node[fi]
        for e in pf.entities:
            v = q2n[e.qual]
            if e.parent is None:
                R.defs[fi].setdefault(e.name, v)
                edges.add((file_node[fi], v, CONTAINS))
            else:
                p = q2n.get(e.parent)
                if p is not None:
                    R.members.setdefault(p, {}).setdefault(e.name, v)
                    edges.add((p, v, CONTAINS))
            if e.kind == "class":
                R.members.setdefault(v, {})
            elif e.parent is not None and not e.name.startswith("__"):
                method_index.setdefault(e.name, []).append(v)
        R.add_imports(fi, pf)

    def tnode(t):
        if t is None:
            return None
        if t[0] == "node":
            return t[1]
        if t[0] == "file":
            return file_node[t[1]]
        if t[0] == "mod" and t[1] in R.mod2file:
            return file_node[R.mod2file[t[1]]]
        return None

    # inheritance first (member lookup depends on it)
    for fi, pf in enumerate(parsed):
        for e in pf.entities:
            if e.kind != "class":
                continue
            v = ent_node[fi][e.qual]
            bl = []
            for b in e.bases:
                t = R.dotted(fi, b)
                if t and t[0] == "node" and kind[t[1]] == CLASS and t[1] != v:
                    bl.append(t[1])
                    edges.add((v, t[1], INHERITS))
            R.bases[v] = bl

    n_ref = n_res = 0
    for fi, pf in enumerate(parsed):
        fnode = file_node[fi]
        for spec in pf.imports:
            if spec[0] == "import":
                t = ("mod", spec[1]) if spec[1] in R.modprefix else None
            else:
                am = R.abs_module(fi, spec[1], spec[2])
                if am is None or spec[3] == "*":
                    t = ("mod", am) if am in R.modprefix else None
                else:
                    sub = f"{am}.{spec[3]}" if am else spec[3]
                    if sub in R.modprefix:
                        t = ("mod", sub)
                    elif am in R.mod2file:
                        t = R.symbol(R.mod2file[am], spec[3], 1) or ("file", R.mod2file[am])
                    else:
                        t = None
            d = tnode(t)
            if d is not None and d != fnode:
                edges.add((fnode, d, IMPORTS))

        scopes = [(fnode, None, pf.refs)]
        q2n = ent_node[fi]
        for e in pf.entities:
            v = q2n[e.qual]
            cls = v if e.kind == "class" else (q2n.get(e.parent) if e.parent else None)
            scopes.append((v, cls, e.refs))
        for v, cls, refs in scopes:
            for ref in refs:
                k = ref[0]
                et = INVOKES
                d = None
                if k == "n" or k == "r":
                    d = tnode(R.symbol(fi, ref[1]))
                    if k == "r":
                        et = USES
                elif k == "s":
                    if cls is not None:
                        d = R.lookup_member(cls, ref[1])
                elif k == "sup":
                    if cls is not None:
                        for b in R.bases.get(cls, ()):
                            d = R.lookup_member(b, ref[1])
                            if d is not None:
                                break
                elif k == "a":
                    t = R.dotted(fi, ref[1])
                    if t is not None:
                        d = tnode(R.attr(t, ref[2]))
                    else:
                        head = ref[1].split(".")[0]
                        if head not in R.imps[fi] and head not in R.defs[fi]:
                            cands = method_index.get(ref[2], ())
                            if len(cands) == 1:
                                d = cands[0]
                elif k == "x":
                    cands = method_index.get(ref[1], ())
                    if len(cands) == 1:
                        d = cands[0]
                n_ref += 1
                if d is None or d == v:
                    continue
                n_res += 1
                if kind[d] == FILE:
                    if file_of[d] != fi:
                        edges.add((file_node[fi], d, IMPORTS))
                    continue
                edges.add((v, d, et))
                if kind[d] == CLASS and et == INVOKES:   # Foo(...) also reaches Foo.__init__
                    init = R.lookup_member(d, "__init__")
                    if init is not None and init != v:
                        edges.add((v, init, INVOKES))

    # an INVOKES edge subsumes a USES edge between the same pair
    inv = {(s, d) for s, d, t in edges if t == INVOKES}
    E = np.array(sorted((s, d, t) for s, d, t in edges if not (t == USES and (s, d) in inv)), dtype=np.int32)
    if E.size == 0:
        E = np.zeros((0, 3), dtype=np.int32)
    kind_a = np.array(kind, dtype=np.int8)
    stats = {
        "files": len(files), "classes": int((kind_a == CLASS).sum()), "functions": int((kind_a == FUNC).sum()),
        "parse_fail": sum(1 for p in parsed if not p.ok), "refs": n_ref, "refs_resolved": n_res,
        **{f"e_{EDGE_NAMES[t]}": int((E[:, 2] == t).sum()) for t in range(5)},
    }
    snap = Snapshot(files=files, shas=shas, node_id=node_id, kind=kind_a,
                    file_of=np.array(file_of, dtype=np.int32), name=name, qual=qual,
                    start=np.array(start, dtype=np.int32), end=np.array(end, dtype=np.int32),
                    tok_full=np.array(tok_full, dtype=np.int32), tok_sig=np.array(tok_sig, dtype=np.int32),
                    sig=sig, ent_idx=np.array(ent_idx, dtype=np.int32), edges=E, stats=stats)
    snap._parsed = dict(enumerate(parsed))
    return snap


def snapshot_from_git(repo: str, commit: str, use_cache: bool = True) -> Snapshot:
    p = SNAP_DIR / f"v{SNAP_VERSION}" / f"{repo.replace('/', '__')}@{commit[:12]}.pkl"
    if use_cache and p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    git_dir = repo_git_dir(repo)
    entries = []
    reader = None
    for path, sha in list_py_files(git_dir, commit):
        if is_test_path(path):
            continue
        pf = load_parsed(sha)
        if pf is None:
            reader = reader or BlobReader(git_dir)
            pf = parse_blob(sha, reader.read(sha))
        entries.append((path, sha, pf))
    if reader:
        reader.close()
    snap = build_snapshot(entries)
    p.parent.mkdir(parents=True, exist_ok=True)
    parsed, snap._parsed = snap._parsed, {}
    with open(p, "wb") as f:
        pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
    snap._parsed = parsed
    return snap


def snapshot_from_dir(root: str | Path, include_tests: bool = False) -> Snapshot:
    entries = []
    for path, sha, data in list_dir_files(Path(root)):
        if not include_tests and is_test_path(path):
            continue
        entries.append((path, sha, parse_blob(sha, data)))
    return build_snapshot(entries)
