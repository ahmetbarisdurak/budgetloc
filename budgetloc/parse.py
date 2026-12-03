"""AST parsing of one Python source file into code entities and unresolved references.

The result is content-addressed (cached by blob hash), so a file that is unchanged between two
commits is parsed, tokenised and counted exactly once.
"""
from __future__ import annotations

import ast
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .config import CACHE
from .text import bm25_terms, count_tokens

PARSE_VERSION = 3
PARSE_DIR = CACHE / "parse"
_DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass
class Entity:
    kind: str            # "function" | "class"
    qual: str            # qualified name inside the file, e.g. "QuerySet.filter"
    name: str
    start: int           # 1-based, inclusive (includes decorators)
    end: int
    parent: str | None   # qual of the enclosing class
    sig: str             # signature (+ first docstring line): the low-fidelity view
    bases: list[str] = field(default_factory=list)
    refs: set = field(default_factory=set)   # unresolved references, see _record
    tok_full: int = 0    # LLM tokens of the full source
    tok_sig: int = 0     # LLM tokens of the signature view
    terms: dict = field(default_factory=dict)  # BM25 term -> tf
    own_end: int = 0     # for classes: last line before the first method (header + attributes)


@dataclass
class ParsedFile:
    ok: bool
    src: str = ""
    entities: list[Entity] = field(default_factory=list)
    imports: list[tuple] = field(default_factory=list)
    refs: set = field(default_factory=set)       # module-level references
    doc: str = ""                                 # module docstring (first line)
    head: str = ""                                # module-level code (imports, constants), truncated
    terms: dict = field(default_factory=dict)     # BM25 terms of the whole file
    head_terms: dict = field(default_factory=dict)
    n_lines: int = 0
    tok_full: int = 0


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _record(node, sink: set, imports: list):
    """Record one AST node's outgoing reference (if any) into `sink`.

    Reference kinds:  ("n", name)        call of a bare name
                      ("s", attr)        self.attr / cls.attr (call or attribute access)
                      ("sup", attr)      super().attr(...)
                      ("a", base, attr)  dotted.base.attr (call or attribute access)
                      ("x", attr)        call of an attribute on an arbitrary expression
                      ("r", name)        bare name used as a value
    """
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Name):
            sink.add(("n", f.id))
        elif isinstance(f, ast.Attribute):
            v = f.value
            if isinstance(v, ast.Name) and v.id in ("self", "cls"):
                sink.add(("s", f.attr))
            elif isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super":
                sink.add(("sup", f.attr))
            else:
                base = _dotted(v)
                if base is not None:
                    sink.add(("a", base, f.attr))
                else:
                    sink.add(("x", f.attr))
    elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        v = node.value
        if isinstance(v, ast.Name) and v.id in ("self", "cls"):
            sink.add(("s", node.attr))
        else:
            base = _dotted(v)
            if base is not None and base not in ("self", "cls"):
                sink.add(("a", base, node.attr))
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        sink.add(("r", node.id))
    elif isinstance(node, ast.Import):
        for a in node.names:
            imports.append(("import", a.name, a.asname))
    elif isinstance(node, ast.ImportFrom):
        for a in node.names:
            imports.append(("from", node.level or 0, node.module or "", a.name, a.asname))


def _signature(node, lines: list[str]) -> str:
    body0 = node.body[0]
    lo, hi = node.lineno - 1, max(node.lineno, body0.lineno - 1)
    sig = " ".join(s.strip() for s in lines[lo:hi]).strip()
    if len(sig) > 300:
        sig = sig[:300] + " ..."
    try:
        doc = ast.get_docstring(node)
    except Exception:
        doc = None
    if doc:
        first = next((l.strip() for l in doc.splitlines() if l.strip()), "")
        if first:
            sig += '  """' + first[:160] + '"""'
    return sig


def parse_source(src: str) -> ParsedFile:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ParsedFile(ok=False, src=src, n_lines=src.count("\n") + 1,
                          terms=bm25_terms(src[:200_000]), tok_full=count_tokens(src[:200_000]))
    lines = src.splitlines()
    pf = ParsedFile(ok=True, src=src, n_lines=len(lines))
    seen: dict[str, int] = {}
    head_spans: list[tuple[int, int]] = []

    def add_entity(node, parent: str | None) -> Entity:
        qual = f"{parent}.{node.name}" if parent else node.name
        if qual in seen:  # e.g. property getter/setter pairs, conditional redefinitions
            seen[qual] += 1
            qual = f"{qual}@{node.lineno}"
        else:
            seen[qual] = 1
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        ent = Entity(kind=kind, qual=qual, name=node.name, start=start, end=node.end_lineno,
                     parent=parent, sig=_signature(node, lines))
        for d in node.decorator_list:
            for sub in ast.walk(d):
                _record(sub, ent.refs, pf.imports)
        pf.entities.append(ent)
        return ent

    def scan(node, parent: str | None, sink: set, toplevel: bool):
        """Walk statements that belong to a module/class scope."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ent = add_entity(child, parent)
                for sub in ast.walk(child):
                    if sub is not child:
                        _record(sub, ent.refs, pf.imports)
            elif isinstance(child, ast.ClassDef):
                ent = add_entity(child, parent)
                for b in child.bases:
                    d = _dotted(b)
                    if d:
                        ent.bases.append(d)
                for kw in child.keywords:
                    for sub in ast.walk(kw):
                        _record(sub, ent.refs, pf.imports)
                first_def = [c.lineno for c in ast.walk(child)
                             if isinstance(c, _DEF) and c is not child]
                decos = [d.lineno for c in ast.walk(child) if isinstance(c, _DEF) and c is not child
                         for d in c.decorator_list]
                ent.own_end = min(first_def + decos + [child.end_lineno + 1]) - 1
                scan(child, ent.qual, ent.refs, False)
            else:
                _record(child, sink, pf.imports)
                if toplevel and isinstance(child, ast.stmt) and node is tree:
                    head_spans.append((child.lineno, child.end_lineno))
                scan(child, parent, sink, toplevel)

    scan(tree, None, pf.refs, True)

    try:
        d = ast.get_docstring(tree)
    except Exception:
        d = None
    pf.doc = next((l.strip() for l in (d or "").splitlines() if l.strip()), "")[:200]
    head_lines: list[str] = []
    for lo, hi in head_spans:
        head_lines.extend(lines[lo - 1:hi])
        if sum(len(x) for x in head_lines) > 3000:
            break
    pf.head = "\n".join(head_lines)[:3000]
    pf.head_terms = bm25_terms(pf.head)
    pf.terms = bm25_terms(src[:400_000])
    pf.tok_full = count_tokens(src[:400_000])
    for e in pf.entities:
        body = entity_source(pf, e)
        e.terms = bm25_terms(body)
        e.tok_full = count_tokens(body)
        e.tok_sig = count_tokens(e.sig)
    return pf


def entity_source(pf: ParsedFile, e: Entity, own_only: bool = True) -> str:
    """Source text of an entity. For classes, `own_only` returns the header + class-level
    attributes (methods are separate entities)."""
    lines = pf.src.splitlines()
    end = e.end
    if e.kind == "class" and own_only and e.own_end:
        end = max(e.own_end, e.start)
    return "\n".join(lines[e.start - 1:end])


def _cache_path(sha: str) -> Path:
    return PARSE_DIR / f"v{PARSE_VERSION}" / sha[:2] / f"{sha}.pkl"


def load_parsed(sha: str) -> ParsedFile | None:
    p = _cache_path(sha)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


def parse_blob(sha: str, data: bytes) -> ParsedFile:
    pf = load_parsed(sha)
    if pf is not None:
        return pf
    try:
        src = data.decode("utf-8")
    except UnicodeDecodeError:
        src = data.decode("latin-1")
    pf = parse_source(src)
    p = _cache_path(sha)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{id(pf)}")
    with open(tmp, "wb") as f:
        pickle.dump(pf, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)
    return pf
