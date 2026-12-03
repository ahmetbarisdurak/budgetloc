"""Lexical utilities: code-aware BM25 tokenisation and LLM token counting."""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOP = frozenset("""
a an the of to in is it and or for on as at be by if not no this that with from are was were has have had
def class return self cls import none true false pass else elif try except finally raise while lambda yield
i we you they he she but so do does did can could would should will may might there here which what when
""".split())


@lru_cache(maxsize=500_000)
def split_identifier(tok: str) -> tuple[str, ...]:
    """`getQuerySet_fast` -> (getquerysetfast-ish whole token, get, query, set, fast)."""
    low = tok.lower().strip("_")
    if not low:
        return ()
    parts = []
    for chunk in tok.split("_"):
        parts.extend(m.group(0).lower() for m in _CAMEL.finditer(chunk))
    parts = [p for p in parts if len(p) > 1 or p.isdigit()]
    if len(parts) > 1:
        return (low, *parts)
    return (low,)


def bm25_terms(text: str) -> dict[str, int]:
    c: Counter = Counter()
    for m in _IDENT.finditer(text):
        for t in split_identifier(m.group(0)):
            if t not in STOP and len(t) < 40:
                c[t] += 1
    return dict(c)


_enc = None


def count_tokens(text: str) -> int:
    """Token count with the cl100k_base BPE (a model-agnostic proxy for LLM prompt cost)."""
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    return len(_enc.encode(text, disallowed_special=()))


def truncate_tokens(text: str, max_tokens: int) -> str:
    global _enc
    if _enc is None:
        count_tokens("")
    ids = _enc.encode(text, disallowed_special=())
    if len(ids) <= max_tokens:
        return text
    return _enc.decode(ids[:max_tokens]) + "\n[... truncated ...]"
