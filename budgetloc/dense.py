"""Dense retrieval: content-addressed embedding store (a code entity is embedded once, no matter in
how many commits it appears) and the query/document encoder."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .config import CACHE, EMBED_MAX_TOKENS, EMBED_MODEL

EMB_DIR = CACHE / "emb"
MAX_CHARS = 6000   # > 512 tokens for virtually all code; bounds tokenisation time
_model = None


def text_key(text: str) -> bytes:
    return hashlib.blake2b(text[:MAX_CHARS].encode("utf-8", "replace"), digest_size=16).digest()


def get_model():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        _model = SentenceTransformer(EMBED_MODEL, device=dev)
        _model.max_seq_length = EMBED_MAX_TOKENS
        if dev != "cpu":
            _model.half()
    return _model


def encode(texts: list[str], batch_size: int = 32, max_tokens: int = EMBED_MAX_TOKENS) -> np.ndarray:
    m = get_model()
    m.max_seq_length = max_tokens
    v = m.encode([t[:MAX_CHARS * max(1, max_tokens // EMBED_MAX_TOKENS)] for t in texts],
                 batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return v.astype(np.float16)


class EmbStore:
    """Append-only shards of (key, vector) for one namespace (a repository)."""

    def __init__(self, namespace: str):
        self.dir = EMB_DIR / namespace.replace("/", "__")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index: dict[bytes, tuple[int, int]] = {}
        self.shards: list[np.ndarray] = []
        for p in sorted(self.dir.glob("shard_*.npz")):
            z = np.load(p)
            si = len(self.shards)
            self.shards.append(z["vecs"])
            for ri, k in enumerate(z["keys"]):
                self.index[k.tobytes()] = (si, ri)

    def __contains__(self, key: bytes) -> bool:
        return key in self.index

    def get(self, keys: list[bytes]) -> np.ndarray:
        out = np.zeros((len(keys), self.shards[0].shape[1] if self.shards else 768), dtype=np.float32)
        for i, k in enumerate(keys):
            loc = self.index.get(k)
            if loc is not None:
                out[i] = self.shards[loc[0]][loc[1]]
        return out

    def add(self, keys: list[bytes], vecs: np.ndarray):
        si = len(self.shards)
        np.savez(self.dir / f"shard_{si:05d}.npz",
                 keys=np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), 16), vecs=vecs)
        self.shards.append(vecs)
        for ri, k in enumerate(keys):
            self.index[k] = (si, ri)

    def ensure(self, texts: list[str], batch_size: int = 32, chunk: int = 4096, log=None) -> int:
        """Embed every text whose key is missing. Returns the number of newly embedded texts."""
        todo: dict[bytes, str] = {}
        for t in texts:
            k = text_key(t)
            if k not in self.index and k not in todo:
                todo[k] = t
        items = sorted(todo.items(), key=lambda kv: len(kv[1]))   # length-bucketed batches
        for i in range(0, len(items), chunk):
            part = items[i:i + chunk]
            self.add([k for k, _ in part], encode([t for _, t in part], batch_size=batch_size))
            if log:
                log(i + len(part), len(items))
        return len(items)
