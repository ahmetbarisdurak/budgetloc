"""Localization metrics. Acc@k follows LocAgent: an instance counts only if *all* gold locations are in the top-k."""
from __future__ import annotations

import numpy as np


def acc_at_k(ranking: list[int], gold: set[int], k: int) -> float:
    return float(gold <= set(ranking[:k]))


def recall_at_k(ranking: list[int], gold: set[int], k: int) -> float:
    return len(gold & set(ranking[:k])) / len(gold)


def mrr(ranking: list[int], gold: set[int]) -> float:
    for i, v in enumerate(ranking, start=1):
        if v in gold:
            return 1.0 / i
    return 0.0


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_p(a, b, n_boot: int = 10000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value for mean(a) != mean(b)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = d.mean()
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(1) - obs
    return float((np.abs(boot) >= abs(obs) - 1e-12).mean())
