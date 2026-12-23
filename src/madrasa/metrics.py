"""How good a ranking of students is, for a tutor who can only call some of them."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")


def bootstrap_auc(y: np.ndarray, p: np.ndarray, rounds: int = 300, seed: int = 5):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        draws.append(auc(y[i], p[i]))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return round(float(low), 3), round(float(high), 3)


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    parts = np.array_split(order, bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in parts) / len(y))


def flag(p: np.ndarray, groups: np.ndarray, share: float) -> np.ndarray:
    """The top `share` of students by risk within each group (a module on a day): the
    students a tutor team with that capacity would contact."""
    out = np.zeros(len(p), dtype=bool)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        k = int(round(share * len(idx)))
        if k:
            out[idx[np.argsort(-p[idx], kind="stable")[:k]]] = True
    return out


def at_capacity(y: np.ndarray, flagged: np.ndarray) -> dict:
    return {
        "contacted": int(flagged.sum()),
        "precision": round(float(y[flagged].mean()), 4) if flagged.any() else None,
        "reached": round(float(flagged[y == 1].mean()), 4) if (y == 1).any() else None,
    }


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": round(auc(y, p), 4),
        "average_precision": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "calibration_error": round(calibration_error(y, p), 4),
        "students": int(len(y)),
        "at_risk_share": round(float(y.mean()), 4),
    }
