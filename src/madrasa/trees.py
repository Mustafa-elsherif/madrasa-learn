"""The calibrated tree model as plain JSON, scored without scikit-learn or pickles."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np

from .model import Calibrated

FORMAT = "madrasa-trees-1"


def _bits(bitset: np.ndarray) -> list[int]:
    return [c for c in range(32 * len(bitset)) if (int(bitset[c // 32]) >> (c % 32)) & 1]


def columns(hgb) -> tuple[list[int], dict[int, list]]:
    """scikit-learn moves categorical columns first and recodes their values. Return, for
    each column the trees use, the original column, and each categorical column's values."""
    pre = getattr(hgb, "_preprocessor", None)
    if pre is None:
        return list(range(hgb.n_features_in_)), {}
    order, values = [], {}
    for name, encoder, mask in pre.transformers_:
        picked = list(np.flatnonzero(mask))
        if name == "encoder":
            for j in range(len(picked)):
                values[len(order) + j] = [float(v) for v in encoder.categories_[j]]
        order += picked
    return order, values


def export(calibrated: Calibrated, names: tuple[str, ...]) -> dict:
    hgb = calibrated.model
    order, values = columns(hgb)
    trees = []
    for (predictor,) in hgb._predictors:
        n = predictor.nodes
        leaf = n["is_leaf"].astype(bool)
        cats = [
            (
                [
                    values[int(n["feature_idx"][i])][c]
                    for c in _bits(predictor.raw_left_cat_bitsets[n["bitset_idx"][i]])
                ]
                if n["is_categorical"][i] and not leaf[i]
                else None
            )
            for i in range(len(n))
        ]
        trees.append(
            {
                "feature": [
                    -1 if z else int(order[k]) for k, z in zip(n["feature_idx"], leaf, strict=True)
                ],
                "threshold": [
                    0 if z else float(np.clip(t, -1e300, 1e300))
                    for t, z in zip(n["num_threshold"], leaf, strict=True)
                ],
                "left_categories": cats,
                "left": np.where(leaf, -1, n["left"].astype(int)).tolist(),
                "right": np.where(leaf, -1, n["right"].astype(int)).tolist(),
                "value": [
                    round(float(v), 6) if z else 0 for v, z in zip(n["value"], leaf, strict=True)
                ],
                "missing_left": n["missing_go_to_left"].astype(int).tolist(),
            }
        )
    iso = calibrated.map
    return {
        "format": FORMAT,
        "features": list(names),
        "baseline": float(np.ravel(hgb._baseline_prediction)[0]),
        "trees": trees,
        "calibration": {
            "x": [float(v) for v in iso.X_thresholds_],
            "y": [float(v) for v in iso.y_thresholds_],
        },
    }


def check(payload: dict) -> dict:
    if payload.get("format") != FORMAT or not isinstance(payload.get("trees"), list):
        raise ValueError("not a tree file")
    width = len(payload["features"])
    for tree in payload["trees"]:
        size = len(tree["value"])
        keys = ("feature", "threshold", "left", "right", "missing_left", "left_categories")
        if size == 0 or any(len(tree[k]) != size for k in keys):
            raise ValueError("a tree's lists differ in length")
        for i in range(size):
            if tree["left"][i] != -1 and not (
                0 <= tree["feature"][i] < width
                and i < tree["left"][i] < size
                and i < tree["right"][i] < size
            ):
                raise ValueError("a tree points outside itself")
    cal = payload["calibration"]
    if len(cal["x"]) != len(cal["y"]) or np.any(np.diff(cal["x"]) < 0):
        raise ValueError("the calibration map is not increasing")
    return payload


def raw(payload: dict, x: np.ndarray) -> np.ndarray:
    """Probabilities before calibration."""
    out = np.full(len(x), payload["baseline"])
    for tree in payload["trees"]:
        for r in range(len(x)):
            i = 0
            while tree["left"][i] != -1:
                v = x[r, tree["feature"][i]]
                cats = tree["left_categories"][i]
                if np.isnan(v):
                    left = tree["missing_left"][i] == 1
                elif cats is not None:
                    left = v in cats
                else:
                    left = v <= tree["threshold"][i]
                i = tree["left"][i] if left else tree["right"][i]
            out[r] += tree["value"][i]
    return 1 / (1 + np.exp(-out))


def score(payload: dict, x: np.ndarray) -> np.ndarray:
    cal = payload["calibration"]
    return np.interp(raw(payload, x), cal["x"], cal["y"])


def save(payload: dict, path: Path) -> None:
    path.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )


def load(path: Path) -> dict:
    return check(json.loads(path.read_text(encoding="utf-8")))


def shipped() -> dict:
    with resources.as_file(resources.files("madrasa") / "model.json") as path:
        return load(Path(path))
