import json

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from madrasa import trees
from madrasa.model import Calibrated


def make():
    # The categorical column is not first, so scikit-learn reorders the columns inside.
    return HistGradientBoostingClassifier(
        max_iter=40, categorical_features=[1], early_stopping=False, random_state=0
    )


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(2)
    n = 3000
    x = np.column_stack([rng.normal(size=n), rng.integers(0, 7, n), rng.normal(size=n)])
    x[rng.random(n) < 0.05, 2] = np.nan
    y = ((np.isin(x[:, 1], [1, 4, 5])) ^ (x[:, 0] > 0.3)).astype(int)
    folds = np.repeat(["a", "b", "c"], n // 3)
    return Calibrated(make, x, y, folds), x


def test_export_matches_scikit_learn_exactly(fitted):
    model, x = fitted
    payload = trees.check(trees.export(model, ("a", "kind", "b")))
    assert np.allclose(trees.raw(payload, x), model.model.predict_proba(x)[:, 1], atol=1e-5)
    assert np.allclose(trees.score(payload, x), model.predict(x), atol=1e-5)
    assert any(c is not None for t in payload["trees"] for c in t["left_categories"])


def test_round_trip_and_refusals(fitted, tmp_path):
    model, _ = fitted
    good = trees.export(model, ("a", "kind", "b"))
    trees.save(good, tmp_path / "m.json")
    assert trees.load(tmp_path / "m.json")["format"] == trees.FORMAT
    for change in ("loop", "format", "calibration"):
        bad = json.loads(json.dumps(good))
        if change == "loop":
            first = bad["trees"][0]
            first["left"][0] = 0
        elif change == "format":
            bad["format"] = "x"
        else:
            bad["calibration"]["x"] = bad["calibration"]["x"][::-1]
        with pytest.raises(ValueError):
            trees.check(bad)
