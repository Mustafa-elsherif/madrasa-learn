import numpy as np

from madrasa import model
from madrasa.features import NAMES


def fake(n=900, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(NAMES)))
    x[:, NAMES.index("module")] = rng.integers(0, 7, n)
    y = (x[:, 8] + rng.normal(0, 1, n) > 0).astype(int)
    folds = np.repeat(["2013B", "2013J", "2014B"], n // 3)
    return x, y, folds


def test_out_of_fold_never_sees_its_own_presentation():
    x, y, folds = fake()
    seen = []

    class Spy:
        def fit(self, a, b):
            seen.append(len(a))
            return self

        def predict_proba(self, a):
            return np.column_stack([np.zeros(len(a)), np.ones(len(a))])

    model.out_of_fold(Spy, x, y, folds)
    assert seen == [600, 600, 600]


def test_calibrated_probabilities_are_sensible():
    x, y, folds = fake()
    m = model.Calibrated(model.linear, x, y, folds)
    p = m.predict(x)
    assert ((p > 0) & (p < 1)).all()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3
