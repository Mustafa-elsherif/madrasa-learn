"""Trees and a linear baseline, trained on three presentations and checked on the fourth."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import NAMES

DEVELOPMENT = ("2013B", "2013J", "2014B")
TEST = "2014J"


MODULE = NAMES.index("module")


def trees(
    seed: int = 0, categorical: tuple[int, ...] = (MODULE,)
) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        categorical_features=[NAMES.index("module")],
        early_stopping=False,
        random_state=seed,
    )


def linear():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000)
    )


def out_of_fold(make, x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Predictions for each presentation from a model trained on the others."""
    out = np.zeros(len(y))
    for f in np.unique(folds):
        held = folds == f
        out[held] = make().fit(x[~held], y[~held]).predict_proba(x[held])[:, 1]
    return out


class Calibrated:
    """A model whose probabilities are mapped by isotonic regression fitted out of fold."""

    def __init__(self, make, x, y, folds):
        self.model = make().fit(x, y)
        self.map = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        self.map.fit(out_of_fold(make, x, y, folds), y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.map.predict(self.model.predict_proba(x)[:, 1])
