import numpy as np

from madrasa import metrics


def test_flag_takes_the_top_share_of_each_group():
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    groups = np.array(["a"] * 4 + ["b"] * 4)
    flagged = metrics.flag(p, groups, 0.5)
    assert list(flagged) == [True, False, True, False, True, False, True, False]


def test_capacity_counts():
    y = np.array([1, 1, 0, 0])
    out = metrics.at_capacity(y, np.array([True, False, True, False]))
    assert out == {"contacted": 2, "precision": 0.5, "reached": 0.5}


def test_calibration_error_is_zero_for_perfect_probabilities():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert metrics.calibration_error(y, p) < 0.02
    assert metrics.calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.2


def test_summary_and_bootstrap():
    y = np.array([0, 0, 1, 1] * 50)
    p = np.array([0.1, 0.4, 0.35, 0.8] * 50)
    s = metrics.summary(y, p)
    assert s["auc"] == 0.75 and s["students"] == 200
    low, high = metrics.bootstrap_auc(y, p, rounds=50)
    assert low <= 0.75 <= high
