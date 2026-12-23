import numpy as np
import pytest

torch = pytest.importorskip("torch")

from madrasa import deep  # noqa: E402
from madrasa.sequences import STATIC, STEPS, WEEKLY, WEEKS, Sequences  # noqa: E402


def fake(n=400, seed=0):
    rng = np.random.default_rng(seed)
    weekly = rng.random((n, WEEKS, len(WEEKLY)))
    y = rng.integers(0, 2, n)
    weekly[y == 1, 3:, 0] = 0  # students who will fail stop clicking after week 2
    return Sequences(
        weekly,
        rng.random((n, len(STATIC))),
        np.ones((n, len(STEPS)), bool),
        y,
        np.array(["AAA"] * n),
        np.array(["2013J"] * n),
        np.arange(n),
    )


def test_it_learns_a_simple_signal():
    s = fake()
    rows = np.arange(len(s.at_risk))
    model, history = deep.train(s, rows[:300], 8, valid=rows[300:], batch=32)
    assert len(history) == 8 and history[-1] < history[0]
    p = deep.predict(model, s, rows[300:])
    late = p[:, -1]
    assert late[s.at_risk[300:] == 1].mean() > late[s.at_risk[300:] == 0].mean() + 0.2


def test_unenrolled_checkpoints_are_blank():
    s = fake(40)
    s.enrolled[:, 3:] = False
    model, _ = deep.train(s, np.arange(40), 1)
    p = deep.predict(model, s, np.arange(40))
    assert np.isnan(p[:, 3:]).all() and not np.isnan(p[:, :3]).any()


def test_the_past_does_not_depend_on_the_future():
    s = fake(20)
    model = deep.Reader()
    w, st = torch.tensor(s.weekly, dtype=torch.float32), torch.tensor(s.static, dtype=torch.float32)
    before = model(w, st)[:, :5]
    w[:, 5:] = 100.0
    assert torch.allclose(before, model(w, st)[:, :5])
