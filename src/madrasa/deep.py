"""A small recurrent network that reads the course week by week.

It sees the same facts as the tree model, but as a sequence: clicks by kind of material,
active days, work handed in, scores and work still missing, one week at a time. Its
answer after the week that ends on a checkpoint day is its forecast for that day. Torch is
an optional dependency: `pip install ".[deep]"`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .sequences import STATIC, STEPS, WEEKLY, Sequences


class Reader(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.start = nn.Linear(len(STATIC), hidden)
        self.gru = nn.GRU(len(WEEKLY) + len(STATIC), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, weekly: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """Log-odds of failing or withdrawing after every week: (students, weeks)."""
        steps = weekly.shape[1]
        inputs = torch.cat([weekly, static[:, None, :].expand(-1, steps, -1)], dim=2)
        out, _ = self.gru(inputs, torch.tanh(self.start(static))[None])
        return self.head(out).squeeze(-1)


def tensors(s: Sequences, rows: np.ndarray):
    return (
        torch.tensor(s.weekly[rows], dtype=torch.float32),
        torch.tensor(s.static[rows], dtype=torch.float32),
        torch.tensor(s.enrolled[rows], dtype=torch.bool),
        torch.tensor(s.at_risk[rows], dtype=torch.float32),
    )


def loss_of(model: Reader, batch) -> torch.Tensor:
    weekly, static, enrolled, y = batch
    logits = model(weekly, static)[:, list(STEPS)]
    target = y[:, None].expand_as(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * enrolled).sum() / enrolled.sum()


def predict(model: Reader, s: Sequences, rows: np.ndarray) -> np.ndarray:
    """Probabilities at each checkpoint: (len(rows), len(STEPS)); NaN where unenrolled."""
    model.eval()
    weekly, static, enrolled, _ = tensors(s, rows)
    with torch.no_grad():
        p = torch.sigmoid(model(weekly, static)[:, list(STEPS)]).numpy()
    return np.where(enrolled.numpy(), p, np.nan)


def train(
    s: Sequences,
    rows: np.ndarray,
    epochs: int,
    valid: np.ndarray | None = None,
    seed: int = 0,
    batch: int = 256,
):
    """Train for `epochs`; with `valid`, also return the validation loss after each epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reader()
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    data = tensors(s, rows)
    held = tensors(s, valid) if valid is not None else None
    history = []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(rows))
        for start in range(0, len(order), batch):
            pick = torch.tensor(order[start : start + batch])
            optimiser.zero_grad()
            loss = loss_of(model, [t[pick] for t in data])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        if held is not None:
            model.eval()
            with torch.no_grad():
                history.append(float(loss_of(model, held)))
    return model, history
