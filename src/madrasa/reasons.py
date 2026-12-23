"""Why a student is near the top of the list, in words a tutor can act on.

Each feature is set in turn to its median for the student's module on that day; the
features whose typical value would lower the risk most are the reasons. Only features a
tutor can talk about are named, never the module or the day.
"""

from __future__ import annotations

import numpy as np

from .features import NAMES

SPOKEN = (
    "days_since_active",
    "assessments_missed",
    "mean_score",
    "last_score",
    "click_percentile",
    "clicks_last_14",
    "click_trend",
    "active_days",
    "previous_attempts",
    "credits",
    "registered_days_before",
    "mean_days_late",
    "clicks_forumng",
    "clicks_quiz",
    "clicks_oucontent",
)


def words(name: str, value: float, day: float) -> str:
    if name == "days_since_active":
        if value > day:
            return "no activity since the course started"
        return f"no activity for {value:.0f} days"
    if name == "assessments_missed":
        return f"{value:.0f} assessment{'s' if value != 1 else ''} not handed in"
    if name in ("mean_score", "last_score"):
        label = "average score" if name == "mean_score" else "last score"
        return f"{label} {value:.0f}" if not np.isnan(value) else "no marked work yet"
    if name == "click_percentile":
        return f"less active than {100 - 100 * value:.0f}% of the module"
    if name == "clicks_last_14":
        return f"{np.expm1(value):.0f} clicks in the last two weeks"
    if name == "click_trend":
        return "activity falling" if value < 0 else "activity rising"
    if name == "active_days":
        return f"active on {value:.0f} days so far"
    if name == "previous_attempts":
        return f"{value:.0f} earlier attempt{'s' if value != 1 else ''} at this module"
    if name == "credits":
        return f"studying {value:.0f} credits at once"
    if name == "registered_days_before":
        return (
            "registered after the start"
            if value < 0
            else f"registered {value:.0f} days before the start"
        )
    if name == "mean_days_late":
        return f"work handed in {value:.0f} days late on average" if value > 0 else "work on time"
    kind = (
        name.removeprefix("clicks_")
        .replace("forumng", "forum")
        .replace("oucontent", "course pages")
    )
    return f"little use of the {kind}"


def explain(model, x: np.ndarray, typical: np.ndarray, top: int = 2) -> list[list[str]]:
    """For each row, the `top` reasons its risk is high, strongest first."""
    base = model.predict_proba(x)[:, 1]
    effects = np.zeros((len(x), len(SPOKEN)))
    for j, name in enumerate(SPOKEN):
        c = NAMES.index(name)
        moved = x.copy()
        moved[:, c] = typical[:, c]
        effects[:, j] = base - model.predict_proba(moved)[:, 1]
    out = []
    for i in range(len(x)):
        order = [j for j in np.argsort(-effects[i]) if effects[i, j] > 0.01][:top]
        day = x[i, NAMES.index("day")]
        out.append([words(SPOKEN[j], x[i, NAMES.index(SPOKEN[j])], day) for j in order])
    return out
