"""The page's data: for each module of the 2014J test term and each checkpoint day, the
students a tutor team would contact first, why, and what happened to them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from madrasa import data, model, reasons
from madrasa import features as f

ROOT = Path(__file__).resolve().parent.parent
LIST = 12
HIST = np.linspace(0, 1, 11)


def main() -> dict:
    db = data.connect(data.fetch(ROOT / "data"))
    table = f.build(db)
    dev = np.isin(table.presentation, model.DEVELOPMENT)
    trees = model.trees().fit(table.x[dev], table.at_risk[dev])
    t = table.where(table.presentation == model.TEST)
    p = np.load(ROOT / "data" / "test_predictions.npz")["p"]
    results = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
    modules = {}
    for m in f.MODULES:
        days = {}
        for d in f.CHECKPOINTS:
            idx = np.flatnonzero((t.module == m) & (t.day == d))
            if not len(idx):
                continue
            order = idx[np.argsort(-p[idx], kind="stable")]
            contact = max(1, round(0.1 * len(idx)))
            typical = np.tile(np.nanmedian(t.x[idx], axis=0), (LIST, 1))
            top = order[:LIST]
            why = reasons.explain(trees, t.x[top], typical[: len(top)])
            flagged = order[:contact]
            days[str(d)] = {
                "enrolled": int(len(idx)),
                "contact": contact,
                "at_risk_share": round(float(t.at_risk[idx].mean()), 3),
                "mean_risk": round(float(p[idx].mean()), 3),
                "caught": int(t.at_risk[flagged].sum()),
                "histogram": np.histogram(p[idx], HIST)[0].tolist(),
                "silent_two_weeks": int((t.x[idx, f.NAMES.index("days_since_active")] >= 14).sum()),
                "list": [
                    {
                        "risk": round(float(p[k]), 3),
                        "result": str(t.result[k]),
                        "why": w,
                        "left_on": None if np.isnan(t.unregistered[k]) else int(t.unregistered[k]),
                    }
                    for k, w in zip(top, why, strict=True)
                ],
            }
        modules[m] = days
    keep = ("Trees", "Recurrent network", "Average of the two", "Linear", "Days since last active")
    page = {
        "term": model.TEST,
        "checkpoints": list(f.CHECKPOINTS),
        "modules": modules,
        "auc": {
            name: [results["by_day"][str(d)][name]["auc"] for d in f.CHECKPOINTS] for name in keep
        },
        "capacity": {
            name: [results["capacity"][name][str(d)]["reached"] for d in f.CHECKPOINTS]
            for name in keep
        },
        "fairness": results["fairness"],
        "lead_time": results["lead_time"],
        "chosen": results["choice_on_2014B"]["chosen"],
        "students_in_test": results["split"]["students_in_test"],
    }
    (ROOT / "docs" / "data.json").write_text(
        json.dumps(page, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return page


if __name__ == "__main__":
    page = main()
    first = page["modules"]["BBB"]["56"]["list"][:3]
    print(json.dumps(first, indent=1))
