"""Train on 2013B, 2013J and 2014B; test on 2014J, which no choice was made on.

Writes docs/results.json and the test-term predictions used by the page.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from madrasa import data, metrics, model
from madrasa import features as f
from madrasa import sequences as sq
from madrasa import trees as tree_file

ROOT = Path(__file__).resolve().parent.parent
RANKINGS = ("Days since last active",)
SHARE = 0.10  # tutors can contact one student in ten in each module on each checkpoint day
IMD = {
    "0-10%": "most deprived 30%",
    "10-20": "most deprived 30%",
    "20-30%": "most deprived 30%",
    "30-40%": "middle 40%",
    "40-50%": "middle 40%",
    "50-60%": "middle 40%",
    "60-70%": "middle 40%",
    "70-80%": "least deprived 30%",
    "80-90%": "least deprived 30%",
    "90-100%": "least deprived 30%",
    "unknown": "not recorded",
}


def deep_predictions(s: sq.Sequences, table: f.Table, seeds=(0, 1, 2)):
    """Choose the number of epochs on 2014B, then train on all three presentations."""
    import torch

    from madrasa import deep

    torch.set_num_threads(2)
    early = np.flatnonzero(np.isin(s.presentation, ["2013B", "2013J"]))
    held = np.flatnonzero(s.presentation == "2014B")
    _, history = deep.train(s, early, 20, held)
    epochs = int(np.argmin(history)) + 1
    dev = np.flatnonzero(np.isin(s.presentation, model.DEVELOPMENT))
    rows = np.arange(len(s.at_risk))
    probs = np.mean(
        [deep.predict(deep.train(s, dev, epochs, seed=k)[0], s, rows) for k in seeds], axis=0
    )
    early_model = deep.train(s, early, epochs)[0]
    early_probs = deep.predict(early_model, s, rows)
    index = {
        (p, m, st): i
        for i, (p, m, st) in enumerate(zip(s.presentation, s.module, s.student, strict=True))
    }
    step = {d: j for j, d in enumerate(f.CHECKPOINTS)}
    where = [
        (index[(p, m, st)], step[d])
        for p, m, st, d in zip(
            table.presentation, table.module, table.student, table.day, strict=True
        )
    ]
    i, j = np.array(where).T
    return probs[i, j], early_probs[i, j], epochs, [round(h, 4) for h in history]


def encoded_audit(table: f.Table) -> np.ndarray:
    a = table.audit
    ages = {"0-35": 0, "35-55": 1, "55<=": 2}
    imd = [np.nan if v == "unknown" else float(v.split("-")[0].rstrip("%")) for v in a["imd_band"]]
    regions = sorted(set(a["region"]))
    return np.column_stack(
        [
            a["gender"] == "F",
            a["disability"] == "Y",
            [ages[v] for v in a["age_band"]],
            imd,
            [regions.index(v) for v in a["region"]],
        ]
    ).astype(float)


def by_day(table, y, scores: dict[str, np.ndarray]) -> dict:
    out = {}
    for d in f.CHECKPOINTS:
        m = table.day == d
        out[str(d)] = {}
        for name, p in scores.items():
            row = {**metrics.summary(y[m], p[m]), "auc_ci95": metrics.bootstrap_auc(y[m], p[m])}
            if name in RANKINGS:  # a ranking, not a probability: no Brier or calibration
                keep = ("auc", "auc_ci95", "average_precision", "students", "at_risk_share")
                row = {k: row[k] for k in keep}
            out[str(d)][name] = row
    return out


def fairness(table, y, p) -> dict:
    groups = table.presentation + table.module + table.day.astype(str)
    flagged = metrics.flag(p, groups, SHARE)
    views = {
        "gender": table.audit["gender"],
        "disability": table.audit["disability"],
        "age_band": table.audit["age_band"],
        "deprivation": np.array([IMD[v] for v in table.audit["imd_band"]]),
    }
    out = {}
    for name, values in views.items():
        out[name] = {}
        for g in sorted(set(values)):
            m = values == g
            out[name][g] = {
                "rows": int(m.sum()),
                "at_risk_share": round(float(y[m].mean()), 4),
                "mean_predicted": round(float(p[m].mean()), 4),
                "auc": round(metrics.auc(y[m], p[m]), 4),
                "flagged_share": round(float(flagged[m].mean()), 4),
                **metrics.at_capacity(y[m], flagged[m]),
            }
    return out


def lead_time(table, p) -> dict:
    """For students who withdrew after the first checkpoint: were they among those flagged
    before they left, and how long before?"""
    groups = table.presentation + table.module + table.day.astype(str)
    flagged = metrics.flag(p, groups, SHARE)
    first = {}
    for k in np.flatnonzero(flagged):
        key = (table.module[k], table.student[k])
        first[key] = min(first.get(key, 10**6), table.day[k])
    ahead = []
    left = (table.result == "Withdrawn") & (table.unregistered > f.CHECKPOINTS[0])
    seen = set()
    for k in np.flatnonzero(left):
        key = (table.module[k], table.student[k])
        if key in seen:
            continue
        seen.add(key)
        d = first.get(key)
        ahead.append(
            table.unregistered[k] - d if d is not None and d < table.unregistered[k] else np.nan
        )
    ahead = np.array(ahead)
    warned = ~np.isnan(ahead)
    return {
        "students": int(len(ahead)),
        "warned_before_leaving": round(float(warned.mean()), 4),
        "median_days_of_warning": float(np.median(ahead[warned])),
        "warned_two_weeks_or_more": round(float((ahead >= 14).mean()), 4),
    }


def main() -> dict:
    db = data.connect(data.fetch(ROOT / "data"))
    table = f.build(db)
    seqs = sq.build(db)
    dev = np.isin(table.presentation, model.DEVELOPMENT)
    test = table.presentation == model.TEST
    x, y, folds = table.x, table.at_risk, table.presentation

    # Choice of model, on 2014B only, from models trained on 2013.
    early = np.isin(table.presentation, ["2013B", "2013J"])
    valid = table.presentation == "2014B"
    early_trees = model.trees().fit(x[early], y[early]).predict_proba(x[valid])[:, 1]
    deep_all, deep_early, epochs, history = deep_predictions(seqs, table)
    candidates = {
        "trees": early_trees,
        "recurrent": deep_early[valid],
        "average": (early_trees + deep_early[valid]) / 2,
    }
    choice = {
        k: round(
            float(
                np.mean(
                    [
                        metrics.auc(y[valid][table.day[valid] == d], v[table.day[valid] == d])
                        for d in f.CHECKPOINTS
                    ]
                )
            ),
            4,
        )
        for k, v in candidates.items()
    }
    chosen = max(choice, key=choice.get)

    trees = model.Calibrated(model.trees, x[dev], y[dev], folds[dev])
    linear = model.Calibrated(model.linear, x[dev], y[dev], folds[dev])
    a = encoded_audit(table)
    xa = np.column_stack([x, a])
    region = xa.shape[1] - 1
    with_demographics = model.trees(categorical=(model.MODULE, region)).fit(xa[dev], y[dev])

    shipped_trees = tree_file.export(trees, f.NAMES)
    tree_file.save(shipped_trees, ROOT / "src" / "madrasa" / "model.json")
    t = table.where(test)
    p_trees = trees.predict(x[test])
    scores = {
        "Trees": p_trees,
        "Recurrent network": deep_all[test],
        "Average of the two": (p_trees + deep_all[test]) / 2,
        "Linear": linear.predict(x[test]),
        "Trees with demographics": with_demographics.predict_proba(xa[test])[:, 1],
        "Days since last active": t.x[:, f.NAMES.index("days_since_active")]
        + 1e-3 * (1 - t.x[:, f.NAMES.index("click_percentile")]),
    }
    shipped = {"trees": "Trees", "recurrent": "Recurrent network", "average": "Average of the two"}[
        chosen
    ]
    p = scores[shipped]
    groups = t.presentation + t.module + t.day.astype(str)
    capacity = {}
    for name, v in scores.items():
        capacity[name] = {
            str(d): metrics.at_capacity(
                t.at_risk[t.day == d], metrics.flag(v, groups, SHARE)[t.day == d]
            )
            for d in f.CHECKPOINTS
        }
    report = {
        "split": {
            "development": list(model.DEVELOPMENT),
            "test": model.TEST,
            "rows": {"development": int(dev.sum()), "test": int(test.sum())},
            "students_in_test": int(len(set(zip(t.module, t.student, strict=True)))),
        },
        "choice_on_2014B": {
            "mean_auc": choice,
            "chosen": shipped,
            "recurrent_epochs": epochs,
            "recurrent_valid_loss": history,
        },
        "capacity_share": SHARE,
        "by_day": by_day(t, t.at_risk, scores),
        "capacity": capacity,
        "fairness": fairness(t, t.at_risk, p),
        "lead_time": lead_time(t, p),
    }
    (ROOT / "docs" / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        ROOT / "data" / "test_predictions.npz", p=p, trees=p_trees, deep=deep_all[test]
    )
    return report


if __name__ == "__main__":
    started = time.time()
    r = main()
    print(json.dumps({"choice": r["choice_on_2014B"], "lead": r["lead_time"]}, indent=1))
    for d, row in r["by_day"].items():
        print(d, {k: v["auc"] for k, v in row.items()})
    print(f"{time.time() - started:.0f} s", file=sys.stderr)
