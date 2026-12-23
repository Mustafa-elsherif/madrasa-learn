"""The course week by week, for a model that reads it in order.

Week 0 holds everything before the start (day 0 and earlier); week k holds days
7(k-1)+1 to 7k, so week 2 ends on day 14, the first checkpoint. Every value in week k
was known by its last day.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

from .features import ACTIVITY, CHECKPOINTS, EDUCATION, MODULES

WEEKS = max(CHECKPOINTS) // 7 + 1  # weeks 0 to 28
STEPS = tuple(d // 7 for d in CHECKPOINTS)  # the week that ends on each checkpoint
WEEKLY = (
    *(f"clicks_{a}" for a in ACTIVITY),
    "clicks_other",
    "active_days",
    "submitted",
    "mean_score",
    "due",
    "missed_so_far",
)
STATIC = (
    *(f"module_{m}" for m in MODULES),
    "october_start",
    "previous_attempts",
    "credits",
    "education",
    "registered_days_before",
)

QUERY = """
WITH enrol AS (
    SELECT row_number() OVER (ORDER BY i.code_presentation, i.code_module, i.id_student) - 1 AS k,
           i.code_module, i.code_presentation, i.id_student, i.final_result,
           i.num_of_prev_attempts, i.studied_credits, i.highest_education,
           r.date_registration, r.date_unregistration
    FROM studentInfo i
    JOIN studentRegistration r USING (code_module, code_presentation, id_student)
),
weekly AS (
    SELECT e.k, greatest(0, ceil(v.date / 7))::INTEGER AS week, s.activity_type AS kind,
           sum(v.sum_click) AS clicks, count(DISTINCT v.date) AS days
    FROM enrol e
    JOIN studentVle v ON v.code_module = e.code_module
         AND v.code_presentation = e.code_presentation AND v.id_student = e.id_student
    JOIN vle s ON s.id_site = v.id_site
    WHERE v.date <= ?
    GROUP BY ALL
),
work AS (
    SELECT e.k, greatest(0, ceil(sa.date_submitted / 7))::INTEGER AS week,
           count(*) AS submitted, avg(sa.score) AS score
    FROM enrol e
    JOIN studentAssessment sa ON sa.id_student = e.id_student
    JOIN assessments a ON a.id_assessment = sa.id_assessment
         AND a.code_module = e.code_module AND a.code_presentation = e.code_presentation
    WHERE a.assessment_type <> 'Exam' AND sa.date_submitted <= ?
    GROUP BY ALL
),
due AS (
    SELECT e.k, greatest(0, ceil(a.date / 7))::INTEGER AS week, a.date,
           sa.date_submitted
    FROM enrol e
    JOIN assessments a ON a.code_module = e.code_module
         AND a.code_presentation = e.code_presentation AND a.assessment_type <> 'Exam'
    LEFT JOIN studentAssessment sa ON sa.id_assessment = a.id_assessment
         AND sa.id_student = e.id_student
    WHERE a.date <= ?
)
SELECT 'enrol', k, code_module, code_presentation, id_student, final_result,
       num_of_prev_attempts, studied_credits, highest_education, date_registration,
       date_unregistration, NULL FROM enrol
UNION ALL SELECT 'click', k, kind, NULL, week, NULL, clicks, days, NULL, NULL, NULL, NULL
FROM weekly
UNION ALL SELECT 'work', k, NULL, NULL, week, NULL, submitted, score, NULL, NULL, NULL, NULL
FROM work
UNION ALL SELECT 'due', k, NULL, NULL, week, NULL, date, date_submitted, NULL, NULL, NULL, NULL
FROM due
"""


@dataclass
class Sequences:
    weekly: np.ndarray  # (students, weeks, len(WEEKLY))
    static: np.ndarray  # (students, len(STATIC))
    enrolled: np.ndarray  # (students, len(STEPS)): still registered on each checkpoint day
    at_risk: np.ndarray
    module: np.ndarray
    presentation: np.ndarray
    student: np.ndarray


def build(db: duckdb.DuckDBPyConnection) -> Sequences:
    last = 7 * (WEEKS - 1)
    rows = db.execute(QUERY, [last, last, last]).fetchall()
    enrol = [r for r in rows if r[0] == "enrol"]
    n = len(enrol)
    weekly = np.zeros((n, WEEKS, len(WEEKLY)))
    static = np.zeros((n, len(STATIC)))
    enrolled = np.zeros((n, len(STEPS)), dtype=bool)
    at_risk = np.zeros(n, dtype=int)
    module, presentation, student = (np.empty(n, dtype=object) for _ in range(3))
    for _, k, mod, pres, sid, result, attempts, credits, edu, reg, unreg, _ in enrol:
        module[k], presentation[k], student[k] = mod, pres, int(sid)
        at_risk[k] = result in ("Fail", "Withdrawn")
        static[k, MODULES.index(mod)] = 1
        static[k, 7:] = [
            pres.endswith("J"),
            attempts,
            credits / 60,
            EDUCATION.index(edu) / 4 if edu in EDUCATION else 0.5,
            0.0 if reg is None else -reg / 100,
        ]
        enrolled[k] = [(unreg is None or unreg > d) for d in CHECKPOINTS]
    kinds = {a: i for i, a in enumerate(ACTIVITY)}
    days = np.zeros((n, WEEKS))
    scores = np.zeros((n, WEEKS))
    for kind, k, a, _, week, _, v1, v2, *_ in rows:
        if kind == "enrol":
            continue
        week = int(week)
        v1 = None if v1 is None else float(v1)
        v2 = None if v2 is None else float(v2)
        if kind == "click":
            weekly[k, week, kinds.get(a, len(ACTIVITY))] += v1
            days[k, week] += v2
        elif kind == "work":
            weekly[k, week, WEEKLY.index("submitted")] = v1
            scores[k, week] = (v2 or 0) / 100
        elif kind == "due":
            weekly[k, week, WEEKLY.index("due")] += 1
            # Counted as missed from the week it was due until it is handed in.
            late_week = WEEKS if v2 is None else max(0, int(np.ceil(v2 / 7)))
            weekly[k, week:late_week, WEEKLY.index("missed_so_far")] += 1
    weekly[:, :, : len(ACTIVITY) + 1] = np.log1p(weekly[:, :, : len(ACTIVITY) + 1])
    weekly[:, :, WEEKLY.index("active_days")] = np.minimum(days, 7) / 7
    weekly[:, :, WEEKLY.index("mean_score")] = scores
    return Sequences(weekly, static, enrolled, at_risk, module, presentation, student)
