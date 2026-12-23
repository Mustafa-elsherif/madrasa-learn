"""What a tutor's system knows about each student on a given day of the course.

Only clicks on or before the day and assessments submitted on or before it are used. A
student who has already unregistered is not in the table: their withdrawal is known.
Gender, disability, age, region and the deprivation band of the student's area are left
out of the model and kept only to audit it for fairness.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

CHECKPOINTS = (14, 28, 56, 84, 112, 140, 168, 196)
MODULES = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
ACTIVITY = ("resource", "subpage", "oucontent", "url", "forumng", "quiz", "homepage")
EDUCATION = (
    "No Formal quals",
    "Lower Than A Level",
    "A Level or Equivalent",
    "HE Qualification",
    "Post Graduate Qualification",
)
NAMES = (
    "day",
    "module",
    "october_start",
    "course_days",
    "registered_days_before",
    "previous_attempts",
    "credits",
    "education",
    "clicks",
    "clicks_last_7",
    "clicks_last_14",
    "active_days",
    "days_since_active",
    "clicks_before_start",
    "click_trend",
    "click_percentile",
    *(f"clicks_{a}" for a in ACTIVITY),
    "clicks_other",
    "assessments_due",
    "assessments_submitted",
    "assessments_missed",
    "mean_score",
    "last_score",
    "mean_days_late",
)
AUDIT = ("gender", "disability", "age_band", "imd_band", "region")

QUERY = """
WITH days AS (SELECT unnest(?::INTEGER[]) AS day),
enrolled AS (
    SELECT i.code_module, i.code_presentation, i.id_student, d.day, i.final_result,
           i.num_of_prev_attempts, i.studied_credits, i.highest_education,
           i.gender, i.disability, i.age_band, i.imd_band, i.region,
           r.date_registration, r.date_unregistration, c.module_presentation_length AS days
    FROM studentInfo i
    JOIN studentRegistration r USING (code_module, code_presentation, id_student)
    JOIN courses c USING (code_module, code_presentation)
    CROSS JOIN days d
    WHERE (r.date_unregistration IS NULL OR r.date_unregistration > d.day)
      AND d.day < c.module_presentation_length
      AND (?::VARCHAR IS NULL OR i.code_module = ?::VARCHAR)
      AND (?::VARCHAR IS NULL OR i.code_presentation = ?::VARCHAR)
),
clicks AS (
    SELECT e.code_module, e.code_presentation, e.id_student, e.day,
           sum(v.sum_click) AS clicks,
           sum(v.sum_click) FILTER (WHERE v.date > e.day - 7) AS last_7,
           sum(v.sum_click) FILTER (WHERE v.date > e.day - 14) AS last_14,
           sum(v.sum_click) FILTER (WHERE v.date > e.day - 28 AND v.date <= e.day - 14) AS prior_14,
           count(DISTINCT v.date) AS active_days,
           max(v.date) AS last_active,
           sum(v.sum_click) FILTER (WHERE v.date < 0) AS before_start,
           {by_activity}
    FROM enrolled e
    JOIN studentVle v ON v.code_module = e.code_module
         AND v.code_presentation = e.code_presentation
         AND v.id_student = e.id_student AND v.date <= e.day
    JOIN vle s ON s.id_site = v.id_site
    GROUP BY ALL
),
due AS (
    SELECT e.code_module, e.code_presentation, e.id_student, e.day,
           count(*) FILTER (WHERE a.date <= e.day) AS due,
           count(sa.id_assessment) FILTER (WHERE sa.date_submitted <= e.day) AS submitted,
           count(*) FILTER (WHERE a.date <= e.day AND (sa.id_assessment IS NULL
                                                       OR sa.date_submitted > e.day)) AS missed,
           avg(sa.score) FILTER (WHERE sa.date_submitted <= e.day) AS mean_score,
           arg_max(sa.score, sa.date_submitted)
               FILTER (WHERE sa.date_submitted <= e.day) AS last_score,
           avg(sa.date_submitted - a.date) FILTER (WHERE sa.date_submitted <= e.day) AS late
    FROM enrolled e
    JOIN assessments a ON a.code_module = e.code_module
         AND a.code_presentation = e.code_presentation AND a.assessment_type <> 'Exam'
    LEFT JOIN studentAssessment sa ON sa.id_assessment = a.id_assessment
         AND sa.id_student = e.id_student
    GROUP BY ALL
)
SELECT e.code_module, e.code_presentation, e.id_student, e.day, e.final_result,
       e.date_unregistration, e.num_of_prev_attempts, e.studied_credits, e.highest_education,
       e.date_registration, e.days, e.gender, e.disability, e.age_band, e.imd_band, e.region,
       k.clicks, k.last_7, k.last_14, k.prior_14, k.active_days, k.last_active, k.before_start,
       {activity_columns},
       percent_rank() OVER (PARTITION BY e.code_module, e.code_presentation, e.day
                            ORDER BY coalesce(k.clicks, 0)) AS percentile,
       u.due, u.submitted, u.missed, u.mean_score, u.last_score, u.late
FROM enrolled e
LEFT JOIN clicks k USING (code_module, code_presentation, id_student, day)
LEFT JOIN due u USING (code_module, code_presentation, id_student, day)
ORDER BY e.code_presentation, e.code_module, e.day, e.id_student
"""
# The percentile compares a student with the whole cohort, so one student is picked only
# after it is computed.
ONE = "SELECT * FROM ({query}) WHERE id_student = ?::DOUBLE"


def _query() -> str:
    by = [f"sum(v.sum_click) FILTER (WHERE s.activity_type = '{a}') AS c_{a}" for a in ACTIVITY]
    others = "', '".join(ACTIVITY)
    by.append(f"sum(v.sum_click) FILTER (WHERE s.activity_type NOT IN ('{others}')) AS c_other")
    cols = ", ".join(f"k.c_{a}" for a in (*ACTIVITY, "other"))
    return QUERY.format(by_activity=",\n           ".join(by), activity_columns=cols)


@dataclass
class Table:
    """One row per student still enrolled on each checkpoint day."""

    x: np.ndarray
    at_risk: np.ndarray  # failed or withdrew
    module: np.ndarray
    presentation: np.ndarray
    student: np.ndarray
    day: np.ndarray
    result: np.ndarray
    unregistered: np.ndarray  # day of unregistration, NaN if never
    audit: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.at_risk)

    def where(self, mask: np.ndarray) -> Table:
        return Table(
            self.x[mask],
            self.at_risk[mask],
            self.module[mask],
            self.presentation[mask],
            self.student[mask],
            self.day[mask],
            self.result[mask],
            self.unregistered[mask],
            {k: v[mask] for k, v in self.audit.items()},
        )


def number(values) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values])


def build(
    db: duckdb.DuckDBPyConnection,
    checkpoints=CHECKPOINTS,
    module: str | None = None,
    presentation: str | None = None,
    student: int | None = None,
) -> Table:
    """Every enrolment, or only those of one module, presentation or student."""
    params = [list(checkpoints), module, module, presentation, presentation]
    if student is None:
        rows = db.execute(_query(), params).fetchall()
    else:
        rows = db.execute(ONE.format(query=_query()), [*params, student]).fetchall()
    if not rows:
        raise LookupError("no student matches, or none was still enrolled on those days")
    cols = list(zip(*rows, strict=True))
    (
        module,
        presentation,
        student,
        day,
        result,
        unreg,
        attempts,
        credits,
        education,
        registered,
        length,
        gender,
        disability,
        age,
        imd,
        region,
        clicks,
        last_7,
        last_14,
        prior_14,
        active,
        last_active,
        before,
    ) = cols[:23]
    by_activity = cols[23 : 23 + len(ACTIVITY) + 1]
    percentile, due, submitted, missed, mean_score, last_score, late = cols[
        23 + len(ACTIVITY) + 1 :
    ]

    day = number(day)
    clicks_n = np.nan_to_num(number(clicks))
    last_14_n = np.nan_to_num(number(last_14))
    since = day - number(last_active)
    since = np.where(np.isnan(since), day + 25, since)  # never active: since before the start
    x = np.column_stack(
        [
            day,
            [MODULES.index(m) for m in module],
            [p.endswith("J") for p in presentation],
            number(length),
            -number(registered),
            number(attempts),
            number(credits),
            [EDUCATION.index(e) if e in EDUCATION else np.nan for e in education],
            np.log1p(clicks_n),
            np.log1p(np.nan_to_num(number(last_7))),
            np.log1p(last_14_n),
            np.nan_to_num(number(active)),
            since,
            np.log1p(np.nan_to_num(number(before))),
            np.log1p(last_14_n) - np.log1p(np.nan_to_num(number(prior_14))),
            number(percentile),
            *(np.log1p(np.nan_to_num(number(c))) for c in by_activity),
            np.nan_to_num(number(due)),
            np.nan_to_num(number(submitted)),
            np.nan_to_num(number(missed)),
            number(mean_score),
            number(last_score),
            number(late),
        ]
    ).astype(float)
    result = np.array(result)
    return Table(
        x=x,
        at_risk=np.isin(result, ["Fail", "Withdrawn"]).astype(int),
        module=np.array(module),
        presentation=np.array(presentation),
        student=np.array(student, dtype=int),
        day=day.astype(int),
        result=result,
        unregistered=number(unreg),
        audit={
            "gender": np.array(gender),
            "disability": np.array(disability),
            "age_band": np.array(age),
            "imd_band": np.array([v or "unknown" for v in imd]),
            "region": np.array(region),
        },
    )
