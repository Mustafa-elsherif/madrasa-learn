import duckdb
import numpy as np
import pytest

from madrasa import features as f


@pytest.fixture
def tiny():
    """Two students on one presentation, with clicks and work before and after day 14."""
    db = duckdb.connect()
    db.execute(
        "CREATE TABLE courses AS SELECT 'AAA' code_module, '2013J' code_presentation, "
        "268.0 module_presentation_length"
    )
    db.execute("""CREATE TABLE studentInfo AS SELECT * FROM (VALUES
        ('AAA', '2013J', 1.0, 'M', 'East', 'A Level or Equivalent', '20-30%', '0-35', 0.0, 60.0,
         'N', 'Pass'),
        ('AAA', '2013J', 2.0, 'F', 'East', 'HE Qualification', NULL, '35-55', 1.0, 120.0,
         'Y', 'Withdrawn'),
        ('AAA', '2013J', 3.0, 'F', 'East', 'HE Qualification', '0-10%', '35-55', 0.0, 60.0,
         'N', 'Withdrawn'))
        t(code_module, code_presentation, id_student, gender, region, highest_education,
          imd_band, age_band, num_of_prev_attempts, studied_credits, disability, final_result)""")
    db.execute("""CREATE TABLE studentRegistration AS SELECT * FROM (VALUES
        ('AAA', '2013J', 1.0, -30.0, NULL), ('AAA', '2013J', 2.0, -5.0, 40.0),
        ('AAA', '2013J', 3.0, -5.0, 10.0))
        t(code_module, code_presentation, id_student, date_registration, date_unregistration)""")
    db.execute("""CREATE TABLE vle AS SELECT * FROM (VALUES
        (10.0, 'AAA', '2013J', 'resource', NULL, NULL), (11.0, 'AAA', '2013J', 'quiz', NULL, NULL))
        t(id_site, code_module, code_presentation, activity_type, week_from, week_to)""")
    db.execute("""CREATE TABLE studentVle AS SELECT * FROM (VALUES
        (1.0, 10.0, -3.0, 5.0, 'AAA', '2013J'), (1.0, 11.0, 12.0, 7.0, 'AAA', '2013J'),
        (1.0, 11.0, 15.0, 999.0, 'AAA', '2013J'), (2.0, 10.0, 2.0, 1.0, 'AAA', '2013J'))
        t(id_student, id_site, date, sum_click, code_module, code_presentation)""")
    db.execute("""CREATE TABLE assessments AS SELECT * FROM (VALUES
        ('AAA', '2013J', 100.0, 'TMA', 10.0, 10.0), ('AAA', '2013J', 101.0, 'TMA', 20.0, 10.0),
        ('AAA', '2013J', 102.0, 'Exam', NULL, 100.0))
        t(code_module, code_presentation, id_assessment, assessment_type, date, weight)""")
    db.execute("""CREATE TABLE studentAssessment AS SELECT * FROM (VALUES
        (100.0, 1.0, 9.0, 0.0, 80.0), (101.0, 1.0, 16.0, 0.0, 40.0), (100.0, 2.0, 13.0, 0.0, 55.0))
        t(id_assessment, id_student, date_submitted, is_banked, score)""")
    return db


def col(table, name):
    return table.x[:, f.NAMES.index(name)]


def test_only_what_was_known_on_the_day_is_used(tiny):
    t = f.build(tiny, checkpoints=(14,))
    assert list(t.student) == [1, 2]  # student 3 unregistered on day 10
    assert np.allclose(col(t, "clicks"), np.log1p([12, 1]))  # day-15 clicks are unseen
    assert np.allclose(col(t, "clicks_before_start"), np.log1p([5, 0]))
    assert np.allclose(col(t, "clicks_quiz"), np.log1p([7, 0]))
    assert list(col(t, "assessments_due")) == [1, 1]
    assert list(col(t, "assessments_submitted")) == [1, 1]
    assert list(col(t, "assessments_missed")) == [0, 0]
    assert list(col(t, "mean_score")) == [80, 55]  # the day-16 score is unseen
    assert list(col(t, "days_since_active")) == [2, 12]


def test_a_later_day_sees_more(tiny):
    t = f.build(tiny, checkpoints=(14, 28))
    later = t.where(t.day == 28)
    assert list(later.student) == [1, 2]
    assert list(col(later, "assessments_missed")) == [0, 1]
    assert np.isclose(col(later, "mean_score")[0], 60)


def test_labels_and_audit_fields(tiny):
    t = f.build(tiny, checkpoints=(14,))
    assert list(t.at_risk) == [0, 1]
    assert list(t.audit["imd_band"]) == ["20-30%", "unknown"]
    assert set(f.AUDIT) == set(t.audit)
    assert not set(f.AUDIT) & set(f.NAMES)  # never a model input


def test_the_real_table(db):
    t = f.build(db, checkpoints=(14,))
    assert len(t) == 28_119 and t.x.shape[1] == len(f.NAMES)
    assert 0.44 < t.at_risk.mean() < 0.46


def test_a_single_student_can_be_selected(tiny):
    t = f.build(tiny, checkpoints=(14,), student=2)
    assert list(t.student) == [2]
    everyone = f.build(tiny, checkpoints=(14,))
    assert col(t, "click_percentile")[0] == col(everyone, "click_percentile")[1]
    assert len(f.build(tiny, checkpoints=(14,), module="AAA", presentation="2013J")) == 2
    with pytest.raises(LookupError):
        f.build(tiny, checkpoints=(14,), student=3)  # unregistered on day 10
