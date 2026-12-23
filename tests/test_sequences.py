import numpy as np
from test_features import tiny  # noqa: F401 - the same hand-made database

from madrasa import sequences as sq


def test_weeks_end_on_checkpoint_days():
    assert sq.STEPS[0] == 2 and sq.STEPS[-1] == 28 and sq.WEEKS == 29


def test_each_click_lands_in_its_week(tiny):  # noqa: F811
    s = sq.build(tiny)
    first = list(s.student).index(1)
    quiz = sq.WEEKLY.index("clicks_quiz")
    resource = sq.WEEKLY.index("clicks_resource")
    assert np.isclose(s.weekly[first, 0, resource], np.log1p(5))  # before the start: week 0
    assert np.isclose(s.weekly[first, 2, quiz], np.log1p(7))  # day 12: week 2
    assert np.isclose(s.weekly[first, 3, quiz], np.log1p(999))  # day 15: week 3


def test_work_and_missing_work(tiny):  # noqa: F811
    s = sq.build(tiny)
    second = list(s.student).index(2)
    missed = s.weekly[second, :, sq.WEEKLY.index("missed_so_far")]
    assert missed[2] == 0 and missed[3] == 1 and missed[-1] == 1  # day-20 work never came
    assert s.weekly[second, 2, sq.WEEKLY.index("submitted")] == 1


def test_enrolment_by_checkpoint(tiny):  # noqa: F811
    s = sq.build(tiny)
    third = list(s.student).index(3)
    assert not s.enrolled[third].any()  # left on day 10
    second = list(s.student).index(2)
    assert list(s.enrolled[second][:3]) == [True, True, False]  # left on day 40
