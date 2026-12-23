import numpy as np

from madrasa import reasons
from madrasa.features import NAMES


def test_words_read_naturally():
    assert reasons.words("days_since_active", 20, 56) == "no activity for 20 days"
    assert reasons.words("days_since_active", 81, 56) == "no activity since the course started"
    assert reasons.words("assessments_missed", 1, 56) == "1 assessment not handed in"
    assert reasons.words("mean_score", np.nan, 56) == "no marked work yet"
    assert reasons.words("click_percentile", 0.1, 56) == "less active than 90% of the module"
    assert reasons.words("clicks_forumng", 0, 56) == "little use of the forum"


def test_explain_names_the_feature_that_drives_the_risk():
    class Model:  # risk rises with days since last active, and nothing else
        def predict_proba(self, x):
            p = np.clip(x[:, NAMES.index("days_since_active")] / 50, 0, 1)
            return np.column_stack([1 - p, p])

    x = np.zeros((2, len(NAMES)))
    x[:, NAMES.index("day")] = 56
    x[0, NAMES.index("days_since_active")] = 40
    typical = np.zeros_like(x)
    typical[:, NAMES.index("days_since_active")] = 3
    out = reasons.explain(Model(), x, typical)
    assert out[0] == ["no activity for 40 days"] and out[1] == []
