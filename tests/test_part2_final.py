import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from part2_final import auc, bootstrap, mean_auc, unit


def test_auc_matches_scikit_learn_with_ties():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 300), rng.integers(0, 8, 300).astype(float)
    assert auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_auc_needs_both_classes():
    assert np.isnan(auc(np.ones(5), np.arange(5.0)))


def test_the_bootstrap_unit_is_the_source_video_or_the_dfd_actor():
    assert unit("953") == "953" and unit("01__meeting_serious") == "01"


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    units = np.repeat(np.arange(60).astype(str), 4)
    y = np.tile([1, 1, 0, 0], 60)
    score = y + rng.normal(0, 1, len(y))
    low, high = bootstrap([(y, score, units)], mean_auc, n=300)
    assert low < auc(y, score) < high
    assert high - low < 0.3
