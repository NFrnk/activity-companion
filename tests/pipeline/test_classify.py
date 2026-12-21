import numpy as np

from pipeline.candidates.classify import evaluate


def test_evaluate_ranks_separable_positives_on_top() -> None:
    rng = np.random.default_rng(0)
    unlabelled = rng.normal(0, 1, (2000, 4))
    positives = rng.normal(3, 1, (100, 4))
    x = np.vstack([unlabelled, positives])
    y = np.r_[np.zeros(2000, bool), np.ones(100, bool)]
    metrics = evaluate(x, y)
    assert metrics["auc"] > 0.95
    assert metrics["top10%"] > 0.8


def test_evaluate_is_near_chance_without_signal() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (2100, 4))
    y = np.r_[np.zeros(2000, bool), np.ones(100, bool)]
    assert 0.35 < evaluate(x, y)["auc"] < 0.65
