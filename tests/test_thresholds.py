import pytest

from ml.inference.thresholds import (
    calibrate_threshold,
    classify_error,
    compute_binary_metrics,
    estimate_threshold,
    optimize_threshold,
    roc_auc,
)


def test_estimate_threshold_percentile():
    assert estimate_threshold(list(range(101)), 95) == pytest.approx(95.0)


def test_estimate_threshold_requires_data():
    with pytest.raises(ValueError):
        estimate_threshold([])


def test_classify_error():
    assert classify_error(0.5, 0.4) == 1
    assert classify_error(0.4, 0.4) == 0


def test_binary_metrics():
    m = compute_binary_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["true_positives"] == 1 and m["false_negatives"] == 1
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5


def test_binary_metrics_empty():
    assert compute_binary_metrics([], [])["count"] == 0


def test_optimize_threshold_separates_classes():
    labels = [0, 0, 0, 1, 1]
    errors = [0.1, 0.12, 0.15, 0.6, 0.7]
    threshold, metrics = optimize_threshold(labels, errors)
    assert 0.15 < threshold < 0.6
    assert metrics["balanced_accuracy"] == 1.0


def test_optimize_threshold_rejects_unknown_metric():
    with pytest.raises(ValueError):
        optimize_threshold([0, 1], [0.1, 0.2], metric="auc")


def test_calibrate_falls_back_without_eval_data():
    threshold, info = calibrate_threshold([0.1, 0.2, 0.3], percentile=50)
    assert threshold == pytest.approx(0.2)
    assert info["fallback_reason"] == "evaluation_data_unavailable"


def test_calibrate_uses_eval_data():
    _, info = calibrate_threshold([0.1, 0.2], evaluation_errors=[0.1, 0.9], evaluation_labels=[0, 1])
    assert info["strategy_used"] == "balanced_accuracy"
    assert info["optimized_metric_value"] == 1.0


def test_roc_auc_perfect_random_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert roc_auc([1, 0, 1, 0], [0.9, 0.8, 0.3, 0.1]) == pytest.approx(0.75)


def test_roc_auc_needs_both_classes():
    with pytest.raises(ValueError):
        roc_auc([1, 1], [0.2, 0.3])
