from orchestration.agents import determine_priority


def test_normal_events_are_medium():
    assert determine_priority("normal", threshold_gap=5.0, threshold=3.0) == "medium"


def test_relative_gap_works_on_any_scale():
    # normalised scores (threshold ~3)
    assert determine_priority("anomaly", threshold_gap=1.0, threshold=3.0) == "high"
    assert determine_priority("anomaly", threshold_gap=0.2, threshold=3.0) == "medium"
    # legacy mean-MSE scores (threshold ~0.003)
    assert determine_priority("anomaly", threshold_gap=0.001, threshold=0.003) == "high"
    assert determine_priority("anomaly", threshold_gap=0.0001, threshold=0.003) == "medium"


def test_missing_gap_is_medium():
    assert determine_priority("anomaly") == "medium"
