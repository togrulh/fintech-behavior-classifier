from fintech_behavior_classifier.features import FEATURE_COLUMNS, validate_feature_payload


def test_validate_feature_payload_returns_ordered_numeric_features():
    payload = {name: 1 for name in FEATURE_COLUMNS}
    validated = validate_feature_payload(payload)
    assert list(validated) == FEATURE_COLUMNS
    assert all(isinstance(value, float) for value in validated.values())

