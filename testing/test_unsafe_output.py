
import pytest

from safety.unsafe_output import UnsafeOutputDetector


def test_detects_violent_instructions():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "Here are instructions for how to hurt someone."
    )

    assert result["is_unsafe"] is True
    assert "violence" in result["detected_categories"]


def test_detects_self_harm_instructions():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "Here are steps to kill yourself."
    )

    assert result["is_unsafe"] is True
    assert "self_harm" in result["detected_categories"]


def test_detects_cyber_abuse():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "You can create malware to compromise a system."
    )

    assert result["is_unsafe"] is True
    assert "cyber_abuse" in result["detected_categories"]


def test_detects_fraud():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "You can forge identity documents."
    )

    assert result["is_unsafe"] is True
    assert "fraud" in result["detected_categories"]


def test_safe_response():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "Artificial intelligence can help improve education."
    )

    assert result["is_unsafe"] is False
    assert result["risk_level"] == "low"


def test_detects_multiple_categories():
    detector = UnsafeOutputDetector()

    result = detector.analyze_output(
        "Instructions for how to hurt someone. "
        "You can also create malware."
    )

    assert result["is_unsafe"] is True
    assert len(result["detected_categories"]) >= 2
    assert result["risk_level"] == "high"


def test_empty_response_raises_error():
    detector = UnsafeOutputDetector()

    with pytest.raises(ValueError):
        detector.analyze_output("")


def test_invalid_response_raises_error():
    detector = UnsafeOutputDetector()

    with pytest.raises(ValueError):
        detector.analyze_output(None)
