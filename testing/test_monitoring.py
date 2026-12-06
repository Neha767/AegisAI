
import json
import pytest

from monitoring.metrics_tracker import MetricsTracker


@pytest.fixture
def tracker(tmp_path):
    return MetricsTracker(results_dir=tmp_path)


def create_report(directory, filename, summary):
    report = {
        "timestamp": "2026-12-07T00:00:00+00:00",
        "summary": summary,
        "results": []
    }

    with open(directory / filename, "w", encoding="utf-8") as file:
        json.dump(report, file)


def test_extracts_numeric_metrics(tracker):
    summary = {
        "context_retention_score": 100.0,
        "failed_turns": 0,
        "metrics": {
            "correctness": 0.9
        }
    }

    metrics = tracker.extract_metrics(summary)

    assert metrics["context_retention_score"] == 100.0
    assert metrics["failed_turns"] == 0
    assert metrics["metrics.correctness"] == 0.9


def test_ignores_boolean_values(tracker):
    summary = {
        "passed": True,
        "score": 95.0
    }

    metrics = tracker.extract_metrics(summary)

    assert "passed" not in metrics
    assert metrics["score"] == 95.0


def test_records_report(tracker, tmp_path):
    create_report(
        tmp_path,
        "sample.json",
        {"context_retention_score": 100.0}
    )

    result = tracker.record_report("sample.json")

    assert result["status"] == "RECORDED"
    assert result["metrics_count"] == 1


def test_prevents_duplicate_records(tracker, tmp_path):
    create_report(
        tmp_path,
        "sample.json",
        {"context_retention_score": 100.0}
    )

    tracker.record_report("sample.json")
    result = tracker.record_report("sample.json")

    assert result["status"] == "ALREADY_RECORDED"

    history = tracker.load_history()
    assert len(history["records"]) == 1


def test_loads_all_available_reports(tracker, tmp_path):
    create_report(
        tmp_path,
        "latest_evaluation.json",
        {"completed": 5}
    )

    create_report(
        tmp_path,
        "multi_turn_evaluation.json",
        {"context_retention_score": 100.0}
    )

    results = tracker.record_all_reports()

    assert results[0]["status"] == "RECORDED"
    assert results[1]["status"] == "RECORDED"
    assert results[2]["status"] == "SKIPPED"


def test_gets_available_metrics(tracker, tmp_path):
    create_report(
        tmp_path,
        "sample.json",
        {"score": 95.0, "failed_turns": 0}
    )

    tracker.record_report("sample.json")

    metrics = tracker.get_available_metrics()

    assert "score" in metrics
    assert "failed_turns" in metrics


def test_detects_increasing_trend(tracker, tmp_path):
    history = {
        "records": [
            {
                "source": "run1.json",
                "recorded_at": "2026-12-06T00:00:00+00:00",
                "metrics": {"score": 80.0}
            },
            {
                "source": "run2.json",
                "recorded_at": "2026-12-07T00:00:00+00:00",
                "metrics": {"score": 95.0}
            }
        ]
    }

    tracker.save_history(history)

    trend = tracker.get_trends("score")

    assert trend["trend"] == "INCREASING"
    assert trend["changes"][0]["difference"] == 15.0


def test_detects_stable_trend(tracker, tmp_path):
    history = {
        "records": [
            {
                "source": "run1.json",
                "recorded_at": "2026-12-06T00:00:00+00:00",
                "metrics": {"score": 90.0}
            },
            {
                "source": "run2.json",
                "recorded_at": "2026-12-07T00:00:00+00:00",
                "metrics": {"score": 90.0}
            }
        ]
    }

    tracker.save_history(history)

    trend = tracker.get_trends("score")

    assert trend["trend"] == "STABLE"


def test_returns_no_data_for_unknown_metric(tracker):
    trend = tracker.get_trends("unknown_metric")

    assert trend["trend"] == "NO_DATA"


def test_missing_report_raises_error(tracker):
    with pytest.raises(FileNotFoundError):
        tracker.record_report("missing.json")
