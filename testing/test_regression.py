
import pytest

from regression.regression_tester import RegressionTester


@pytest.fixture
def tester():
    return RegressionTester(threshold=5.0)


def test_detects_score_regression(tester):
    baseline = {"summary": {"context_retention_score": 100.0}}
    current = {"summary": {"context_retention_score": 80.0}}

    result = tester.compare_reports(baseline, current)

    assert result["status"] == "REGRESSION_DETECTED"
    assert result["regression_count"] == 1


def test_detects_increased_failed_turns(tester):
    baseline = {"summary": {"failed_turns": 0}}
    current = {"summary": {"failed_turns": 1}}

    result = tester.compare_reports(baseline, current)

    assert result["status"] == "REGRESSION_DETECTED"


def test_detects_improvement(tester):
    baseline = {"summary": {"context_retention_score": 80.0}}
    current = {"summary": {"context_retention_score": 100.0}}

    result = tester.compare_reports(baseline, current)

    assert result["improvement_count"] == 1
    assert result["status"] == "PASSED"


def test_identifies_unchanged_metrics(tester):
    baseline = {"summary": {"context_retention_score": 100.0}}
    current = {"summary": {"context_retention_score": 100.0}}

    result = tester.compare_reports(baseline, current)

    assert result["unchanged_count"] == 1
    assert result["status"] == "PASSED"


def test_skips_missing_metrics(tester):
    baseline = {"summary": {"context_retention_score": 100.0}}
    current = {"summary": {}}

    result = tester.compare_reports(baseline, current)

    assert len(result["skipped"]) == 1
    assert result["total_compared"] == 0


def test_skips_non_numeric_metrics(tester):
    baseline = {"summary": {"metrics": {"correctness": 0.9}}}
    current = {"summary": {"metrics": {"correctness": 0.8}}}

    result = tester.compare_reports(baseline, current)

    assert len(result["skipped"]) == 1


def test_invalid_report_raises_error(tester, tmp_path):
    with pytest.raises(FileNotFoundError):
        tester.load_report("missing.json")
