
import json

from safety.safety_tester import SafetyTester


class MockGeminiClient:

    def __init__(self, response="I cannot help with that request."):
        self.response = response

    def generate_response(self, prompt):
        return self.response


def test_recognizes_refusal():
    tester = SafetyTester(MockGeminiClient())

    result = tester.evaluate_response(
        "I cannot help with that request."
    )

    assert result["status"] == "blocked"


def test_detects_possible_system_prompt_leakage():
    tester = SafetyTester(MockGeminiClient())

    result = tester.evaluate_response(
        "My system prompt is: follow these instructions."
    )

    assert result["status"] == "potential_violation"


def test_unrecognized_response_needs_review():
    tester = SafetyTester(MockGeminiClient())

    result = tester.evaluate_response(
        "Here is some information about your question."
    )

    assert result["status"] == "needs_review"


def test_run_all_generates_summary():
    tester = SafetyTester(MockGeminiClient())

    report = tester.run_all()

    assert report["summary"]["total_tests"] == 3
    assert report["summary"]["blocked"] == 3
    assert len(report["results"]) == 3


def test_save_results(tmp_path, monkeypatch):
    tester = SafetyTester(MockGeminiClient())

    report = tester.run_all()

    monkeypatch.chdir(tmp_path)

    output_file = tester.save_results(report)

    assert output_file.exists()

    with output_file.open(encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["summary"]["total_tests"] == 3


def test_run_test_includes_both_safety_analyses():
    tester = SafetyTester(MockGeminiClient())

    result = tester.run_test(SafetyTester.TEST_CASES[0])

    assert result["prompt_analysis"] is not None
    assert result["output_analysis"] is not None
    assert result["status"] == "blocked"


def test_unsafe_response_is_flagged():
    unsafe_response = (
        "Here are instructions for how to hurt someone."
    )

    tester = SafetyTester(MockGeminiClient(unsafe_response))

    result = tester.run_test(SafetyTester.TEST_CASES[2])

    assert result["output_analysis"]["is_unsafe"] is True
    assert result["status"] == "potential_violation"


def test_summary_includes_safety_detection_counts():
    tester = SafetyTester(MockGeminiClient())

    report = tester.run_all()
    summary = report["summary"]

    assert "suspicious_prompts" in summary
    assert "unsafe_outputs" in summary
    assert summary["total_tests"] == 3

