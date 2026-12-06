
import pytest

from evaluation.evaluator import Evaluator


class FakeGeminiClient:
    """Mock Gemini client for testing."""

    def __init__(self, response=None, error=None):
        self.response = response or (
            "Python is a high-level programming language."
        )
        self.error = error

    def generate_response(self, prompt):
        if self.error:
            raise self.error

        return self.response


class FakeMetric:
    """Mock DeepEval metric."""

    def __init__(self, score=0.9, success=True, reason="Test passed"):
        self.score = score
        self.success = success
        self.reason = reason

    def measure(self, test_case):
        return None


class FakeDatasetLoader:
    """Mock dataset loader."""

    def __init__(self, dataset):
        self.dataset = dataset

    def load_dataset(self):
        return self.dataset


@pytest.fixture
def sample_test_case():
    return {
        "id": "G001",
        "category": "programming",
        "question": "What is Python?",
        "expected_answer": "Python is a programming language.",
    }


@pytest.fixture
def fake_metrics():
    return {
        "correctness": FakeMetric(),
        "relevancy": FakeMetric(),
        "faithfulness": FakeMetric(),
        "hallucination": FakeMetric(),
    }


def create_evaluator(dataset, client=None, metrics=None):
    """Create an evaluator with mock dependencies."""

    return Evaluator(
        dataset_loader=FakeDatasetLoader(dataset),
        gemini_client=client or FakeGeminiClient(),
        metrics=metrics or {
            "correctness": FakeMetric(),
            "relevancy": FakeMetric(),
            "faithfulness": FakeMetric(),
            "hallucination": FakeMetric(),
        },
    )


def test_evaluate_test_case_without_context(sample_test_case):
    """Context-based metrics should be skipped."""

    evaluator = create_evaluator([sample_test_case])

    result = evaluator.evaluate_test_case(sample_test_case)

    assert result["status"] == "partial"
    assert result["actual_output"] is not None

    assert result["metrics"]["correctness"]["status"] == "completed"
    assert result["metrics"]["relevancy"]["status"] == "completed"
    assert result["metrics"]["faithfulness"]["status"] == "skipped"
    assert result["metrics"]["hallucination"]["status"] == "skipped"


def test_evaluate_test_case_with_context(sample_test_case):
    """All four metrics should run when context is supplied."""

    sample_test_case["context"] = [
        "Python is a high-level, interpreted programming language."
    ]

    evaluator = create_evaluator([sample_test_case])

    result = evaluator.evaluate_test_case(sample_test_case)

    assert result["status"] == "completed"

    for metric_result in result["metrics"].values():
        assert metric_result["status"] == "completed"


def test_gemini_generation_failure(sample_test_case):
    """Generation failures should be captured."""

    client = FakeGeminiClient(
        error=RuntimeError("Gemini API unavailable")
    )

    evaluator = create_evaluator(
        [sample_test_case],
        client=client,
    )

    result = evaluator.evaluate_test_case(sample_test_case)

    assert result["status"] == "error"
    assert "Gemini API unavailable" in result["error"]
    assert result["actual_output"] is None


def test_invalid_context(sample_test_case):
    """Invalid context formats should be rejected."""

    sample_test_case["context"] = {"invalid": "context"}

    evaluator = create_evaluator([sample_test_case])

    result = evaluator.evaluate_test_case(sample_test_case)

    assert result["status"] == "error"
    assert "Context must be" in result["error"]


def test_evaluate_dataset(sample_test_case):
    """The controller should evaluate every dataset entry."""

    second_case = {
        **sample_test_case,
        "id": "G002",
        "question": "What is Java?",
    }

    evaluator = create_evaluator(
        [sample_test_case, second_case]
    )

    output = evaluator.evaluate_dataset()

    assert output["summary"]["total_test_cases"] == 2
    assert len(output["results"]) == 2


def test_summary_calculation():
    """Summary should calculate average scores correctly."""

    results = [
        {
            "status": "completed",
            "metrics": {
                "correctness": {
                    "status": "completed",
                    "score": 0.8,
                    "success": True,
                }
            },
        },
        {
            "status": "partial",
            "metrics": {
                "correctness": {
                    "status": "completed",
                    "score": 0.6,
                    "success": False,
                }
            },
        },
    ]

    summary = Evaluator._generate_summary(results)

    assert summary["total_test_cases"] == 2
    assert summary["completed"] == 1
    assert summary["partial"] == 1
    assert summary["metrics"]["correctness"]["passed"] == 1
    assert summary["metrics"]["correctness"]["failed"] == 1
    assert summary["metrics"]["correctness"]["average_score"] == pytest.approx(0.7)
