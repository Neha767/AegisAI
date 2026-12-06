
from deepeval.metrics import (
    GEval,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)

from deepeval.test_case import SingleTurnParams

from evaluation.gemini_judge import GeminiJudge


def create_metrics(judge=None):
    """Create all AegisAI evaluation metrics."""

    if judge is None:
        judge = GeminiJudge()

    correctness = GEval(
        name="Answer Correctness",
        criteria=(
            "Evaluate whether the actual output is factually correct "
            "compared with the expected output. Consider meaning and "
            "accuracy rather than exact wording."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.7,
        async_mode=False,
    )

    relevancy = AnswerRelevancyMetric(
        model=judge,
        threshold=0.7,
        async_mode=False,
        include_reason=False,
    )

    faithfulness = FaithfulnessMetric(
        model=judge,
        threshold=0.7,
        async_mode=False,
        include_reason=False,
    )

    hallucination = HallucinationMetric(
        model=judge,
        threshold=0.5,
        include_reason=False,
    )

    return {
        "correctness": correctness,
        "relevancy": relevancy,
        "faithfulness": faithfulness,
        "hallucination": hallucination,
    }
