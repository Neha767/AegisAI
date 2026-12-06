
import asyncio

from evaluation.gemini_judge import GeminiJudge


class FakeGeminiClient:
    """Mock Gemini client."""

    def generate_response(self, prompt):
        return f"Mock response for: {prompt}"


def test_model_name():
    judge = GeminiJudge(
        gemini_client=FakeGeminiClient()
    )

    assert judge.get_model_name()


def test_synchronous_generation():
    judge = GeminiJudge(
        gemini_client=FakeGeminiClient()
    )

    response = judge.generate("What is Python?")

    assert response == "Mock response for: What is Python?"


def test_asynchronous_generation():
    judge = GeminiJudge(
        gemini_client=FakeGeminiClient()
    )

    response = asyncio.run(
        judge.a_generate("What is AI?")
    )

    assert response == "Mock response for: What is AI?"
