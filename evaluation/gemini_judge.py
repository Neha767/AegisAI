
import asyncio

from deepeval.models import DeepEvalBaseLLM

from config import GEMINI_MODEL
from llm.gemini_client import GeminiClient


class GeminiJudge(DeepEvalBaseLLM):
    """
    Connects DeepEval with AegisAI's existing Gemini client.
    """

    def __init__(self, gemini_client=None):

        # Initialize attributes BEFORE the parent constructor.
        # DeepEval calls load_model() during its initialization.
        self.gemini_client = gemini_client
        self._owns_client = gemini_client is None

        # Initialize DeepEval
        super().__init__(model=GEMINI_MODEL)

    def load_model(self):
        """Initialize GeminiClient when required."""

        if self.gemini_client is None:
            self.gemini_client = GeminiClient()

        return self.gemini_client

    def generate(self, prompt: str, *args, **kwargs) -> str:
        """Generate an LLM response synchronously."""

        client = self.load_model()
        return client.generate_response(prompt)

    async def a_generate(
        self, prompt: str, *args, **kwargs
    ) -> str:
        """Generate an LLM response asynchronously."""

        return await asyncio.to_thread(
            self.generate,
            prompt
        )

    def get_model_name(self) -> str:
        """Return the configured Gemini model name."""

        return GEMINI_MODEL

    def close(self):
        """Close the client only if this adapter owns it."""

        if self._owns_client and self.gemini_client is not None:
            self.gemini_client.close()
            self.gemini_client = None
