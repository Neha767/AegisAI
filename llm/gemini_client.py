
from google import genai
from google.genai import errors

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    validate_config,
)


class GeminiClientError(Exception):
    """Custom exception for Gemini client errors."""
    pass


class GeminiClient:
    """Handles communication with the Gemini API."""

    def __init__(self):
        # Validate application configuration
        validate_config()

        # Store the selected model
        self.model = GEMINI_MODEL

        # Initialize Gemini client
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    def generate_response(self, prompt: str) -> str:
        """
        Send a prompt to Gemini using the Interactions API
        and return the generated text.
        """

        # Validate input
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            interaction = self.client.interactions.create(
                model=self.model,
                input=prompt,
                store=False
            )

            response_text = interaction.output_text

            if not response_text or not response_text.strip():
                raise GeminiClientError(
                    "Gemini returned an empty response."
                )

            return response_text.strip()

        except errors.APIError as error:
            raise GeminiClientError(
                f"Gemini API error ({error.code}): {error.message}"
            ) from error

    def close(self):
        """Close the underlying HTTP client."""
        self.client.close()

