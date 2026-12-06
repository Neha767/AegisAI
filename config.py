
import os
from dotenv import load_dotenv

# Load environment variables from the project's .env file
load_dotenv()

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


def validate_config():
    """Validate required application configuration."""

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Please configure it in your .env file."
        )

    if not GEMINI_MODEL:
        raise ValueError(
            "GEMINI_MODEL is missing. "
            "Please configure it in your .env file."
        )

    return True


if __name__ == "__main__":
    validate_config()

    print("AegisAI configuration loaded successfully!")
    print(f"Gemini Model: {GEMINI_MODEL}")
    print("Gemini API Key: Configured (hidden)")
