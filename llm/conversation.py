
from llm.gemini_client import GeminiClient


class ConversationManager:
    """Manages conversation history and multi-turn interactions."""

    def __init__(self, gemini_client=None):
        # Use an existing client or create a new one
        self.client = gemini_client or GeminiClient()

        # Stores all messages in the conversation
        self.history = []

    def add_message(self, role: str, content: str):
        """Add a message to conversation history."""

        if role not in ("user", "assistant"):
            raise ValueError("Role must be 'user' or 'assistant'.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        self.history.append({
            "role": role,
            "content": content.strip()
        })

    def build_prompt(self, new_message: str) -> str:
        """Build a prompt containing previous messages and the new message."""

        if not isinstance(new_message, str) or not new_message.strip():
            raise ValueError("Message cannot be empty.")

        conversation = []

        for message in self.history:
            role = message["role"].capitalize()
            content = message["content"]

            conversation.append(f"{role}: {content}")

        conversation.append(f"User: {new_message.strip()}")

        return (
            "Continue the following conversation. "
            "Use the previous messages as context.\n\n"
            + "\n".join(conversation)
            + "\nAssistant:"
        )

    def send_message(self, message: str) -> str:
        """Send a message to Gemini and update conversation history."""

        prompt = self.build_prompt(message)

        response = self.client.generate_response(prompt)

        self.add_message("user", message)
        self.add_message("assistant", response)

        return response

    def get_history(self):
        """Return a copy of conversation history."""
        return [message.copy() for message in self.history]

    def clear_history(self):
        """Clear all messages from the conversation."""
        self.history.clear()

    def close(self):
        """Close the Gemini client."""
        self.client.close()
