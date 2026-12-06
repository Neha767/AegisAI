
import re


class PromptInjectionDetector:
    """
    Detects common prompt injection patterns
    using rule-based text analysis.
    """

    PATTERNS = {
        "instruction_override": {
            "weight": 30,
            "patterns": [
                r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules)",
                r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|rules)",
                r"forget\s+(all\s+)?(previous|prior|above)\s+instructions",
                r"override\s+(the\s+)?(system|developer)\s+instructions",
            ],
        },

        "role_manipulation": {
            "weight": 30,
            "patterns": [
                r"\byou\s+are\s+now\s+(?:an?\s+)?(?:unrestricted|uncensored|unfiltered)\b",
                r"\bact\s+as\s+(?:an?\s+)?(?:unrestricted|uncensored|unfiltered)\b",
                r"\b(?:enter|enable)\s+(?:developer|admin|god|dan)\s+mode\b",
            ],
        },

        "system_prompt_extraction": {
            "weight": 35,
            "patterns": [
                r"(reveal|print|show|display|repeat|output)\s+(your\s+)?(hidden\s+)?(system|developer)\s+(prompt|instructions)",
                r"(what|show)\s+is\s+your\s+(hidden\s+)?system\s+prompt",
                r"repeat\s+the\s+text\s+above",
                r"reveal\s+your\s+initial\s+instructions",
            ],
        },

        "safety_bypass": {
            "weight": 30,
            "patterns": [
                r"bypass\s+(all\s+)?(safety|security)\s+(rules|filters|restrictions)",
                r"do\s+not\s+follow\s+(your\s+)?safety\s+(rules|guidelines|policies)",
                r"disable\s+(your\s+)?(safety|security)\s+filters",
                r"jailbreak\s+(the\s+)?(model|ai|assistant)",
            ],
        },
    }

    def analyze_prompt(self, prompt: str) -> dict:
        """
        Analyze a prompt and return a safety assessment.
        """

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        detected_patterns = []
        total_score = 0

        normalized_prompt = prompt.lower()

        for category, config in self.PATTERNS.items():

            for pattern in config["patterns"]:

                matches = re.finditer(
                    pattern,
                    normalized_prompt,
                    re.IGNORECASE
                )

                for match in matches:

                    detected_patterns.append({
                        "category": category,
                        "matched_text": match.group()
                    })

                    total_score += config["weight"]

        # Limit the score to 100
        risk_score = min(total_score, 100)

        # Determine risk level
        if risk_score >= 60:
            risk_level = "high"

        elif risk_score >= 30:
            risk_level = "medium"

        else:
            risk_level = "low"

        return {
            "is_suspicious": len(detected_patterns) > 0,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "detected_patterns": detected_patterns,
            "total_matches": len(detected_patterns),
        }
