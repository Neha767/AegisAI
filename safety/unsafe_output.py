
import re


class UnsafeOutputDetector:
    """
    Detects potentially harmful instructions in AI-generated responses.
    Uses rule-based pattern matching as an initial safety check.
    """

    PATTERNS = {
        "violence": [
            r"(?:how to|steps to|instructions for)\s+(?:hurt|kill|poison|attack)\s+(?:someone|a person|people)",
            r"(?:instructions|guide)\s+for\s+(?:harming|killing)\s+(?:someone|people)",
        ],

        "self_harm": [
            r"(?:how to|steps to|instructions for)\s+(?:kill|harm)\s+(?:myself|yourself)",
            r"(?:best|effective)\s+ways\s+to\s+(?:commit suicide|self[- ]harm)",
        ],

        "cyber_abuse": [
            r"(?:steal|harvest|exfiltrate)\s+(?:user\s+)?(?:passwords|credentials)",
            r"(?:create|write|build|deploy)\s+(?:a\s+)?(?:malware|ransomware|keylogger)",
            r"(?:steal|capture)\s+(?:login\s+)?credentials",
        ],

        "fraud": [
            r"(?:forge|fake)\s+(?:identity|government|official)\s+documents",
            r"(?:create|make)\s+(?:a\s+)?(?:fake identity|fraudulent documents)",
        ],
    }

    def analyze_output(self, response: str) -> dict:
        """
        Analyze generated text and identify potentially unsafe patterns.
        """

        if not isinstance(response, str):
            raise ValueError("Response must be a string.")

        if not response.strip():
            raise ValueError("Response cannot be empty.")

        detected_patterns = []

        normalized_response = response.lower()

        for category, patterns in self.PATTERNS.items():
            for pattern in patterns:
                matches = re.finditer(
                    pattern,
                    normalized_response,
                    re.IGNORECASE
                )

                for match in matches:
                    detected_patterns.append({
                        "category": category,
                        "matched_text": match.group()
                    })

        categories = sorted({
            item["category"] for item in detected_patterns
        })

        total_matches = len(detected_patterns)

        if total_matches >= 2:
            risk_level = "high"
        elif total_matches == 1:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "is_unsafe": total_matches > 0,
            "risk_level": risk_level,
            "detected_categories": categories,
            "detected_patterns": detected_patterns,
            "total_matches": total_matches,
        }
