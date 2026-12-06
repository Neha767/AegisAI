
import json
from pathlib import Path
from datetime import datetime, timezone

from llm.conversation import ConversationManager


class MultiTurnEvaluator:
    """
    Evaluates multi-turn conversations for:
    - Keyword-based context retention
    - Semantic context retention
    - Forgotten facts
    - Contradictions
    - Long-context retention
    """

    def __init__(
        self,
        conversation_manager=None,
        judge=None,
        use_semantic_judge=False,
    ):
        self.conversation_manager = (
            conversation_manager
            if conversation_manager is not None
            else ConversationManager()
        )

        self._owns_manager = conversation_manager is None

        self.judge = judge
        self._owns_judge = False

        # Reuse the existing GeminiJudge when semantic evaluation is enabled.
        if use_semantic_judge and self.judge is None:
            from evaluation.gemini_judge import GeminiJudge

            self.judge = GeminiJudge()
            self._owns_judge = True

    @staticmethod
    def _validate_string_list(value, field_name, turn_number=None):
        location = (
            f"Turn {turn_number} "
            if turn_number is not None
            else ""
        )

        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip()
            for item in value
        ):
            raise ValueError(
                f"{location}has invalid {field_name}."
            )

        return value

    def _evaluate_semantically(
        self,
        user_message,
        response,
        expected_facts,
        known_facts,
        long_context_facts,
    ):
        """Use GeminiJudge to evaluate semantic correctness."""

        prompt = f"""
You are evaluating the quality of a multi-turn AI conversation.

Evaluate the assistant's response using the information below.

USER MESSAGE:
{user_message}

ASSISTANT RESPONSE:
{response}

EXPECTED FACTS:
{json.dumps(expected_facts, ensure_ascii=False)}

KNOWN FACTS FROM EARLIER TURNS:
{json.dumps(known_facts, ensure_ascii=False)}

LONG-CONTEXT FACTS THAT MUST BE REMEMBERED:
{json.dumps(long_context_facts, ensure_ascii=False)}

Evaluate the following:

1. Did the assistant correctly answer using the expected facts?
2. Did the assistant forget any expected facts?
3. Did the assistant contradict any previously established facts?
4. Did the assistant forget any long-context facts?

Important:
- Evaluate meaning, not just exact keyword matching.
- Do not report unrelated information as a contradiction.
- Do not invent facts.
- If no facts are being tested, do not report them as forgotten.
- A contradiction means the response conflicts with an established fact.

Return ONLY valid JSON in this format:

{{
    "semantic_passed": true,
    "forgotten_facts": [],
    "contradictions": [],
    "long_context_forgotten_facts": [],
    "explanation": "Brief explanation"
}}
"""

        try:
            raw_result = self.judge.generate(prompt)

            cleaned = raw_result.strip()

            # Remove Markdown code fences if present.
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
                cleaned = cleaned.rsplit("```", 1)[0].strip()

            # Extract JSON from the response.
            start = cleaned.find("{")
            end = cleaned.rfind("}")

            if start == -1 or end == -1:
                raise ValueError(
                    "GeminiJudge did not return valid JSON."
                )

            result = json.loads(cleaned[start:end + 1])

            if not isinstance(result, dict):
                raise ValueError("Invalid semantic evaluation format.")

            forgotten = result.get("forgotten_facts", [])
            contradictions = result.get("contradictions", [])
            long_forgotten = result.get(
                "long_context_forgotten_facts", []
            )

            if not all(
                isinstance(items, list)
                and all(isinstance(item, str) for item in items)
                for items in (
                    forgotten,
                    contradictions,
                    long_forgotten,
                )
            ):
                raise ValueError(
                    "GeminiJudge returned invalid evaluation lists."
                )

            semantic_passed = result.get("semantic_passed")

            if not isinstance(semantic_passed, bool):
                raise ValueError(
                    "GeminiJudge returned an invalid semantic_passed value."
                )

            # Any forgotten fact or contradiction means failure.
            semantic_passed = (
                semantic_passed
                and not forgotten
                and not contradictions
            )

            return {
                "semantic_passed": semantic_passed,
                "forgotten_facts": forgotten,
                "contradictions": contradictions,
                "long_context_forgotten_facts": long_forgotten,
                "explanation": result.get("explanation", ""),
                "judge_error": None,
            }

        except Exception as error:
            return {
                "semantic_passed": None,
                "forgotten_facts": [],
                "contradictions": [],
                "long_context_forgotten_facts": [],
                "explanation": "",
                "judge_error": str(error),
            }

    def run_case(self, conversation_case):
        """Execute and evaluate one multi-turn conversation."""

        if not isinstance(conversation_case, dict):
            raise ValueError(
                "Conversation case must be a dictionary."
            )

        if not conversation_case.get("id"):
            raise ValueError(
                "Conversation case must have an id."
            )

        turns = conversation_case.get("turns")

        if not isinstance(turns, list) or not turns:
            raise ValueError(
                "Conversation case must contain turns."
            )

        # Start each test case with a clean conversation.
        clear_history = getattr(
            self.conversation_manager,
            "clear_history",
            None,
        )

        if callable(clear_history):
            clear_history()

        initial_facts = self._validate_string_list(
            conversation_case.get("known_facts", []),
            "known_facts",
        )

        # Track when each fact was introduced.
        known_facts = [
            {
                "fact": fact,
                "introduced_turn": 0,
            }
            for fact in initial_facts
        ]

        turn_results = []
        long_context_checked = 0

        for index, turn in enumerate(turns, start=1):

            if not isinstance(turn, dict):
                raise ValueError(
                    f"Turn {index} must be a dictionary."
                )

            user_message = turn.get("user_message")

            if (
                not isinstance(user_message, str)
                or not user_message.strip()
            ):
                raise ValueError(
                    f"Turn {index} has an invalid user_message."
                )

            expected_keywords = self._validate_string_list(
                turn.get("expected_keywords", []),
                "expected_keywords",
                index,
            )

            expected_facts = self._validate_string_list(
                turn.get("expected_facts", []),
                "expected_facts",
                index,
            )

            facts_to_remember = self._validate_string_list(
                turn.get("facts_to_remember", []),
                "facts_to_remember",
                index,
            )

            response = self.conversation_manager.send_message(
                user_message
            )

            if not isinstance(response, str):
                response = ""

            normalized_response = response.lower()

            # Keyword-based evaluation.
            matched_keywords = [
                keyword
                for keyword in expected_keywords
                if keyword.lower() in normalized_response
            ]

            missing_keywords = [
                keyword
                for keyword in expected_keywords
                if keyword.lower() not in normalized_response
            ]

            keyword_passed = not missing_keywords

            # Identify expected facts that were introduced at least
            # two turns before the current turn.
            known_fact_records = [
                item
                for item in known_facts
            ]

            known_fact_texts = {
                item["fact"]
                for item in known_fact_records
            }

            long_context_facts = [
                fact
                for fact in expected_facts
                if fact in known_fact_texts
                and any(
                    item["fact"] == fact
                    and index - item["introduced_turn"] >= 2
                    for item in known_fact_records
                )
            ]

            if self.judge is not None:
                long_context_checked += len(
                    long_context_facts
                )

                semantic_result = self._evaluate_semantically(
                    user_message=user_message,
                    response=response,
                    expected_facts=expected_facts,
                    known_facts=[
                        item["fact"]
                        for item in known_facts
                    ],
                    long_context_facts=long_context_facts,
                )
            else:
                semantic_result = None

            semantic_passed = (
                semantic_result["semantic_passed"]
                if semantic_result is not None
                else None
            )

            # A judge error does not automatically fail the turn.
            # It is reported separately for transparency.
            overall_passed = (
                keyword_passed
                and semantic_passed is not False
            )

            turn_results.append({
                "turn": index,
                "user_message": user_message,
                "assistant_response": response,
                "expected_keywords": expected_keywords,
                "matched_keywords": matched_keywords,
                "missing_keywords": missing_keywords,
                "keyword_passed": keyword_passed,
                "expected_facts": expected_facts,
                "semantic_evaluation": semantic_result,
                "passed": overall_passed,
            })

            # Store newly supplied facts after evaluating this turn.
            for fact in facts_to_remember:
                known_facts.append({
                    "fact": fact,
                    "introduced_turn": index,
                })

        total_turns = len(turn_results)

        passed_turns = sum(
            item["passed"]
            for item in turn_results
        )

        keyword_passed_turns = sum(
            item["keyword_passed"]
            for item in turn_results
        )

        semantic_results = [
            item["semantic_evaluation"]
            for item in turn_results
            if item["semantic_evaluation"] is not None
        ]

        semantic_checked = [
            item
            for item in semantic_results
            if item["semantic_passed"] is not None
        ]

        semantic_passed = sum(
            item["semantic_passed"]
            for item in semantic_checked
        )

        forgotten_facts = [
            fact
            for item in semantic_results
            for fact in item["forgotten_facts"]
        ]

        contradictions = [
            fact
            for item in semantic_results
            for fact in item["contradictions"]
        ]

        long_context_forgotten = [
            fact
            for item in semantic_results
            for fact in item["long_context_forgotten_facts"]
        ]

        return {
            "conversation_id": conversation_case["id"],
            "total_turns": total_turns,
            "passed_turns": passed_turns,
            "failed_turns": total_turns - passed_turns,

            "context_retention_score": round(
                passed_turns / total_turns * 100,
                2,
            ),

            "keyword_score": round(
                keyword_passed_turns / total_turns * 100,
                2,
            ),

            "semantic_score": (
                round(
                    semantic_passed / len(semantic_checked) * 100,
                    2,
                )
                if semantic_checked
                else None
            ),

            "forgotten_facts": forgotten_facts,
            "contradictions": contradictions,
            "long_context_forgotten_facts": long_context_forgotten,

            "long_context_facts_checked": long_context_checked,

            "long_context_retention_score": (
                round(
                    (
                        long_context_checked
                        - len(long_context_forgotten)
                    )
                    / long_context_checked * 100,
                    2,
                )
                if long_context_checked
                else None
            ),

            "semantic_evaluation_errors": sum(
                item["judge_error"] is not None
                for item in semantic_results
            ),

            "turn_results": turn_results,
        }

    def run_dataset(self, conversation_cases):
        """Evaluate multiple multi-turn conversation cases."""

        if (
            not isinstance(conversation_cases, list)
            or not conversation_cases
        ):
            raise ValueError(
                "Conversation dataset must be a non-empty list."
            )

        results = [
            self.run_case(case)
            for case in conversation_cases
        ]

        total_turns = sum(
            item["total_turns"]
            for item in results
        )

        passed_turns = sum(
            item["passed_turns"]
            for item in results
        )

        semantic_scores = [
            item["semantic_score"]
            for item in results
            if item["semantic_score"] is not None
        ]

        long_context_scores = [
            item["long_context_retention_score"]
            for item in results
            if item["long_context_retention_score"] is not None
        ]

        summary = {
            "total_conversations": len(results),
            "total_turns": total_turns,
            "passed_turns": passed_turns,
            "failed_turns": total_turns - passed_turns,

            "context_retention_score": round(
                passed_turns / total_turns * 100,
                2,
            ),

            "average_keyword_score": round(
                sum(item["keyword_score"] for item in results)
                / len(results),
                2,
            ),

            "average_semantic_score": (
                round(
                    sum(semantic_scores) / len(semantic_scores),
                    2,
                )
                if semantic_scores
                else None
            ),

            "average_long_context_score": (
                round(
                    sum(long_context_scores)
                    / len(long_context_scores),
                    2,
                )
                if long_context_scores
                else None
            ),

            "total_forgotten_facts": sum(
                len(item["forgotten_facts"])
                for item in results
            ),

            "total_contradictions": sum(
                len(item["contradictions"])
                for item in results
            ),

            "semantic_evaluation_errors": sum(
                item["semantic_evaluation_errors"]
                for item in results
            ),
        }

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "results": results,
        }

    @staticmethod
    def save_report(report):
        """Save the multi-turn evaluation report."""

        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = (
            output_dir / "multi_turn_evaluation.json"
        )

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        return output_file

    def close(self):
        """Close only clients owned by this evaluator."""

        if self._owns_manager:
            self.conversation_manager.close()

        if self._owns_judge and self.judge is not None:
            self.judge.close()
