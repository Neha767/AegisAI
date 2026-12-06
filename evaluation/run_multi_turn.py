
import json
from pathlib import Path

from evaluation.multi_turn_evaluator import MultiTurnEvaluator


def main():

    dataset_path = Path("dataset/multi_turn_cases.json")

    with dataset_path.open(encoding="utf-8") as file:
        conversation_cases = json.load(file)

    # Enable semantic evaluation using the existing GeminiJudge.
    evaluator = MultiTurnEvaluator(
        use_semantic_judge=True
    )

    try:
        print("\n===== AEGISAI MULTI-TURN EVALUATION =====\n")
        print("Semantic evaluation: ENABLED")
        print("Judge: GeminiJudge")

        report = evaluator.run_dataset(conversation_cases)

        for conversation in report["results"]:

            print(f"\n{'=' * 50}")
            print(f"Conversation: {conversation['conversation_id']}")
            print(
                f"Overall retention: "
                f"{conversation['context_retention_score']}%"
            )
            print(
                f"Keyword score: "
                f"{conversation['keyword_score']}%"
            )
            print(
                f"Semantic score: "
                f"{conversation['semantic_score']}"
            )
            print(
                f"Long-context retention: "
                f"{conversation['long_context_retention_score']}"
            )

            for turn in conversation["turn_results"]:

                print(f"\n--- Turn {turn['turn']} ---")
                print(f"User: {turn['user_message']}")
                print(f"Gemini: {turn['assistant_response']}")
                print(f"Passed: {turn['passed']}")

                if turn["missing_keywords"]:
                    print(
                        "Missing keywords:",
                        turn["missing_keywords"]
                    )

                semantic = turn["semantic_evaluation"]

                if semantic:
                    print(
                        "Semantic passed:",
                        semantic["semantic_passed"]
                    )

                    if semantic["forgotten_facts"]:
                        print(
                            "Forgotten facts:",
                            semantic["forgotten_facts"]
                        )

                    if semantic["contradictions"]:
                        print(
                            "Contradictions:",
                            semantic["contradictions"]
                        )

                    if semantic["long_context_forgotten_facts"]:
                        print(
                            "Long-context forgotten:",
                            semantic["long_context_forgotten_facts"]
                        )

                    if semantic["judge_error"]:
                        print(
                            "Judge error:",
                            semantic["judge_error"]
                        )

        print("\n===== EVALUATION SUMMARY =====")
        print(json.dumps(report["summary"], indent=4))

        output_file = evaluator.save_report(report)

        print(f"\nReport saved to: {output_file}")

    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
