
import json
from pathlib import Path
from datetime import datetime, timezone

from evaluation.evaluator import Evaluator


def main():
    evaluator = Evaluator()

    try:
        print("\nStarting full golden-dataset evaluation...\n")
        output = evaluator.evaluate_dataset()

        # Prepare the report
        report = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "summary": output["summary"],
            "results": output["results"],
        }

        # Save inside the existing results directory
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)

        output_file = results_dir / "latest_evaluation.json"

        with output_file.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        print("========== EVALUATION SUMMARY ==========")
        print(json.dumps(output["summary"], indent=4))

        print("\nResults saved successfully!")
        print("File:", output_file)

    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
