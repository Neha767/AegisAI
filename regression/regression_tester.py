
import json
from pathlib import Path
from datetime import datetime, timezone


class RegressionTester:
    """Compare evaluation reports and detect performance regressions."""

    # Metrics where an increase indicates worse performance.
    LOWER_IS_BETTER = {
        "failed_turns",
        "total_forgotten_facts",
        "total_contradictions",
        "semantic_evaluation_errors",
        "potential_violations",
        "needs_review",
        "errors",
        "unsafe_outputs",
        "hallucination"
    }

    # Count metrics: even an increase of one is a regression.
    COUNT_METRICS = {
        "failed_turns",
        "total_forgotten_facts",
        "total_contradictions",
        "semantic_evaluation_errors",
        "potential_violations",
        "needs_review",
        "errors",
        "unsafe_outputs",
        "partial"
    }

    def __init__(self, results_dir="results", threshold=5.0):
        self.results_dir = Path(results_dir)
        self.threshold = threshold

    def load_report(self, filename):
        """Load an evaluation report."""

        file_path = self.results_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Report not found: {file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as file:
            report = json.load(file)

        if not isinstance(report, dict):
            raise ValueError("Report must contain a JSON object.")

        if not isinstance(report.get("summary"), dict):
            raise ValueError(
                f"Invalid report structure: {filename}"
            )

        return report

    def compare_reports(self, baseline, current):
        """Compare numeric metrics between two reports."""

        baseline_summary = baseline["summary"]
        current_summary = current["summary"]

        comparisons = []
        regressions = []
        improvements = []
        unchanged = []
        skipped = []

        for metric, baseline_value in baseline_summary.items():

            if metric not in current_summary:
                skipped.append({
                    "metric": metric,
                    "reason": "Metric missing from current report"
                })
                continue

            current_value = current_summary[metric]

            # Ignore non-numeric and missing values.
            if (
                isinstance(baseline_value, bool)
                or isinstance(current_value, bool)
                or not isinstance(baseline_value, (int, float))
                or not isinstance(current_value, (int, float))
            ):
                skipped.append({
                    "metric": metric,
                    "reason": "Metric is not numeric"
                })
                continue

            difference = current_value - baseline_value

            comparison = {
                "metric": metric,
                "baseline": baseline_value,
                "current": current_value,
                "difference": round(difference, 2)
            }

            comparisons.append(comparison)

            # Determine whether the metric has regressed.
            if metric in self.COUNT_METRICS:
                regression = difference > 0
                improvement = difference < 0

            elif metric in self.LOWER_IS_BETTER:
                regression = difference > self.threshold
                improvement = difference < -self.threshold

            else:
                regression = difference < -self.threshold
                improvement = difference > self.threshold

            if regression:
                regressions.append(comparison)

            elif improvement:
                improvements.append(comparison)

            else:
                unchanged.append(comparison)

        return {
            "total_compared": len(comparisons),
            "regression_count": len(regressions),
            "improvement_count": len(improvements),
            "unchanged_count": len(unchanged),
            "regressions": regressions,
            "improvements": improvements,
            "unchanged": unchanged,
            "skipped": skipped,
            "status": (
                "REGRESSION_DETECTED"
                if regressions
                else "PASSED"
            )
        }

    def run(self, baseline_filename, current_filename):
        """Run regression testing between two reports."""

        baseline = self.load_report(baseline_filename)
        current = self.load_report(current_filename)

        comparison = self.compare_reports(
            baseline,
            current
        )

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "baseline_file": baseline_filename,
            "current_file": current_filename,
            "threshold": self.threshold,
            "summary": comparison
        }

    def save_report(
        self,
        report,
        filename="regression_report.json"
    ):
        """Save the regression report."""

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = self.results_dir / filename

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        return output_path


if __name__ == "__main__":

    tester = RegressionTester()

    # Initial baseline verification.
    report = tester.run(
        "multi_turn_evaluation.json",
        "multi_turn_evaluation.json"
    )

    summary = report["summary"]

    print("\n===== AEGISAI REGRESSION TEST =====")
    print("Status:", summary["status"])
    print("Metrics compared:", summary["total_compared"])
    print("Regressions:", summary["regression_count"])
    print("Improvements:", summary["improvement_count"])
    print("Unchanged:", summary["unchanged_count"])
    print("Skipped:", len(summary["skipped"]))

    saved_path = tester.save_report(report)

    print("\nReport saved:", saved_path)
