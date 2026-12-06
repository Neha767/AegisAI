
import json
from pathlib import Path
from datetime import datetime, timezone


class MetricsTracker:
    """Collect and monitor AegisAI evaluation metrics over time."""

    REPORT_FILES = [
        "latest_evaluation.json",
        "multi_turn_evaluation.json",
        "safety_test_results.json"
    ]

    def __init__(
        self,
        results_dir="results",
        history_file="metrics_history.json"
    ):
        self.results_dir = Path(results_dir)
        self.history_path = self.results_dir / history_file

    def load_json(self, file_path):
        """Load and validate a JSON file."""

        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("JSON report must contain an object.")

        return data

    def extract_metrics(self, summary, prefix=""):
        """Extract numeric metrics, including nested metrics."""

        metrics = {}

        for key, value in summary.items():
            metric_name = f"{prefix}.{key}" if prefix else key

            if isinstance(value, dict):
                metrics.update(
                    self.extract_metrics(value, metric_name)
                )

            elif (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                metrics[metric_name] = value

        return metrics

    def load_history(self):
        """Load previously collected metric records."""

        if not self.history_path.exists():
            return {"records": []}

        history = self.load_json(self.history_path)

        if not isinstance(history.get("records"), list):
            raise ValueError("Invalid metrics history structure.")

        return history

    def save_history(self, history):
        """Save metric history to JSON."""

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.history_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=4)

        return self.history_path

    def record_report(self, filename):
        """Extract metrics from one report and save them."""

        report_path = self.results_dir / filename
        report = self.load_json(report_path)

        summary = report.get("summary")

        if not isinstance(summary, dict):
            raise ValueError(
                f"Invalid summary in report: {filename}"
            )

        metrics = self.extract_metrics(summary)

        report_timestamp = (
            report.get("timestamp")
            or report.get("evaluated_at")
            or datetime.now(timezone.utc).isoformat()
        )

        history = self.load_history()

        # Avoid recording the same report twice.
        for record in history["records"]:
            if (
                record.get("source") == filename
                and record.get("source_timestamp") == report_timestamp
            ):
                return {
                    "status": "ALREADY_RECORDED",
                    "source": filename,
                    "metrics_count": len(metrics),
                    "history_file": str(self.history_path)
                }

        entry = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "source_timestamp": report_timestamp,
            "source": filename,
            "metrics": metrics
        }

        history["records"].append(entry)
        self.save_history(history)

        return {
            "status": "RECORDED",
            "source": filename,
            "metrics_count": len(metrics),
            "history_file": str(self.history_path)
        }

    def record_all_reports(self):
        """Collect metrics from all configured evaluation reports."""

        results = []

        for filename in self.REPORT_FILES:
            report_path = self.results_dir / filename

            if not report_path.exists():
                results.append({
                    "source": filename,
                    "status": "SKIPPED",
                    "reason": "Report not found"
                })
                continue

            results.append(self.record_report(filename))

        return results

    def get_trends(self, metric_name):
        """Get historical values and changes for a metric."""

        history = self.load_history()

        observations = []

        for record in history["records"]:
            metrics = record.get("metrics", {})

            if metric_name in metrics:
                observations.append({
                    "source": record["source"],
                    "recorded_at": record["recorded_at"],
                    "value": metrics[metric_name]
                })

        changes = []

        for index in range(1, len(observations)):
            previous = observations[index - 1]["value"]
            current = observations[index]["value"]

            changes.append({
                "from": previous,
                "to": current,
                "difference": round(current - previous, 2)
            })

        if not observations:
            trend = "NO_DATA"
        elif len(observations) == 1:
            trend = "INSUFFICIENT_DATA"
        elif changes[-1]["difference"] > 0:
            trend = "INCREASING"
        elif changes[-1]["difference"] < 0:
            trend = "DECREASING"
        else:
            trend = "STABLE"

        return {
            "metric": metric_name,
            "observations": observations,
            "changes": changes,
            "trend": trend
        }

    def get_available_metrics(self):
        """Return all unique metric names in history."""

        history = self.load_history()
        metric_names = set()

        for record in history["records"]:
            metric_names.update(
                record.get("metrics", {}).keys()
            )

        return sorted(metric_names)


if __name__ == "__main__":

    tracker = MetricsTracker()

    print("\n===== AEGISAI METRICS MONITORING =====")

    results = tracker.record_all_reports()

    for result in results:
        print(
            f"\n{result['source']}: "
            f"{result['status']}"
        )

        if "metrics_count" in result:
            print("Metrics collected:", result["metrics_count"])

        if "reason" in result:
            print("Reason:", result["reason"])

    print("\n===== AVAILABLE METRICS =====")

    for metric in tracker.get_available_metrics():
        print("-", metric)

    print("\nHistory saved:", tracker.history_path)
