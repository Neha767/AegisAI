
from deepeval.test_case import LLMTestCase

from evaluation.gemini_judge import GeminiJudge
from evaluation.metrics import create_metrics
from llm.gemini_client import GeminiClient
from utils.dataset_loader import DatasetLoader


class Evaluator:
    """Coordinates dataset loading, LLM generation and evaluation."""

    def __init__(
        self,
        dataset_loader=None,
        gemini_client=None,
        metrics=None,
    ):
        self.dataset_loader = dataset_loader or DatasetLoader()

        self.gemini_client = gemini_client or GeminiClient()
        self._owns_client = gemini_client is None

        if metrics is None:
            judge = GeminiJudge(gemini_client=self.gemini_client)
            self.metrics = create_metrics(judge)
        else:
            self.metrics = metrics

    @staticmethod
    def _normalize_context(context):
        """Convert supporting context into a list of strings."""

        if context is None:
            return []

        if isinstance(context, str):
            return [context.strip()] if context.strip() else []

        if isinstance(context, list):
            return [
                item.strip()
                for item in context
                if isinstance(item, str) and item.strip()
            ]

        raise ValueError(
            "Context must be a string, a list of strings, or None."
        )

    def evaluate_test_case(self, test_case):
        """Generate and evaluate one test case."""

        test_id = test_case["id"]
        question = test_case["question"]
        expected_answer = test_case["expected_answer"]

        result = {
            "test_case_id": test_id,
            "category": test_case["category"],
            "question": question,
            "expected_answer": expected_answer,
            "actual_output": None,
            "metrics": {},
            "status": "pending",
        }

        try:
            actual_output = self.gemini_client.generate_response(question)
            result["actual_output"] = actual_output

        except Exception as error:
            result["status"] = "error"
            result["error"] = str(error)
            return result

        try:
            context = self._normalize_context(
                test_case.get("context")
            )

        except ValueError as error:
            result["status"] = "error"
            result["error"] = str(error)
            return result

        deepeval_case = LLMTestCase(
            input=question,
            actual_output=actual_output,
            expected_output=expected_answer,
            context=context if context else None,
            retrieval_context=context if context else None,
        )

        for metric_name, metric in self.metrics.items():

            if (
                metric_name in {"faithfulness", "hallucination"}
                and not context
            ):
                result["metrics"][metric_name] = {
                    "status": "skipped",
                    "score": None,
                    "success": None,
                    "reason": "Supporting context not provided.",
                }
                continue

            try:
                metric.measure(deepeval_case)

                result["metrics"][metric_name] = {
                    "status": "completed",
                    "score": metric.score,
                    "success": metric.success,
                    "reason": getattr(metric, "reason", None),
                }

            except Exception as error:
                result["metrics"][metric_name] = {
                    "status": "error",
                    "score": None,
                    "success": None,
                    "reason": str(error),
                }

        metric_statuses = [
            item["status"]
            for item in result["metrics"].values()
        ]

        if "error" in metric_statuses or "skipped" in metric_statuses:
            result["status"] = "partial"
        else:
            result["status"] = "completed"

        return result

    def evaluate_dataset(self, progress_callback=None):
        """
        Evaluate the complete golden dataset.

        Optional callback:
            progress_callback(completed, total, test_case_id)
        """

        dataset = self.dataset_loader.load_dataset()
        results = []
        total = len(dataset)

        for index, test_case in enumerate(dataset, start=1):
            result = self.evaluate_test_case(test_case)
            results.append(result)

            if progress_callback is not None:
                progress_callback(
                    index,
                    total,
                    test_case["id"],
                )

        return {
            "summary": self._generate_summary(results),
            "results": results,
        }

    @staticmethod
    def _generate_summary(results):
        """Generate aggregate evaluation statistics."""

        summary = {
            "total_test_cases": len(results),
            "completed": 0,
            "partial": 0,
            "errors": 0,
            "metrics": {},
        }

        for result in results:

            if result["status"] == "completed":
                summary["completed"] += 1
            elif result["status"] == "partial":
                summary["partial"] += 1
            elif result["status"] == "error":
                summary["errors"] += 1

            for metric_name, metric_result in result["metrics"].items():

                metric_summary = summary["metrics"].setdefault(
                    metric_name,
                    {
                        "scores": [],
                        "passed": 0,
                        "failed": 0,
                        "skipped": 0,
                        "errors": 0,
                    },
                )

                if metric_result["status"] == "skipped":
                    metric_summary["skipped"] += 1

                elif metric_result["status"] == "error":
                    metric_summary["errors"] += 1

                else:
                    score = metric_result["score"]

                    if score is not None:
                        metric_summary["scores"].append(score)

                    if metric_result["success"] is True:
                        metric_summary["passed"] += 1
                    elif metric_result["success"] is False:
                        metric_summary["failed"] += 1

        for metric_summary in summary["metrics"].values():
            scores = metric_summary["scores"]

            metric_summary["average_score"] = (
                sum(scores) / len(scores) if scores else None
            )

            del metric_summary["scores"]

        return summary

    def close(self):
        """Close the Gemini client if this evaluator owns it."""

        if self._owns_client:
            self.gemini_client.close()
