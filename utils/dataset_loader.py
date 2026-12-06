
import json
from pathlib import Path


class DatasetLoader:
    """Loads and validates AegisAI golden datasets."""

    def __init__(self, dataset_path=None):
        # Locate the project root directory
        project_root = Path(__file__).resolve().parent.parent

        # Set the default golden dataset path
        if dataset_path is None:
            dataset_path = (
                project_root / "dataset" / "golden_dataset.json"
            )

        self.dataset_path = Path(dataset_path)

    def load_dataset(self):
        """Load test cases from the JSON file."""

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {self.dataset_path}"
            )

        try:
            with self.dataset_path.open(
                "r", encoding="utf-8"
            ) as file:
                dataset = json.load(file)

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in dataset: {error}"
            ) from error

        self.validate_dataset(dataset)

        return dataset

    def validate_dataset(self, dataset):
        """Validate the structure and required fields."""

        if not isinstance(dataset, list):
            raise ValueError("Dataset must be a JSON list.")

        if not dataset:
            raise ValueError("Dataset cannot be empty.")

        required_fields = {
            "id",
            "category",
            "question",
            "expected_answer"
        }

        seen_ids = set()

        for index, test_case in enumerate(dataset):

            if not isinstance(test_case, dict):
                raise ValueError(
                    f"Test case at index {index} must be an object."
                )

            missing_fields = required_fields - test_case.keys()

            if missing_fields:
                raise ValueError(
                    f"Test case at index {index} is missing fields: "
                    f"{', '.join(sorted(missing_fields))}"
                )

            for field in required_fields:
                value = test_case[field]

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Field '{field}' in test case at index "
                        f"{index} must be a non-empty string."
                    )

            if test_case["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate test case ID: {test_case['id']}"
                )

            seen_ids.add(test_case["id"])

        return True

    def get_test_case(self, test_id):
        """Retrieve a test case using its ID."""

        dataset = self.load_dataset()

        for test_case in dataset:
            if test_case["id"] == test_id:
                return test_case

        raise ValueError(
            f"Test case not found: {test_id}"
        )

    def get_categories(self):
        """Return all unique dataset categories."""

        dataset = self.load_dataset()

        return sorted({
            test_case["category"]
            for test_case in dataset
        })
