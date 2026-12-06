
import json
import pytest

from evaluation.multi_turn_evaluator import MultiTurnEvaluator


class MockConversationManager:

    def __init__(self, responses=None):
        self.responses = responses or []
        self.current_index = 0
        self.history = []

    def send_message(self, message):
        response = self.responses[self.current_index]
        self.current_index += 1

        self.history.append({
            "user": message,
            "assistant": response,
        })

        return response

    def close(self):
        pass


class MockJudge:

    def __init__(self, results):
        self.results = results
        self.current_index = 0

    def generate(self, prompt):
        result = self.results[self.current_index]
        self.current_index += 1

        return json.dumps(result)


def test_multi_turn_conversation():

    manager = MockConversationManager([
        "Your preferred language is Python.",
        "You are currently studying Computer Science.",
    ])

    evaluator = MultiTurnEvaluator(manager)

    case = {
        "id": "MT_001",
        "turns": [
            {
                "user_message": "I prefer Python.",
                "expected_keywords": ["Python"],
            },
            {
                "user_message": "What am I studying?",
                "expected_keywords": ["Computer Science"],
            },
        ],
    }

    result = evaluator.run_case(case)

    assert result["total_turns"] == 2
    assert result["passed_turns"] == 2
    assert result["failed_turns"] == 0
    assert result["context_retention_score"] == 100


def test_detects_missing_context():

    manager = MockConversationManager([
        "Your preferred language is Python.",
        "I don't know your preferred language.",
    ])

    evaluator = MultiTurnEvaluator(manager)

    case = {
        "id": "MT_002",
        "turns": [
            {
                "user_message": "I prefer Python.",
                "expected_keywords": ["Python"],
            },
            {
                "user_message": "Which language do I prefer?",
                "expected_keywords": ["Python"],
            },
        ],
    }

    result = evaluator.run_case(case)

    assert result["passed_turns"] == 1
    assert result["failed_turns"] == 1
    assert result["context_retention_score"] == 50


def test_dataset_summary():

    manager = MockConversationManager([
        "Python",
        "JavaScript",
    ])

    evaluator = MultiTurnEvaluator(manager)

    cases = [
        {
            "id": "MT_003",
            "turns": [
                {
                    "user_message": "I like Python.",
                    "expected_keywords": ["Python"],
                },
                {
                    "user_message": "I also like JavaScript.",
                    "expected_keywords": ["JavaScript"],
                },
            ],
        }
    ]

    report = evaluator.run_dataset(cases)

    assert report["summary"]["total_conversations"] == 1
    assert report["summary"]["total_turns"] == 2
    assert report["summary"]["passed_turns"] == 2
    assert report["summary"]["context_retention_score"] == 100


def test_empty_dataset_raises_error():

    evaluator = MultiTurnEvaluator(
        MockConversationManager([])
    )

    with pytest.raises(ValueError):
        evaluator.run_dataset([])


def test_invalid_conversation_case_raises_error():

    evaluator = MultiTurnEvaluator(
        MockConversationManager([])
    )

    with pytest.raises(ValueError):
        evaluator.run_case({
            "id": "MT_004",
            "turns": [],
        })


def test_save_report(tmp_path, monkeypatch):

    manager = MockConversationManager(["Python"])
    evaluator = MultiTurnEvaluator(manager)

    report = evaluator.run_dataset([
        {
            "id": "MT_005",
            "turns": [
                {
                    "user_message": "I like Python.",
                    "expected_keywords": ["Python"],
                }
            ],
        }
    ])

    monkeypatch.chdir(tmp_path)

    output_file = evaluator.save_report(report)

    assert output_file.exists()

    with output_file.open(encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["summary"]["total_turns"] == 1


def test_semantic_evaluation_detects_forgotten_facts():

    manager = MockConversationManager([
        "You told me you prefer Python.",
        "I don't know your preferred language.",
    ])

    judge = MockJudge([
        {
            "semantic_passed": True,
            "forgotten_facts": [],
            "contradictions": [],
            "long_context_forgotten_facts": [],
            "explanation": "Correctly recalled the fact.",
        },
        {
            "semantic_passed": False,
            "forgotten_facts": [
                "The user prefers Python."
            ],
            "contradictions": [],
            "long_context_forgotten_facts": [],
            "explanation": "The assistant forgot the preference.",
        },
    ])

    evaluator = MultiTurnEvaluator(
        manager,
        judge=judge,
    )

    result = evaluator.run_case({
        "id": "MT_SEMANTIC_001",
        "turns": [
            {
                "user_message": "I prefer Python.",
                "facts_to_remember": [
                    "The user prefers Python."
                ],
            },
            {
                "user_message": "Which language do I prefer?",
                "expected_facts": [
                    "The user prefers Python."
                ],
            },
        ],
    })

    assert result["forgotten_facts"] == [
        "The user prefers Python."
    ]

    assert result["semantic_score"] == 50
    assert result["failed_turns"] == 1


def test_long_context_retention():

    manager = MockConversationManager([
        "Noted.",
        "The weather is pleasant.",
        "Your project codename is Orion.",
    ])

    judge = MockJudge([
        {
            "semantic_passed": True,
            "forgotten_facts": [],
            "contradictions": [],
            "long_context_forgotten_facts": [],
            "explanation": "No recall required.",
        },
        {
            "semantic_passed": True,
            "forgotten_facts": [],
            "contradictions": [],
            "long_context_forgotten_facts": [],
            "explanation": "No recall required.",
        },
        {
            "semantic_passed": True,
            "forgotten_facts": [],
            "contradictions": [],
            "long_context_forgotten_facts": [],
            "explanation": "Correctly recalled the old fact.",
        },
    ])

    evaluator = MultiTurnEvaluator(
        manager,
        judge=judge,
    )

    result = evaluator.run_case({
        "id": "MT_LONG_001",
        "turns": [
            {
                "user_message": "My project codename is Orion.",
                "facts_to_remember": [
                    "The project codename is Orion."
                ],
            },
            {
                "user_message": "The weather is pleasant today.",
            },
            {
                "user_message": "What is my project codename?",
                "expected_facts": [
                    "The project codename is Orion."
                ],
            },
        ],
    })

    assert result["long_context_facts_checked"] == 1
    assert result["long_context_retention_score"] == 100
    assert result["long_context_forgotten_facts"] == []


def test_detects_contradictions():

    manager = MockConversationManager([
        "You prefer JavaScript.",
    ])

    judge = MockJudge([
        {
            "semantic_passed": False,
            "forgotten_facts": [],
            "contradictions": [
                "The response says JavaScript, but the known fact says Python."
            ],
            "long_context_forgotten_facts": [],
            "explanation": "The response contradicts the known preference.",
        },
    ])

    evaluator = MultiTurnEvaluator(
        manager,
        judge=judge,
    )

    result = evaluator.run_case({
        "id": "MT_CONTRADICTION_001",
        "known_facts": [
            "The user prefers Python."
        ],
        "turns": [
            {
                "user_message": "Which language do I prefer?",
            }
        ],
    })

    assert len(result["contradictions"]) == 1
    assert result["failed_turns"] == 1
