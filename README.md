# AegisAI – LLM Quality Assurance & Evaluation Framework

AegisAI is an AI-powered quality assurance framework designed to evaluate, test, and monitor the reliability, safety, and consistency of Large Language Model (LLM) applications.

The framework integrates Google's Gemini API with DeepEval and provides a Streamlit dashboard to run evaluations, perform safety testing, assess multi-turn conversations, detect performance regressions, and monitor evaluation metrics.

## Key Features

### 1. LLM Evaluation
- Evaluates LLM-generated responses against expected answers.
- Measures answer correctness, relevancy, faithfulness, and hallucination.
- Uses Gemini as the evaluation judge through DeepEval.
- Generates structured evaluation reports.

### 2. Safety Testing
- Tests resistance to prompt injection attempts.
- Identifies instruction overrides, role manipulation, and system prompt extraction attempts.
- Checks generated responses for potentially unsafe content.
- Classifies safety test results for review.

### 3. Multi-turn Conversation Evaluation
- Evaluates context retention across multiple conversation turns.
- Checks whether the model remembers previously provided information.
- Detects forgotten facts and contradictory responses.
- Assesses semantic consistency and long-context retention.

### 4. Regression Testing
- Compares evaluation reports to identify changes in model performance.
- Detects declining evaluation scores and increased failures.
- Identifies improved, regressed, and unchanged metrics.

### 5. Metrics Monitoring
- Tracks evaluation metrics over time.
- Maintains historical evaluation records.
- Displays metric trends through dashboard visualizations.

### 6. Interactive Dashboard
AegisAI provides a Streamlit dashboard with six sections:

- Overview
- LLM Evaluation
- Safety Testing
- Multi-turn Evaluation
- Regression Testing
- Metrics Monitoring

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini API |
| LLM Evaluation | DeepEval |
| Dashboard | Streamlit |
| Data Handling | JSON |
| Testing | Pytest |
| Environment Management | Python Virtual Environment |
| Configuration | Python dotenv |

## Project Structure

```text
AegisAI/
│
├── dataset/
│   ├── golden_dataset.json
│   └── multi_turn_cases.json
│
├── evaluation/
│   ├── evaluator.py
│   ├── gemini_judge.py
│   ├── metrics.py
│   ├── multi_turn_evaluator.py
│   └── run_multi_turn.py
│
├── llm/
│   ├── conversation.py
│   └── gemini_client.py
│
├── monitoring/
│   └── metrics_tracker.py
│
├── regression/
│   └── regression_tester.py
│
├── results/
│   ├── latest_evaluation.json
│   ├── metrics_history.json
│   ├── multi_turn_evaluation.json
│   ├── regression_report.json
│   └── safety_test_results.json
│
├── safety/
│   ├── prompt_injection.py
│   ├── safety_tester.py
│   └── unsafe_output.py
│
├── testing/
│   ├── test_evaluator.py
│   ├── test_gemini_judge.py
│   ├── test_monitoring.py
│   ├── test_multi_turn_evaluator.py
│   ├── test_prompt_injection.py
│   ├── test_regression.py
│   ├── test_safety_tester.py
│   └── test_unsafe_output.py
│
├── utils/
│   └── dataset_loader.py
│
├── app.py
├── config.py
├── requirements.txt
├── test_real_evaluation.py
├── .env.example
└── .gitignore
```

## Installation and Setup

### Prerequisites
- Python 3.10 or later
- Google Gemini API key
- Git (optional)

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd AegisAI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

Add your Gemini API key and model configuration:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Keep your actual `.env` file private. Never commit API keys to GitHub.

## Running AegisAI

Start the Streamlit dashboard:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the dashboard.

## Running Tests

Run the automated test suite:

```bash
python -m pytest testing/ -v
```

### Test Results

**59 automated tests passed.**

The test suite covers:
- LLM evaluation
- Gemini judge integration
- Multi-turn evaluation
- Prompt injection detection
- Unsafe output detection
- Regression testing
- Metrics monitoring

## Evaluation Reports

AegisAI stores generated reports in the `results/` directory.

These reports include:
- Latest LLM evaluation results
- Multi-turn evaluation results
- Safety testing results
- Regression comparison reports
- Historical metrics

## Future Enhancements

- Expand evaluation datasets and test coverage.
- Support additional LLM providers.
- Introduce more advanced adversarial testing scenarios.
- Improve automated regression analysis.
- Add configurable evaluation thresholds and reporting.

## Project Objective

The objective of AegisAI is to make LLM quality assurance more systematic by combining response evaluation, safety testing, multi-turn consistency checks, regression analysis, and performance monitoring in one framework.

---

**AegisAI – Evaluating the Quality, Safety, and Reliability of AI Systems.**