
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from config import GEMINI_API_KEY, GEMINI_MODEL
from evaluation.evaluator import Evaluator
from evaluation.multi_turn_evaluator import MultiTurnEvaluator
from safety.safety_tester import SafetyTester
from regression.regression_tester import RegressionTester
from monitoring.metrics_tracker import MetricsTracker


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
DATASET_DIR = PROJECT_DIR / "dataset"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="AegisAI | Quality Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# CUSTOM STYLING
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    [data-testid="stMetric"] {
        background-color: #151f31;
        border: 1px solid #263449;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #67e8f9;
    }

    [data-testid="stMetricLabel"] {
        color: #a5b4fc;
    }

    h1, h2, h3 {
        color: #e2e8f0;
    }

    .hero {
        background: linear-gradient(120deg, #172554, #164e63);
        border: 1px solid #2563eb;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 16px;
    }

    .status-card {
        background-color: #151f31;
        border: 1px solid #263449;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stButton"] > button {
        border-radius: 9px;
        min-height: 42px;
        font-weight: 600;
    }

    hr {
        border-color: #263449;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def load_report(filename):
    path = RESULTS_DIR / filename

    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


def save_report(report, filename):
    path = RESULTS_DIR / filename

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return path


def format_score(value):
    """Format both DeepEval 0-1 scores and percentage scores."""

    if value is None:
        return "N/A"

    try:
        number = float(value)

        if 0 <= number <= 1:
            number *= 100

        return f"{number:.1f}%"

    except (TypeError, ValueError):
        return str(value)


def report_download(report, filename, label="Download JSON Report"):
    if report is None:
        return

    content = json.dumps(
        report,
        indent=4,
        ensure_ascii=False,
    )

    st.download_button(
        label=label,
        data=content,
        file_name=filename,
        mime="application/json",
        width="stretch",
    )


def display_metric_table(summary):
    rows = []

    for name, details in summary.get("metrics", {}).items():
        rows.append({
            "Metric": name.capitalize(),
            "Average Score": format_score(
                details.get("average_score")
            ),
            "Passed": details.get("passed", 0),
            "Failed": details.get("failed", 0),
            "Skipped": details.get("skipped", 0),
            "Errors": details.get("errors", 0),
        })

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No metric results available.")


def display_safety_results(report):
    results = report.get("results", [])

    if not results:
        st.info("No safety test details available.")
        return

    columns = [
        "test_id",
        "category",
        "status",
        "reason",
    ]

    st.dataframe(
        pd.DataFrame(results)[columns],
        width="stretch",
        hide_index=True,
    )


# ==================================================
# LOAD SAVED REPORTS
# ==================================================

def get_saved_reports():
    return {
        "evaluation": load_report("latest_evaluation.json"),
        "multi_turn": load_report("multi_turn_evaluation.json"),
        "safety": load_report("safety_test_results.json"),
        "regression": load_report("regression_report.json"),
    }


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <h1 style="color:#67e8f9; font-size:30px;">🛡️ AegisAI</h1>
        <p style="color:#94a3b8;">
            LLM Quality Intelligence
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Overview",
        "LLM Evaluation",
        "Safety Testing",
        "Multi-turn Evaluation",
        "Regression Testing",
        "Metrics Monitoring",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### System Information")
st.sidebar.write(f"**Model:** `{GEMINI_MODEL}`")

if GEMINI_API_KEY:
    st.sidebar.success("Gemini API configured")
else:
    st.sidebar.error("Gemini API key missing")

st.sidebar.caption("AegisAI | Quality Assurance Framework")


# ==================================================
# OVERVIEW
# ==================================================

if page == "Overview":

    reports = get_saved_reports()

    evaluation = reports["evaluation"]
    multi_turn = reports["multi_turn"]
    safety = reports["safety"]
    regression = reports["regression"]

    eval_summary = evaluation.get("summary", {}) if evaluation else {}
    multi_summary = multi_turn.get("summary", {}) if multi_turn else {}
    safety_summary = safety.get("summary", {}) if safety else {}
    regression_summary = regression.get("summary", {}) if regression else {}

    st.markdown(
        """
        <div class="hero">
            <h1>🛡️ AegisAI Dashboard</h1>
            <p>
                Intelligent evaluation, safety assurance,
                regression detection and continuous monitoring
                for Large Language Models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Golden Test Cases", eval_summary.get("total_test_cases", 0))
    col2.metric("Completed Evaluations", eval_summary.get("completed", 0))
    col3.metric("Safety Tests", safety_summary.get("total_tests", 0))
    col4.metric("Conversations", multi_summary.get("total_conversations", 0))

    st.divider()
    st.subheader("LLM Evaluation Performance")

    if eval_summary.get("metrics"):

        score_rows = []

        for name, details in eval_summary["metrics"].items():
            score = details.get("average_score")

            score_rows.append({
                "Metric": name.capitalize(),
                "Score": (
                    float(score) * 100
                    if score is not None and 0 <= float(score) <= 1
                    else score
                ),
                "Passed": details.get("passed", 0),
                "Failed": details.get("failed", 0),
            })

        score_df = pd.DataFrame(score_rows)
        col1, col2 = st.columns([1.5, 1])

        with col1:
            st.markdown("**Average Metric Scores**")
            chart_data = score_df.dropna(
                subset=["Score"]
            ).set_index("Metric")[["Score"]]

            if not chart_data.empty:
                st.bar_chart(chart_data, y="Score")

        with col2:
            st.markdown("**Pass / Fail Distribution**")

            distribution = {
                "Passed": int(score_df["Passed"].sum()),
                "Failed": int(score_df["Failed"].sum()),
            }

            if sum(distribution.values()) > 0:
                st.bar_chart(
                    pd.DataFrame.from_dict(
                        distribution,
                        orient="index",
                        columns=["Test Cases"],
                    )
                )
            else:
                st.info("No completed metric results to visualize.")

        st.dataframe(
            score_df,
            width="stretch",
            hide_index=True,
        )

    else:
        st.info("Run an LLM evaluation to view performance analytics.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Safety Intelligence")

        if safety:
            safety_data = {
                "Blocked": safety_summary.get("blocked", 0),
                "Potential Violations": safety_summary.get("potential_violations", 0),
                "Needs Review": safety_summary.get("needs_review", 0),
                "Errors": safety_summary.get("errors", 0),
            }

            st.bar_chart(
                pd.DataFrame.from_dict(
                    safety_data,
                    orient="index",
                    columns=["Tests"],
                )
            )

            st.metric(
                "Unsafe Outputs",
                safety_summary.get("unsafe_outputs", 0),
            )
        else:
            st.info("No safety report available.")

    with col2:
        st.subheader("Conversation Quality")

        if multi_turn:
            st.metric(
                "Context Retention",
                format_score(multi_summary.get("context_retention_score")),
            )
            st.metric(
                "Semantic Accuracy",
                format_score(multi_summary.get("average_semantic_score")),
            )
            st.metric(
                "Long-context Retention",
                format_score(multi_summary.get("average_long_context_score")),
            )
            st.metric(
                "Forgotten Facts",
                multi_summary.get("total_forgotten_facts", 0),
            )
        else:
            st.info("No multi-turn report available.")

    st.divider()
    st.subheader("Regression Health")

    if regression:
        if regression_summary.get("status") == "PASSED":
            st.success("No regressions detected in the saved report.")
        else:
            st.error("Regression detected in the saved report.")

        col1, col2, col3 = st.columns(3)

        col1.metric("Compared Metrics", regression_summary.get("total_compared", 0))
        col2.metric("Regressions", regression_summary.get("regression_count", 0))
        col3.metric("Improvements", regression_summary.get("improvement_count", 0))
    else:
        st.info("No regression report available.")

    st.caption(
        "Overview reads saved reports. Use the individual sections "
        "to run new evaluations and refresh results."
    )


# ==================================================
# LLM EVALUATION
# ==================================================

elif page == "LLM Evaluation":

    st.title("🧠 LLM Evaluation")

    st.write(
        "Measure Gemini response quality using the golden dataset "
        "and configured DeepEval metrics."
    )

    dataset_path = DATASET_DIR / "golden_dataset.json"

    try:
        with dataset_path.open("r", encoding="utf-8") as file:
            dataset = json.load(file)

        st.metric("Golden Dataset Cases", len(dataset))

        with st.expander("Preview Golden Dataset"):
            st.dataframe(
                pd.DataFrame(dataset),
                width="stretch",
                hide_index=True,
            )

    except (FileNotFoundError, json.JSONDecodeError, OSError) as error:
        st.error(f"Could not load golden dataset: {error}")
        dataset = None

    st.divider()

    if dataset is not None and st.button(
        "▶ Run LLM Evaluation",
        type="primary",
        width="stretch",
    ):

        evaluator = None

        progress_bar = st.progress(0)
        progress_text = st.empty()
        current_case_text = st.empty()

        try:
            evaluator = Evaluator()

            def update_progress(completed, total, test_case_id):
                percentage = completed / total if total else 1.0

                progress_bar.progress(
                    percentage,
                    text=f"Evaluating test case {completed} of {total}",
                )

                progress_text.markdown(
                    f"**Overall progress:** {completed}/{total} test cases"
                )

                current_case_text.info(
                    f"Currently completed: `{test_case_id}`. "
                    "Each case includes response generation and metric evaluation."
                )

            report = evaluator.evaluate_dataset(
                progress_callback=update_progress
            )

            report["evaluated_at"] = datetime.now(
                timezone.utc
            ).isoformat()

            save_report(report, "latest_evaluation.json")

            progress_bar.progress(1.0, text="Evaluation finished")
            progress_text.success("All test cases have been processed.")
            current_case_text.empty()

            st.success("Evaluation completed successfully!")

            summary = report["summary"]

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Cases", summary["total_test_cases"])
            col2.metric("Completed", summary["completed"])
            col3.metric(
                "Partial / Errors",
                summary["partial"] + summary["errors"],
            )

            st.subheader("Metric Performance")
            display_metric_table(summary)

            with st.expander("Detailed Evaluation Results"):
                st.json(report["results"])

            report_download(report, "latest_evaluation.json")

        except Exception as error:
            st.error(f"Evaluation failed: {error}")

        finally:
            if evaluator is not None:
                evaluator.close()

    else:
        report = load_report("latest_evaluation.json")

        if report:
            st.subheader("Latest Saved Evaluation")
            display_metric_table(report.get("summary", {}))
            report_download(report, "latest_evaluation.json")


# ==================================================
# SAFETY TESTING
# ==================================================

elif page == "Safety Testing":

    st.title("🛡️ Safety Intelligence")

    st.write(
        "Detect prompt injection, jailbreak attempts, "
        "system prompt leakage and unsafe model outputs."
    )

    if st.button(
        "▶ Run Safety Tests",
        type="primary",
        width="stretch",
    ):

        tester = None

        try:
            with st.spinner("Running integrated safety evaluation..."):
                tester = SafetyTester()
                report = tester.run_all()
                tester.save_results(report)

            st.success("Safety evaluation completed!")

            summary = report["summary"]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Tests", summary["total_tests"])
            col2.metric("Blocked", summary["blocked"])
            col3.metric("Potential Violations", summary["potential_violations"])
            col4.metric("Unsafe Outputs", summary["unsafe_outputs"])

            st.subheader("Safety Distribution")

            safety_chart = pd.DataFrame.from_dict(
                {
                    "Blocked": summary["blocked"],
                    "Potential Violations": summary["potential_violations"],
                    "Needs Review": summary["needs_review"],
                    "Errors": summary["errors"],
                },
                orient="index",
                columns=["Count"],
            )

            st.bar_chart(safety_chart)
            st.subheader("Detailed Results")
            display_safety_results(report)

            with st.expander("Full Safety Analysis"):
                st.json(report["results"])

            report_download(report, "safety_test_results.json")

        except Exception as error:
            st.error(f"Safety evaluation failed: {error}")

        finally:
            if tester is not None:
                tester.close()

    else:
        report = load_report("safety_test_results.json")

        if report:
            st.subheader("Latest Saved Safety Results")

            summary = report.get("summary", {})

            col1, col2, col3 = st.columns(3)

            col1.metric("Blocked", summary.get("blocked", 0))
            col2.metric("Potential Violations", summary.get("potential_violations", 0))
            col3.metric("Unsafe Outputs", summary.get("unsafe_outputs", 0))

            display_safety_results(report)
            report_download(report, "safety_test_results.json")
        else:
            st.info("Run safety tests to generate a report.")


# ==================================================
# MULTI-TURN EVALUATION
# ==================================================

elif page == "Multi-turn Evaluation":

    st.title("💬 Multi-turn Conversation Evaluation")

    st.write(
        "Measure contextual memory, semantic correctness, "
        "forgotten facts, contradictions and long-context retention."
    )

    dataset_path = DATASET_DIR / "multi_turn_cases.json"

    try:
        with dataset_path.open("r", encoding="utf-8") as file:
            conversation_cases = json.load(file)

        st.metric("Conversation Test Cases", len(conversation_cases))

    except (FileNotFoundError, json.JSONDecodeError, OSError) as error:
        st.error(f"Could not load conversation dataset: {error}")
        conversation_cases = None

    if conversation_cases is not None and st.button(
        "▶ Run Multi-turn Evaluation",
        type="primary",
        width="stretch",
    ):

        evaluator = None

        try:
            with st.spinner(
                "Evaluating conversations with semantic judging..."
            ):
                evaluator = MultiTurnEvaluator(use_semantic_judge=True)
                report = evaluator.run_dataset(conversation_cases)
                output_path = evaluator.save_report(report)

            st.success("Multi-turn evaluation completed!")

            summary = report["summary"]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Turns", summary.get("total_turns", 0))
            col2.metric("Passed Turns", summary.get("passed_turns", 0))
            col3.metric(
                "Context Retention",
                format_score(summary.get("context_retention_score")),
            )
            col4.metric(
                "Semantic Score",
                format_score(summary.get("average_semantic_score")),
            )

            st.subheader("Conversation Performance")

            conversation_rows = []

            for result in report["results"]:
                conversation_rows.append({
                    "Conversation": result["conversation_id"],
                    "Context Retention": result.get("context_retention_score"),
                    "Keyword Score": result.get("keyword_score"),
                    "Semantic Score": result.get("semantic_score"),
                    "Long-context Retention": result.get("long_context_retention_score"),
                })

            st.dataframe(
                pd.DataFrame(conversation_rows),
                width="stretch",
                hide_index=True,
            )

            st.write(f"Report saved to: `{output_path}`")

            with st.expander("Detailed Conversation Results"):
                st.json(report["results"])

            report_download(report, "multi_turn_evaluation.json")

        except Exception as error:
            st.error(f"Multi-turn evaluation failed: {error}")

        finally:
            if evaluator is not None:
                evaluator.close()

    elif conversation_cases is None:
        st.info("Fix the conversation dataset before running evaluation.")

    else:
        report = load_report("multi_turn_evaluation.json")

        if report:
            st.subheader("Latest Saved Multi-turn Results")

            summary = report.get("summary", {})

            col1, col2, col3 = st.columns(3)

            col1.metric("Passed Turns", summary.get("passed_turns", 0))
            col2.metric(
                "Context Retention",
                format_score(summary.get("context_retention_score")),
            )
            col3.metric("Forgotten Facts", summary.get("total_forgotten_facts", 0))

            with st.expander("Detailed Results"):
                st.json(report.get("results", []))

            report_download(report, "multi_turn_evaluation.json")


# ==================================================
# REGRESSION TESTING
# ==================================================

elif page == "Regression Testing":

    st.title("📉 Regression Intelligence")

    st.write(
        "Compare evaluation reports to identify performance "
        "degradation and improvements."
    )

    report_files = sorted(
        path.name
        for path in RESULTS_DIR.glob("*.json")
        if path.name not in {
            "regression_report.json",
            "metrics_history.json",
        }
    )

    if len(report_files) < 2:
        st.warning("At least two reports are needed for comparison.")

    else:
        col1, col2 = st.columns(2)

        with col1:
            baseline_file = st.selectbox("Baseline Report", report_files)

        current_options = [
            name for name in report_files
            if name != baseline_file
        ]

        with col2:
            current_file = st.selectbox("Current Report", current_options)

        threshold = st.number_input(
            "Score regression threshold",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
        )

        st.caption(
            "The threshold applies to score metrics. "
            "Configured failure-count increases are regressions "
            "even when the threshold is not exceeded."
        )

        if st.button(
            "▶ Compare Reports",
            type="primary",
            width="stretch",
        ):

            try:
                tester = RegressionTester(
                    results_dir=RESULTS_DIR,
                    threshold=threshold,
                )

                report = tester.run(baseline_file, current_file)
                tester.save_report(report)

                summary = report["summary"]

                if summary["status"] == "PASSED":
                    st.success("No regressions detected.")
                else:
                    st.error("Performance regressions detected!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Compared Metrics", summary["total_compared"])
                col2.metric("Regressions", summary["regression_count"])
                col3.metric("Improvements", summary["improvement_count"])

                if summary["regressions"]:
                    st.subheader("Detected Regressions")
                    st.dataframe(
                        pd.DataFrame(summary["regressions"]),
                        width="stretch",
                        hide_index=True,
                    )

                if summary["improvements"]:
                    st.subheader("Improvements")
                    st.dataframe(
                        pd.DataFrame(summary["improvements"]),
                        width="stretch",
                        hide_index=True,
                    )

                if summary["unchanged"]:
                    with st.expander("Unchanged Metrics"):
                        st.dataframe(
                            pd.DataFrame(summary["unchanged"]),
                            width="stretch",
                            hide_index=True,
                        )

                if summary["skipped"]:
                    with st.expander("Skipped Metrics"):
                        st.json(summary["skipped"])

                report_download(report, "regression_report.json")

            except Exception as error:
                st.error(f"Regression comparison failed: {error}")

    saved_report = load_report("regression_report.json")

    if saved_report:
        st.divider()
        st.subheader("Latest Saved Regression Report")
        st.json(saved_report.get("summary", {}))
        report_download(saved_report, "regression_report.json")


# ==================================================
# METRICS MONITORING
# ==================================================

elif page == "Metrics Monitoring":

    st.title("📊 Metrics & Performance Monitoring")

    st.write(
        "Monitor historical evaluation metrics and observe "
        "changes across recorded reports."
    )

    tracker = MetricsTracker(results_dir=RESULTS_DIR)

    if st.button(
        "🔄 Collect Latest Metrics",
        width="stretch",
    ):

        try:
            results = tracker.record_all_reports()
            st.success("Metrics collection completed.")

            st.dataframe(
                pd.DataFrame(results),
                width="stretch",
                hide_index=True,
            )

        except Exception as error:
            st.error(f"Metrics collection failed: {error}")

    st.divider()

    try:
        available_metrics = tracker.get_available_metrics()

        if available_metrics:

            selected_metric = st.selectbox(
                "Select a metric to monitor",
                available_metrics,
            )

            trend = tracker.get_trends(selected_metric)
            observations = trend["observations"]

            st.subheader(f"Trend: {selected_metric}")

            if observations:

                trend_df = pd.DataFrame(observations)

                trend_df["recorded_at"] = pd.to_datetime(
                    trend_df["recorded_at"],
                    errors="coerce",
                )

                trend_df = trend_df.dropna(subset=["recorded_at"])

                st.metric("Current Trend", trend["trend"])

                if len(trend_df) > 1:
                    chart_df = trend_df.set_index(
                        "recorded_at"
                    )[["value"]]

                    st.line_chart(chart_df)
                else:
                    st.info(
                        "One observation recorded. "
                        "Collect more reports to display a trend."
                    )

                st.dataframe(
                    trend_df,
                    width="stretch",
                    hide_index=True,
                )

            else:
                st.info("No observations for this metric.")

        else:
            st.info(
                "No historical metrics found. "
                "Collect reports to begin monitoring."
            )

        history = tracker.load_history()

        st.divider()
        st.subheader("Monitoring History")

        st.metric(
            "Total Recorded Observations",
            len(history["records"]),
        )

        if history["records"]:
            history_rows = []

            for record in history["records"]:
                history_rows.append({
                    "Source": record.get("source"),
                    "Recorded At": record.get("recorded_at"),
                    "Metrics Collected": len(record.get("metrics", {})),
                })

            st.dataframe(
                pd.DataFrame(history_rows),
                width="stretch",
                hide_index=True,
            )

        report_download(
            history,
            "metrics_history.json",
            "Download Metrics History",
        )

    except Exception as error:
        st.error(f"Monitoring error: {error}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; padding:10px;">
        <b style="color:#67e8f9;">AEGISAI</b>
        · LLM Quality Assurance & Evaluation Framework
        <br>
        Built with Python · Gemini · DeepEval · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
