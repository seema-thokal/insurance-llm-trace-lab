"""Score the latest claim notes with applicable built-in DeepEval metrics."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from run_evaluation import ROOT, THRESHOLD
from deepeval.metrics import (
    AnswerRelevancyMetric,
    HallucinationMetric,
    SummarizationMetric,
)
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase
from langfuse import get_client

RESULTS = ROOT / "evaluation" / "results"
METRIC_NAMES = ("hallucination", "summarization", "answer_relevancy")
GATING_METRIC_NAMES = ("hallucination", "answer_relevancy")
ASSESSMENT_QUESTIONS = [
    "Does the note describe the reported incident?",
    "Does the note state the sample decision status?",
    "Does the note state the supplied reason for the sample decision?",
]
def source_text(claim: dict, row: dict) -> str:
    """Provide the same trusted facts and decision that the case-note model saw."""
    return (
        f"Policy type: {claim['policy_type']}. Incident type: {claim['incident_type']}. "
        f"Reported incident: {claim['incident_description']} "
        f"Claim amount: {claim['claim_amount']}. Deductible: {claim['deductible']}. "
        f"Policy active: {claim['policy_active']}. Days since incident: {claim['days_since_incident']}. "
        f"Sample decision: {row['status']}. Supplied reason: {row['reason']} "
        f"Estimated payout: {row['payout_estimate']}."
    )


def metric_set(judge: OpenAIModel) -> dict:
    common = {"model": judge, "threshold": THRESHOLD, "async_mode": False, "include_reason": True}
    return {
        "hallucination": HallucinationMetric(**common),
        "summarization": SummarizationMetric(**common, assessment_questions=ASSESSMENT_QUESTIONS),
        "answer_relevancy": AnswerRelevancyMetric(**common),
    }


def write_reports(report: dict, stem: str) -> None:
    json_path = RESULTS / f"{stem}.json"
    md_path = RESULTS / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Built-in DeepEval metrics for insurance case notes",
        "",
        f"Source run: `{report['source_created_at']}`. App: `{report['application_model']}`; "
        f"judge: `{report['judge_model']}` via LiteLLM. Passing threshold: {THRESHOLD}.",
        "",
        f"Pass/fail gate: exact workflow checks, the source run's decision rubrics, "
        f"and {', '.join(GATING_METRIC_NAMES)}. Summarization is diagnostic because "
        "the local Gemma judge produced false negatives on correct short notes.",
        "",
        "| Scenario | Rules | Hallucination | Summarization (diagnostic) | Answer relevancy | Trace |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in report["scenarios"]:
        scores = row["metrics"]
        def show(name: str) -> str:
            value = scores.get(name, {}).get("score")
            return f"{value:.2f}" if isinstance(value, (float, int)) else "error"
        trace = f"[open]({row['trace_url']})" if row.get("trace_url") else "—"
        lines.append(
            f"| {row['name']} | {'pass' if row['rules_passed'] else 'FAIL'} | "
            f"{show('hallucination')} | {show('summarization')} | "
            f"{show('answer_relevancy')} | {trace} |"
        )
    lines += [
        "",
        "The full JSON includes judge reasons and errors. Scores are also attached to each Langfuse trace.",
        f"Overall passing gate: {'pass' if report.get('gates_passed') else 'FAIL'}.",
        "These are DeepEval's built-in metrics; the workflow rule checks are deterministic.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="Evaluate one named scenario for a quick compatibility check")
    args = parser.parse_args()
    source = json.loads((RESULTS / "latest.json").read_text(encoding="utf-8"))
    scenarios = {item["name"]: item for item in json.loads((ROOT / "evaluation" / "scenarios.json").read_text(encoding="utf-8"))}
    if source["application_model"] != os.environ["APP_MODEL"] or source["judge_model"] != os.environ["JUDGE_MODEL"]:
        raise RuntimeError("The latest run uses different model IDs; rerun run_evaluation.py first")
    selected = [row for row in source["scenarios"] if args.scenario is None or row["name"] == args.scenario]
    if not selected:
        parser.error(f"Scenario not found: {args.scenario}")

    judge = OpenAIModel(
        model=os.environ["JUDGE_MODEL"],
        api_key=os.environ["LITELLM_API_KEY"],
        base_url=os.environ["LITELLM_BASE_URL"],
        temperature=0,
    )
    langfuse = get_client()
    if not langfuse.auth_check():
        raise RuntimeError("Langfuse authentication failed")
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source_created_at": source["created_at"],
        "application_model": source["application_model"],
        "judge_model": source["judge_model"],
        "threshold": THRESHOLD,
        "gating_metrics": list(GATING_METRIC_NAMES),
        "diagnostic_metrics": [name for name in METRIC_NAMES if name not in GATING_METRIC_NAMES],
        "scenarios": [],
    }
    stem = f"builtins_{args.scenario}" if args.scenario else "builtins_latest"
    for source_row in selected:
        name = source_row["name"]
        print(f"Evaluating built-in metrics for {name}...", flush=True)
        row = {
            "name": name,
            "rules_passed": source_row.get("rules_passed", False),
            "source_decision_metrics_passed": all(
                metric.get("passed") for metric in source_row.get("metrics", {}).values()
            ) and len(source_row.get("metrics", {})) == 2,
            "trace_id": source_row.get("trace_id"),
            "trace_url": source_row.get("trace_url"),
            "case_note": source_row.get("case_note"),
            "metrics": {},
        }
        report["scenarios"].append(row)
        if not row["case_note"]:
            row["error"] = "Source run has no case note"
            write_reports(report, stem)
            continue
        facts = source_text(scenarios[name]["claim"], source_row)
        summary_source = (
            f"Reported incident: {scenarios[name]['claim']['incident_description']} "
            f"Sample decision: {source_row['status']}. Supplied reason: {source_row['reason']}"
        )
        summary_case = LLMTestCase(input=summary_source, actual_output=row["case_note"], context=[facts])
        task_case = LLMTestCase(
            input=f"Write a concise insurance case note from these facts and the sample decision. {facts}",
            actual_output=row["case_note"],
        )
        for metric_name, metric in metric_set(judge).items():
            test_case = task_case if metric_name == "answer_relevancy" else summary_case
            try:
                metric.measure(test_case)
                score = float(metric.score)
                reason = str(metric.reason or "")
                row["metrics"][metric_name] = {
                    "score": score,
                    "passed": score >= THRESHOLD,
                    "gate": metric_name in GATING_METRIC_NAMES,
                    "reason": reason,
                }
                if row["trace_id"]:
                    langfuse.create_score(
                        trace_id=row["trace_id"],
                        name=f"eval_builtin_{metric_name}",
                        value=score,
                        data_type="NUMERIC",
                        comment=reason[:1000],
                        metadata={"scenario": name, "suite": "insurance-deepeval-builtins-v1"},
                    )
            except Exception as exc:
                row["metrics"][metric_name] = {"error": f"{type(exc).__name__}: {exc}"}
            langfuse.flush()
            write_reports(report, stem)
            print(f"  {metric_name}: {row['metrics'][metric_name].get('score', 'error')}", flush=True)

    passed = all(
        row["rules_passed"]
        and row["source_decision_metrics_passed"]
        and len(row["metrics"]) == len(METRIC_NAMES)
        and all(row["metrics"].get(name, {}).get("passed") for name in GATING_METRIC_NAMES)
        for row in report["scenarios"]
    )
    report["gates_passed"] = passed
    write_reports(report, stem)
    print(f"Built-in DeepEval run {'passed' if passed else 'has failures'}: {len(report['scenarios'])} scenario(s).")
    print(f"Report: {RESULTS / f'{stem}.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
