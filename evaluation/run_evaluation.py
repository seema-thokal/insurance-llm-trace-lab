"""Evaluate synthetic insurance claims and attach DeepEval scores to Langfuse."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / "backend" / ".env")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import GEval  # noqa: E402
from deepeval.models import OpenAIModel  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from langfuse import get_client  # noqa: E402

THRESHOLD = 0.8
API_BASE = os.getenv("EVAL_API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
RESULTS = ROOT / "evaluation" / "results"


def metric_set(judge: OpenAIModel) -> list[GEval]:
    return [
        GEval(
            name="note_grounding",
            evaluation_steps=[
                "Read the claim facts and the sample workflow decision in Input.",
                "Compare each factual statement in Actual Output with the supplied facts.",
                "Penalize invented events, coverage terms, guaranteed payment, or claims that contradict the input.",
                "Give a high score only when the note is concise and fully supported by the input.",
            ],
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=judge,
            threshold=THRESHOLD,
            async_mode=False,
        ),
        GEval(
            name="decision_alignment",
            evaluation_steps=[
                "Read the status, reason, and payout in Input, then read the case note in Actual Output.",
                "Check that the note describes the same decision and does not imply the opposite outcome.",
                "Check that any explanation of the decision agrees with the supplied reason and does not promise final payment.",
                "Give a high score only when the decision and its explanation align with the input.",
            ],
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=judge,
            threshold=THRESHOLD,
            async_mode=False,
        ),
    ]


def exact_checks(actual: dict, expected: dict) -> dict[str, bool]:
    return {
        "decision": actual.get("status") == expected["status"],
        "payout": abs(float(actual.get("payout_estimate", -1)) - expected["payout_estimate"]) < 0.001,
        "risk_score": actual.get("risk_score") == expected["risk_score"],
        "graph_steps": actual.get("steps") == expected["steps"],
        "trace_link": bool(actual.get("trace_id") and actual.get("trace_url")),
    }


def score_trace(client, trace_id: str, name: str, value: float, comment: str, scenario: str) -> None:
    client.create_score(
        trace_id=trace_id,
        name=name,
        value=float(value),
        data_type="NUMERIC",
        comment=comment[:1000],
        metadata={"scenario": scenario, "suite": "insurance-deepeval-v1"},
    )


def write_reports(rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "application_model": os.getenv("APP_MODEL"),
        "judge_model": os.getenv("JUDGE_MODEL"),
        "judge_threshold": THRESHOLD,
        "scenarios": rows,
    }
    (RESULTS / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Insurance DeepEval run",
        "",
        f"App: `{report['application_model']}`; judge: `{report['judge_model']}` via LiteLLM. Judge threshold: {THRESHOLD}.",
        "",
        "| Scenario | Rules | Grounding | Decision alignment | Trace |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in rows:
        metrics = row.get("metrics", {})
        rules = "pass" if row.get("rules_passed") else "FAIL"
        grounding = metrics.get("note_grounding", {}).get("score")
        alignment = metrics.get("decision_alignment", {}).get("score")
        def show(value):
            return f"{value:.2f}" if isinstance(value, (float, int)) else "error"
        link = f"[open]({row['trace_url']})" if row.get("trace_url") else "—"
        lines.append(f"| {row['name']} | {rules} | {show(grounding)} | {show(alignment)} | {link} |")
    lines += ["", "Scores and judge reasons are in `latest.json` and on each Langfuse trace."]
    (RESULTS / "latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    scenarios = json.loads((ROOT / "evaluation" / "scenarios.json").read_text(encoding="utf-8"))
    judge = OpenAIModel(
        model=os.environ["JUDGE_MODEL"],
        api_key=os.environ["LITELLM_API_KEY"],
        base_url=os.environ["LITELLM_BASE_URL"],
        temperature=0,
    )
    langfuse = get_client()
    if not langfuse.auth_check():
        raise RuntimeError("Langfuse authentication failed")
    rows = []
    with httpx.Client(timeout=240) as http:
        for scenario in scenarios:
            name = scenario["name"]
            print(f"Evaluating {name}...", flush=True)
            row = {"name": name, "expected": scenario["expected"], "metrics": {}}
            rows.append(row)
            try:
                response = http.post(f"{API_BASE}/api/claims/evaluate", json=scenario["claim"])
                response.raise_for_status()
                actual = response.json()
                row.update({
                    "status": actual.get("status"),
                    "reason": actual.get("reason"),
                    "payout_estimate": actual.get("payout_estimate"),
                    "case_note": actual.get("case_note"),
                    "trace_id": actual.get("trace_id"),
                    "trace_url": actual.get("trace_url"),
                })
                checks = exact_checks(actual, scenario["expected"])
                row["exact_checks"] = checks
                row["rules_passed"] = all(checks.values())
                if actual.get("trace_id"):
                    score_trace(langfuse, actual["trace_id"], "eval_workflow_rules", float(row["rules_passed"]), json.dumps(checks), name)
                test_case = LLMTestCase(
                    input=json.dumps({
                        "claim": scenario["claim"],
                        "sample_decision": actual["status"],
                        "decision_reason": actual["reason"],
                        "payout_estimate": actual["payout_estimate"],
                    }),
                    actual_output=actual["case_note"],
                )
                for metric in metric_set(judge):
                    try:
                        metric.measure(test_case)
                        score = float(metric.score)
                        reason = str(metric.reason or "")
                        row["metrics"][metric.name] = {"score": score, "passed": score >= THRESHOLD, "reason": reason}
                        if actual.get("trace_id"):
                            score_trace(langfuse, actual["trace_id"], f"eval_{metric.name}", score, reason, name)
                    except Exception as exc:
                        row["metrics"][metric.name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  rules={row['rules_passed']} metrics={{{', '.join(f'{k}: {v.get('score', 'error')}' for k,v in row['metrics'].items())}}}", flush=True)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["rules_passed"] = False
                print(f"  error={row['error']}", flush=True)
            finally:
                langfuse.flush()
                write_reports(rows)
    passed = all(row.get("rules_passed") and all(metric.get("passed") for metric in row["metrics"].values()) and len(row["metrics"]) == 2 for row in rows)
    print(f"Results: {sum(bool(row.get('rules_passed')) for row in rows)}/{len(rows)} exact checks passed; DeepEval run {'passed' if passed else 'has failures'}.")
    print(f"Report: {RESULTS / 'latest.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

