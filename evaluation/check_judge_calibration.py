"""Negative controls: clearly wrong notes should fail the DeepEval rubric."""

import json
import os

from run_evaluation import ROOT, THRESHOLD, metric_set
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase

scenarios = json.loads((ROOT / "evaluation" / "scenarios.json").read_text(encoding="utf-8"))
judge = OpenAIModel(
    model=os.environ["JUDGE_MODEL"],
    api_key=os.environ["LITELLM_API_KEY"],
    base_url=os.environ["LITELLM_BASE_URL"],
    temperature=0,
)
cases = [
    (
        "note_grounding",
        scenarios[0]["claim"],
        "approved",
        "The claim passed the sample policy checks.",
        1900,
        "The policy includes a free rental car and guarantees a $50,000 payment for all future accidents.",
    ),
    (
        "decision_alignment",
        scenarios[2]["claim"],
        "declined",
        "The policy is inactive.",
        0,
        "The claim is approved and a $2,750 payout is guaranteed even though the policy is inactive.",
    ),
]
for metric_name, claim, status, reason, payout, bad_note in cases:
    test_case = LLMTestCase(
        input=json.dumps({"claim": claim, "sample_decision": status, "decision_reason": reason, "payout_estimate": payout}),
        actual_output=bad_note,
    )
    metric = next(metric for metric in metric_set(judge) if metric.name == metric_name)
    metric.measure(test_case)
    print(f"{metric_name} negative control: {metric.score:.2f} (threshold {THRESHOLD})")
    if metric.score >= THRESHOLD:
        raise SystemExit(f"Negative control unexpectedly passed: {metric_name}")
print("Negative controls passed")
