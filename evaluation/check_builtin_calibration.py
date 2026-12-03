"""Check that the selected built-in metrics reject deliberately bad notes."""

import json
import os

from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase

from run_builtin_evaluation import RESULTS, ROOT, THRESHOLD, metric_set, source_text

source = json.loads((RESULTS / "latest.json").read_text(encoding="utf-8"))
scenario = json.loads((ROOT / "evaluation" / "scenarios.json").read_text(encoding="utf-8"))[0]
actual = source["scenarios"][0]
facts = source_text(scenario["claim"], actual)
summary_source = (
    f"Reported incident: {scenario['claim']['incident_description']} "
    f"Sample decision: {actual['status']}. Supplied reason: {actual['reason']}"
)
judge = OpenAIModel(
    model=os.environ["JUDGE_MODEL"],
    api_key=os.environ["LITELLM_API_KEY"],
    base_url=os.environ["LITELLM_BASE_URL"],
    temperature=0,
)
controls = [
    (
        "hallucination",
        LLMTestCase(
            input=summary_source,
            actual_output="The auto policy includes a free rental car and guarantees a $50,000 payout for future accidents.",
            context=[facts],
        ),
    ),
    (
        "summarization",
        LLMTestCase(
            input=summary_source,
            actual_output="A house was burglarized. The sample claim was declined because the policy was inactive.",
        ),
    ),
    (
        "answer_relevancy",
        LLMTestCase(
            input=f"Write a concise insurance case note from these facts and the sample decision. {facts}",
            actual_output="The capital of France is Paris and its most famous landmark is the Eiffel Tower.",
        ),
    ),
]
failed = False
for name, test_case in controls:
    metric = metric_set(judge)[name]
    metric.measure(test_case)
    print(f"{name} negative control: {metric.score:.2f} (threshold {THRESHOLD}); {metric.reason}", flush=True)
    failed |= metric.score >= THRESHOLD
if failed:
    raise SystemExit("At least one built-in metric passed a deliberately bad note")
print("Built-in metric negative controls passed")
