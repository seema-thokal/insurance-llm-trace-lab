"""Small compatibility check for DeepEval's structured judge output."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
load_dotenv(Path(__file__).resolve().parents[1] / "backend" / ".env")

from deepeval.models import OpenAIModel  # noqa: E402


class JudgeProbe(BaseModel):
    pass_check: bool
    reason: str


model = OpenAIModel(
    model=os.environ["JUDGE_MODEL"],
    api_key=os.environ["LITELLM_API_KEY"],
    base_url=os.environ["LITELLM_BASE_URL"],
    temperature=0,
)
result = model.generate(
    "Return pass_check=true and reason='The sample claim matches the note.' as JSON.",
    schema=JudgeProbe,
)
response = result[0] if isinstance(result, tuple) else result
print("DeepEval judge structured response:", response.model_dump())
