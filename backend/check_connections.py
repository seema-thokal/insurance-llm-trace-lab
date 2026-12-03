"""Check LiteLLM model access and Langfuse connectivity."""

import os

import httpx
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

response = httpx.get(
    os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1").rstrip("/") + "/models",
    headers={"Authorization": f"Bearer {os.environ['LITELLM_API_KEY']}"},
    timeout=10,
)
response.raise_for_status()
models = [item.get("id") for item in response.json().get("data", [])]
for role, model in (("Application", os.getenv("APP_MODEL")), ("Judge", os.getenv("JUDGE_MODEL"))):
    print(f"{role} model {model} available:", model in models)
    if model not in models:
        raise SystemExit(f"Missing {role.lower()} model: {model}")
print("Langfuse authenticated:", get_client().auth_check())
