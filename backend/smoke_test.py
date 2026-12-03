"""Run a sample claim through the running API and print the trace location."""

import httpx

base_url = "http://127.0.0.1:8001"
with httpx.Client(timeout=240) as client:
    health = client.get(f"{base_url}/api/health")
    print("Health:", health.status_code, health.json())
    result = client.post(f"{base_url}/api/claims/evaluate", json={})
    print("Claim status:", result.status_code)
    print("Claim result:", result.json())
    result.raise_for_status()
