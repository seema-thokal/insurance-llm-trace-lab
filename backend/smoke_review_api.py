"""Exercise the running review API and verify its SQLite-backed pause/resume."""

import httpx

claim = {
    "policy_type": "auto",
    "incident_type": "theft",
    "incident_description": "The vehicle was stolen overnight from a residential parking area.",
    "claim_amount": 8000,
    "deductible": 500,
    "policy_active": True,
    "days_since_incident": 2,
}

with httpx.Client(base_url="http://127.0.0.1:8001", timeout=240) as client:
    started = client.post("/api/reviews/start", json=claim)
    started.raise_for_status()
    paused = started.json()
    assert paused["phase"] == "awaiting_review", paused
    assert paused["review_packet"]["potential_payout"] == 7500
    assert paused["start_trace_url"]
    thread_id = paused["thread_id"]
    print(f"Paused thread: {thread_id}", flush=True)

    restored = client.get(f"/api/reviews/{thread_id}")
    restored.raise_for_status()
    assert restored.json()["phase"] == "awaiting_review"

    resumed = client.post(
        f"/api/reviews/{thread_id}/resume",
        json={"decision": "approve", "comment": "Synthetic approval for trace testing"},
    )
    resumed.raise_for_status()
    completed = resumed.json()
    assert completed["phase"] == "completed", completed
    assert completed["status"] == "approved"
    assert completed["payout_estimate"] == 7500
    assert completed["resume_trace_url"]

    duplicate = client.post(f"/api/reviews/{thread_id}/resume", json={"decision": "decline"})
    assert duplicate.status_code == 409, duplicate.text
    print(f"Start trace: {completed['start_trace_url']}")
    print(f"Resume trace: {completed['resume_trace_url']}")
    print("Review API pause, restore, resume, and duplicate protection passed")
