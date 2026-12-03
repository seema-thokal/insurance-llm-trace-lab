"""Exercise interrupt, nested graph, and SQLite resume across graph instances."""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from review_flow import build_review_graph

claim = {
    "policy_type": "auto",
    "incident_type": "theft",
    "incident_description": "The car was stolen from a residential parking area overnight.",
    "claim_amount": 8000,
    "deductible": 500,
    "policy_active": True,
    "days_since_incident": 2,
}
note_calls = 0


def fake_note(state):
    global note_calls
    note_calls += 1
    return {"case_note": "Sample theft case note.", "steps": state["steps"] + ["Draft AI case note"]}


with tempfile.TemporaryDirectory() as folder:
    database = Path(folder) / "review.sqlite"
    config = {"configurable": {"thread_id": "approval-test"}}
    with closing(sqlite3.connect(database, check_same_thread=False)) as connection:
        graph = build_review_graph(SqliteSaver(connection), fake_note)
        paused = graph.invoke({"claim": claim, "steps": [], "start_trace_id": "start-test"}, config, durability="sync")
        assert paused.get("__interrupt__"), "Subgraph did not interrupt"
        snapshot = graph.get_state(config)
        assert snapshot.next == ("adjuster_review",), snapshot.next
        assert snapshot.values["review_packet"]["potential_payout"] == 7500
        assert note_calls == 1

    # Reopen the same SQLite file to simulate a server restart before approval.
    with closing(sqlite3.connect(database, check_same_thread=False)) as connection:
        graph = build_review_graph(SqliteSaver(connection), fake_note)
        assert graph.get_state(config).next == ("adjuster_review",)
        approved = graph.invoke(
            Command(resume={"decision": "approve", "comment": "Demo approval", "resume_trace_id": "resume-test"}),
            config,
            durability="sync",
        )
        assert approved["status"] == "approved", approved
        assert approved["payout_estimate"] == 7500
        assert approved["reviewer_comment"] == "Demo approval"
        assert not graph.get_state(config).next
        assert note_calls == 1, "The model note was regenerated during resume"

        decline_config = {"configurable": {"thread_id": "decline-test"}}
        graph.invoke({"claim": claim, "steps": [], "start_trace_id": "start-decline"}, decline_config, durability="sync")
        declined = graph.invoke(
            Command(resume={"decision": "decline", "comment": "Demo decline", "resume_trace_id": "resume-decline"}),
            decline_config,
            durability="sync",
        )
        assert declined["status"] == "declined", declined
        assert declined["payout_estimate"] == 0

print("SQLite checkpoint survived restart; subgraph interrupt/resume and both choices passed")
