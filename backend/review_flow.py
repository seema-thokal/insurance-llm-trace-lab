"""Interruptible, checkpointed sample adjuster review for a theft claim."""

from __future__ import annotations

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


class ReviewState(TypedDict, total=False):
    claim: dict
    status: str
    reason: str
    payout_estimate: float
    case_note: str
    steps: list[str]
    review_packet: dict
    review_decision: str
    reviewer_comment: str
    start_trace_id: str
    resume_trace_id: str


def triage_theft(state: ReviewState) -> ReviewState:
    return {
        "status": "manual_review",
        "reason": "This high-value theft sample is awaiting an adjuster decision.",
        "payout_estimate": 0,
        "steps": ["Triage theft claim"],
    }


def prepare_packet(state: ReviewState) -> ReviewState:
    claim = state["claim"]
    return {
        "review_packet": {
            "question": "Approve or decline this sample theft claim?",
            "policy_type": claim["policy_type"],
            "incident_description": claim["incident_description"],
            "claim_amount": claim["claim_amount"],
            "deductible": claim["deductible"],
            "potential_payout": max(0, claim["claim_amount"] - claim["deductible"]),
            "case_note": state["case_note"],
        },
        "steps": state["steps"] + ["Prepare adjuster packet"],
    }


def await_adjuster(state: ReviewState) -> ReviewState:
    # This node is re-entered on resume; keep all work before interrupt idempotent.
    choice = interrupt(state["review_packet"])
    return {
        "review_decision": choice["decision"],
        "reviewer_comment": choice["comment"],
        "resume_trace_id": choice["resume_trace_id"],
        "steps": state["steps"] + ["Record adjuster decision"],
    }


def apply_adjuster_decision(state: ReviewState) -> ReviewState:
    approved = state["review_decision"] == "approve"
    claim = state["claim"]
    return {
        "status": "approved" if approved else "declined",
        "reason": (
            "The sample adjuster approved the reviewed theft claim."
            if approved else "The sample adjuster declined the reviewed theft claim."
        ),
        "payout_estimate": max(0, claim["claim_amount"] - claim["deductible"]) if approved else 0,
        "steps": state["steps"] + ["Apply adjuster decision"],
    }


def finalize_review(state: ReviewState) -> ReviewState:
    return {"steps": state["steps"] + ["Finalize reviewed claim"]}


def build_review_graph(checkpointer, note_writer: Callable[[ReviewState], ReviewState]):
    """Add the review subgraph as a parent node so LangGraph traces both levels."""
    subgraph_builder = StateGraph(ReviewState)
    subgraph_builder.add_node("await_adjuster", await_adjuster)
    subgraph_builder.add_node("apply_adjuster_decision", apply_adjuster_decision)
    subgraph_builder.add_edge(START, "await_adjuster")
    subgraph_builder.add_edge("await_adjuster", "apply_adjuster_decision")
    subgraph_builder.add_edge("apply_adjuster_decision", END)
    review_subgraph = subgraph_builder.compile()

    builder = StateGraph(ReviewState)
    builder.add_node("triage_theft", triage_theft)
    builder.add_node("draft_case_note", note_writer)
    builder.add_node("prepare_packet", prepare_packet)
    builder.add_node("adjuster_review", review_subgraph)
    builder.add_node("finalize_review", finalize_review)
    builder.add_edge(START, "triage_theft")
    builder.add_edge("triage_theft", "draft_case_note")
    builder.add_edge("draft_case_note", "prepare_packet")
    builder.add_edge("prepare_packet", "adjuster_review")
    builder.add_edge("adjuster_review", "finalize_review")
    builder.add_edge("finalize_review", END)
    return builder.compile(checkpointer=checkpointer)
