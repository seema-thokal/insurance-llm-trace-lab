"""Sample insurance claim workflow, using LiteLLM and Langfuse for trace testing."""

from __future__ import annotations

import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal, TypedDict
from uuid import UUID, uuid4

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from review_flow import build_review_graph

load_dotenv()

INCIDENTS = {
    "auto": {"collision", "theft"},
    "home": {"water_damage", "theft"},
    "health": {"medical_visit"},
}


class ClaimRequest(BaseModel):
    policy_type: Literal["auto", "home", "health"] = "auto"
    incident_type: Literal["collision", "theft", "water_damage", "medical_visit"] = "collision"
    incident_description: str = Field(
        default="A vehicle was hit in a parking lot; the rear bumper needs repair.",
        min_length=10,
        max_length=2000,
    )
    claim_amount: float = Field(default=2400, gt=0, le=100000)
    deductible: float = Field(default=500, ge=0, le=100000)
    policy_active: bool = True
    days_since_incident: int = Field(default=3, ge=0, le=365)


class ReviewDecision(BaseModel):
    decision: Literal["approve", "decline"]
    comment: str = Field(default="", max_length=500)


class ClaimState(TypedDict, total=False):
    claim: dict
    status: str
    reason: str
    risk_score: int
    payout_estimate: float
    case_note: str
    steps: list[str]


def validate_claim(state: ClaimState) -> ClaimState:
    claim = state["claim"]
    if claim["incident_type"] not in INCIDENTS[claim["policy_type"]]:
        return {
            "status": "declined",
            "reason": "The incident type does not match this sample policy.",
            "steps": ["Validate claim"],
        }
    return {"steps": ["Validate claim"]}


def check_policy(state: ClaimState) -> ClaimState:
    claim = state["claim"]
    if not claim["policy_active"]:
        return {
            "status": "declined",
            "reason": "The policy is inactive.",
            "steps": state["steps"] + ["Check policy"],
        }
    if claim["days_since_incident"] > 30:
        return {
            "status": "manual_review",
            "reason": "The incident was reported after the sample 30-day window.",
            "steps": state["steps"] + ["Check policy"],
        }
    return {"steps": state["steps"] + ["Check policy"]}


def score_risk(state: ClaimState) -> ClaimState:
    claim = state["claim"]
    score = int(claim["claim_amount"] > 5000)
    score += int(claim["claim_amount"] > 15000)
    score += int(claim["incident_type"] == "theft")
    return {"risk_score": score, "steps": state["steps"] + ["Score risk"]}


def decide(state: ClaimState) -> ClaimState:
    claim = state["claim"]
    status = state.get("status")
    reason = state.get("reason")
    payout = max(0, claim["claim_amount"] - claim["deductible"])
    if status is None:
        if payout == 0:
            status, reason = "declined", "The claim amount does not exceed the deductible."
        elif state["risk_score"] >= 2:
            status, reason = "manual_review", "The claim meets the sample manual review threshold."
        else:
            status, reason = "approved", "The claim passed the sample policy checks."
    return {
        "status": status,
        "reason": reason,
        "payout_estimate": payout if status == "approved" else 0,
        "steps": state["steps"] + ["Make decision"],
    }


def draft_case_note(state: ClaimState) -> ClaimState:
    """Generate a short case note; this model call appears as a Langfuse generation."""
    claim = state["claim"]
    model = ChatOpenAI(
        model=os.getenv("APP_MODEL", "qwen3:8b"),
        base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1"),
        api_key=os.environ["LITELLM_API_KEY"],
        temperature=0,
        timeout=180,
        max_retries=0,
    )
    messages = [
        SystemMessage(
            content="You write concise case notes for an insurance workflow demo. "
            "Use only the supplied facts. Write exactly two short sentences: first summarize "
            "the reported incident; then state the sample decision and repeat its supplied "
            "reason without expanding it. Do not infer policy coverage or exclusions, add "
            "reasons based on the amount or deductible, promise payment, or change the decision. "
            "This is a test case, not real claims advice."
        ),
        HumanMessage(
            content=(
                f"Policy: {claim['policy_type']}; incident: {claim['incident_type']}; "
                f"description: {claim['incident_description']}; amount: {claim['claim_amount']}; "
                f"deductible: {claim['deductible']}; active: {claim['policy_active']}; "
                f"days since incident: {claim['days_since_incident']}. "
                f"Sample decision: {state['status']}. Reason: {state['reason']}"
            )
        ),
    ]
    response = model.invoke(messages)
    content = response.content
    note = content if isinstance(content, str) else str(content)
    return {"case_note": note.strip(), "steps": state["steps"] + ["Draft AI case note"]}


def after_validation(state: ClaimState) -> str:
    return "decide" if state.get("status") else "check_policy"


def after_policy(state: ClaimState) -> str:
    return "decide" if state.get("status") else "score_risk"


builder = StateGraph(ClaimState)
builder.add_node("validate_claim", validate_claim)
builder.add_node("check_policy", check_policy)
builder.add_node("score_risk", score_risk)
builder.add_node("decide", decide)
builder.add_node("draft_case_note", draft_case_note)
builder.add_edge(START, "validate_claim")
builder.add_conditional_edges("validate_claim", after_validation, {"decide": "decide", "check_policy": "check_policy"})
builder.add_conditional_edges("check_policy", after_policy, {"decide": "decide", "score_risk": "score_risk"})
builder.add_edge("score_risk", "decide")
builder.add_edge("decide", "draft_case_note")
builder.add_edge("draft_case_note", END)
graph = builder.compile()

REVIEW_DB_PATH = Path(
    os.getenv("REVIEW_CHECKPOINT_DB", str(Path(__file__).resolve().parent / "data" / "review_checkpoints.sqlite"))
).resolve()


@asynccontextmanager
async def lifespan(application: FastAPI):
    REVIEW_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(REVIEW_DB_PATH, check_same_thread=False)
    application.state.review_graph = build_review_graph(SqliteSaver(connection), draft_case_note)
    application.state.review_lock = Lock()
    try:
        yield
    finally:
        connection.close()


app = FastAPI(title="Insurance Trace Lab API", version="1.1.0", lifespan=lifespan)


def trace_url(trace_id: str | None) -> str | None:
    project_id = os.getenv("LANGFUSE_PROJECT_ID")
    return (
        f"{os.getenv('LANGFUSE_BASE_URL', 'http://localhost:3000').rstrip('/')}/project/{project_id}/traces/{trace_id}"
        if trace_id and project_id else None
    )


def review_response(thread_id: str, snapshot) -> dict:
    values = snapshot.values
    if not values:
        raise HTTPException(status_code=404, detail="Review thread not found")
    phase = "awaiting_review" if snapshot.next else "completed"
    return {
        "thread_id": thread_id,
        "phase": phase,
        "claim": values["claim"],
        "status": values.get("status"),
        "reason": values.get("reason"),
        "payout_estimate": values.get("payout_estimate", 0),
        "case_note": values.get("case_note"),
        "steps": values.get("steps", []),
        "review_packet": values.get("review_packet"),
        "review_decision": values.get("review_decision"),
        "reviewer_comment": values.get("reviewer_comment"),
        "start_trace_url": trace_url(values.get("start_trace_id")),
        "resume_trace_url": trace_url(values.get("resume_trace_id")),
        "checkpointer": "SQLite",
    }


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": os.getenv("APP_MODEL", "qwen3:8b"),
        "model_provider": "LiteLLM",
        "model_configured": bool(os.getenv("LITELLM_BASE_URL") and os.getenv("LITELLM_API_KEY")),
        "langfuse_configured": bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")),
    }


@app.post("/api/claims/evaluate")
def evaluate_claim(claim: ClaimRequest) -> dict:
    """Run one graph and return its decision, model note, and trace location."""
    if not (os.getenv("LITELLM_BASE_URL") and os.getenv("LITELLM_API_KEY")):
        raise HTTPException(status_code=503, detail="LiteLLM endpoint or key is not configured")
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        raise HTTPException(status_code=503, detail="Langfuse keys are not configured")

    payload = claim.model_dump()
    langfuse = get_client()
    trace_id = None
    try:
        with langfuse.start_as_current_observation(
            name="insurance-claim-evaluation", as_type="agent", input=payload
        ) as root:
            with propagate_attributes(
                session_id=str(uuid4()),
                tags=["insurance-trace-lab", "langgraph", "litellm", os.getenv("APP_MODEL", "qwen3:8b")],
                metadata={"policy_type": claim.policy_type, "model": os.getenv("APP_MODEL", "qwen3:8b"), "provider": "LiteLLM"},
            ):
                trace_id = langfuse.get_current_trace_id()
                result = graph.invoke(
                    {"claim": payload, "steps": []},
                    config={"callbacks": [CallbackHandler()], "run_name": "insurance-claim-graph"},
                )
                response = {
                    "status": result["status"],
                    "reason": result["reason"],
                    "risk_score": result.get("risk_score"),
                    "payout_estimate": result["payout_estimate"],
                    "case_note": result["case_note"],
                    "model": os.getenv("APP_MODEL", "qwen3:8b"),
                    "provider": "LiteLLM",
                    "steps": result["steps"],
                    "trace_id": trace_id,
                    "trace_url": (
                        f"{os.getenv('LANGFUSE_BASE_URL', 'http://localhost:3000').rstrip('/')}"
                        f"/project/{os.getenv('LANGFUSE_PROJECT_ID')}/traces/{trace_id}"
                        if os.getenv("LANGFUSE_PROJECT_ID") else None
                    ),
                }
                root.update(output={key: value for key, value in response.items() if key not in {"trace_id", "trace_url"}})
        return response
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Claim workflow failed: {type(exc).__name__}: {exc}") from exc
    finally:
        langfuse.flush()


@app.post("/api/reviews/start")
def start_review(claim: ClaimRequest) -> dict:
    """Draft a high-value theft case and pause inside the adjuster subgraph."""
    if claim.incident_type != "theft" or claim.claim_amount < 5000 or not claim.policy_active:
        raise HTTPException(status_code=422, detail="Use an active theft claim of at least $5,000 for this sample review")
    if not (os.getenv("LITELLM_BASE_URL") and os.getenv("LITELLM_API_KEY")):
        raise HTTPException(status_code=503, detail="LiteLLM endpoint or key is not configured")
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        raise HTTPException(status_code=503, detail="Langfuse keys are not configured")

    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [CallbackHandler()], "run_name": "insurance-review-graph"}
    langfuse = get_client()
    try:
        with langfuse.start_as_current_observation(
            name="insurance-theft-review-start", as_type="agent", input=claim.model_dump()
        ) as root:
            with propagate_attributes(
                session_id=thread_id,
                tags=["insurance-trace-lab", "langgraph", "subgraph", "interrupt", "sqlite"],
                metadata={"flow": "theft-review", "model": os.getenv("APP_MODEL", "qwen3:8b")},
            ):
                start_trace_id = langfuse.get_current_trace_id()
                with app.state.review_lock:
                    app.state.review_graph.invoke(
                        {"claim": claim.model_dump(), "steps": [], "start_trace_id": start_trace_id},
                        config=config,
                        durability="sync",
                    )
                    snapshot = app.state.review_graph.get_state(config)
                response = review_response(thread_id, snapshot)
                root.update(output={"thread_id": thread_id, "phase": response["phase"], "status": response["status"]})
                return response
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Review workflow failed: {type(exc).__name__}: {exc}") from exc
    finally:
        langfuse.flush()


@app.get("/api/reviews/{thread_id}")
def get_review(thread_id: UUID) -> dict:
    """Read the latest SQLite checkpoint, including after a server restart."""
    config = {"configurable": {"thread_id": str(thread_id)}}
    with app.state.review_lock:
        snapshot = app.state.review_graph.get_state(config)
    return review_response(str(thread_id), snapshot)


@app.post("/api/reviews/{thread_id}/resume")
def resume_review(thread_id: UUID, decision: ReviewDecision) -> dict:
    """Resume the paused subgraph with a human sample decision."""
    config = {"configurable": {"thread_id": str(thread_id)}, "callbacks": [CallbackHandler()], "run_name": "insurance-review-graph"}
    langfuse = get_client()
    try:
        with langfuse.start_as_current_observation(
            name="insurance-theft-review-resume", as_type="agent",
            input={"thread_id": str(thread_id), "decision": decision.decision, "comment": decision.comment},
        ) as root:
            with propagate_attributes(
                session_id=str(thread_id),
                tags=["insurance-trace-lab", "langgraph", "subgraph", "resume", "sqlite"],
                metadata={"flow": "theft-review", "decision": decision.decision},
            ):
                resume_trace_id = langfuse.get_current_trace_id()
                with app.state.review_lock:
                    snapshot = app.state.review_graph.get_state(config)
                    if not snapshot.values:
                        raise HTTPException(status_code=404, detail="Review thread not found")
                    if not snapshot.next:
                        raise HTTPException(status_code=409, detail="This review is already complete")
                    app.state.review_graph.invoke(
                        Command(resume={
                            "decision": decision.decision,
                            "comment": decision.comment.strip(),
                            "resume_trace_id": resume_trace_id,
                        }),
                        config=config,
                        durability="sync",
                    )
                    finished = app.state.review_graph.get_state(config)
                response = review_response(str(thread_id), finished)
                root.update(output={"thread_id": str(thread_id), "phase": response["phase"], "status": response["status"]})
                return response
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Review resume failed: {type(exc).__name__}: {exc}") from exc
    finally:
        langfuse.flush()

