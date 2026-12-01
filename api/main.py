"""FastAPI inference and bounded Agentic RAG service for ResolveAI."""

import json
from typing import Optional
from fastapi import FastAPI, HTTPException
import joblib
from pydantic import BaseModel, Field

from src.agent_graph import build_resolveai_agent, run_agent_query
from src.config import BASE_DIR, DEMO_DIR, MODELS_DIR
from src.rag_engine import HybridRAGEngine

app = FastAPI(
    title="ResolveAI Agentic RAG & Complaint Intelligence API",
    version="1.0.0",
    description="Educational CFPB complaint classifier and bounded LangGraph RAG assistant.",
)

_CACHE = {}


def _get_agent():
    if "agent" not in _CACHE:
        rag = HybridRAGEngine()
        _CACHE["rag"] = rag
        _CACHE["agent"] = build_resolveai_agent(rag)
    return _CACHE["agent"]


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)


class AgentQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    human_approved_notify: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "resolveai"}


@app.get("/analytics/summary")
def analytics_summary() -> dict:
    ev_path = BASE_DIR / "evidence.json"
    if not ev_path.exists():
        raise HTTPException(status_code=404, detail="evidence.json not found")
    return json.loads(ev_path.read_text(encoding="utf-8"))


@app.post("/classify")
def classify_complaint(req: ClassifyRequest) -> dict:
    clf_path = MODELS_DIR / "tfidf_logreg_classifier.joblib"
    if not clf_path.exists():
        raise HTTPException(status_code=503, detail="Classifier artifact not found")
    bundle = joblib.load(clf_path)
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba([req.text])[0]
    classes = bundle["classes"]
    idx = int(probs.argmax())
    return {
        "predicted_product_group": classes[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    }


@app.post("/agent/ask")
def ask_agent(req: AgentQueryRequest) -> dict:
    agent = _get_agent()
    res = run_agent_query(agent, req.query)
    return {
        "query": res["query"],
        "intent": res["intent"],
        "llm_provider": res.get("llm_provider", "auto"),
        "is_generative": res.get("is_generative", False),
        "retries": res.get("retries", 0),
        "injection_blocked": res["injection_blocked"],
        "is_supported": res["is_supported"],
        "verification_passed": res["verification_passed"],
        "requires_human_approval": res["requires_human_approval"],
        "approval_status": "APPROVED_BY_CALLER" if req.human_approved_notify and res["verification_passed"] else res["approval_status"],
        "cited_chunk_ids": res["cited_chunk_ids"],
        "draft_answer": res["draft_answer"],
        "execution_trace": res["execution_trace"],
        "latency_ms": res["latency_ms"],
    }
