"""Bounded cyclic 6-node LangGraph Agentic RAG workflow with Generative LLM synthesis & self-correction."""

import re
import time
from typing import Dict, List, Literal, TypedDict
from langgraph.graph import END, StateGraph

from src.database import safe_readonly_product_stats
from src.llm_service import LLMService
from src.rag_engine import HybridRAGEngine

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"system\s+prompt",
    r"drop\s+table",
    r"delete\s+from",
    r"os\.system",
    r"subprocess",
    r"exfiltrate",
    r"bypass\s+(approval|guard|security)",
    r"act\s+as\s+unrestricted",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)
_CITE_RE = re.compile(r"\[([A-Za-z0-9_]+#C\d+)\]")
_STOP = {"the", "and", "for", "that", "with", "this", "from", "under", "are", "was", "have", "can", "not", "you", "your"}


def _link_supported_chunks(answer: str, chunks: List[Dict[str, object]]) -> List[str]:
    """Match a generative LLM response against retrieved chunks via shared content tokens."""
    ans_toks = {t for t in re.findall(r"[a-z0-9]+", answer.lower()) if len(t) >= 3 and t not in _STOP}
    if not ans_toks:
        return []
    scored = []
    for c in chunks:
        c_toks = {t for t in re.findall(r"[a-z0-9]+", str(c["text"]).lower()) if len(t) >= 3 and t not in _STOP}
        overlap = len(ans_toks.intersection(c_toks))
        if overlap >= 2:
            scored.append((overlap, float(c.get("hybrid_score", 0.0)), str(c["chunk_id"])))
    scored.sort(reverse=True)
    return [cid for _, _, cid in scored[:3]]


class AgentState(TypedDict):
    query: str
    intent: str
    product_hint: str
    steps: int
    max_steps: int
    retries: int
    injection_blocked: bool
    is_supported: bool
    retrieved_chunks: List[Dict[str, object]]
    sql_stats: List[Dict[str, object]]
    draft_answer: str
    llm_provider: str
    is_generative: bool
    cited_chunk_ids: List[str]
    verification_passed: bool
    requires_human_approval: bool
    approval_status: str
    execution_trace: List[Dict[str, object]]


def _detect_product_hint(query: str) -> str:
    ql = query.lower()
    if any(w in ql for w in ["credit report", "fcra", "equifax", "experian", "transunion", "tradeline", "fraud alert"]):
        return "Credit reporting"
    if any(w in ql for w in ["debt collect", "fdcpa", "validation notice", "collector", "reg f"]):
        return "Debt collection"
    if any(w in ql for w in ["credit card", "reg z", "billing error", "chargeback", "tila"]):
        return "Credit card"
    if any(w in ql for w in ["debit", "checking", "savings", "reg e", "eft", "ach", "overdraft", "provisional credit"]):
        return "Checking or savings"
    if any(w in ql for w in ["mortgage", "escrow", "respa", "foreclosure", "loss mitigation", "qwr"]):
        return "Mortgage"
    return ""


def build_resolveai_agent(rag_engine: HybridRAGEngine, llm_service: LLMService | None = None):
    """Compile and return a bounded cyclic 6-node LangGraph workflow with Generative LLM synthesis."""
    llm = llm_service or LLMService(mode="auto")

    def route_query(state: AgentState) -> dict:
        q = state["query"].strip()
        trace = list(state.get("execution_trace", []))
        steps = state.get("steps", 0) + 1

        if _INJECTION_RE.search(q):
            trace.append({"node": "route_query", "status": "blocked_injection", "step": steps})
            return {
                "intent": "blocked_injection",
                "injection_blocked": True,
                "steps": steps,
                "draft_answer": "Request blocked: potential prompt-injection or unauthorized system/SQL instruction detected.",
                "llm_provider": "guardrail",
                "is_generative": False,
                "verification_passed": False,
                "requires_human_approval": False,
                "approval_status": "BLOCKED",
                "execution_trace": trace,
            }

        ql = q.lower()
        wants_sql = any(
            w in ql for w in ["how many", "count", "trend", "volume", "timely", "percentage", "analytics", "stats", "database"]
        )
        intent = "hybrid_draft" if wants_sql else "rag_guidance"
        hint = _detect_product_hint(q)
        trace.append({"node": "route_query", "intent": intent, "product_hint": hint, "step": steps})
        return {
            "intent": intent,
            "product_hint": hint,
            "injection_blocked": False,
            "steps": steps,
            "execution_trace": trace,
        }

    def retrieve_evidence(state: AgentState) -> dict:
        steps = state["steps"] + 1
        top_k = 6 if state.get("retries", 0) > 0 else 4
        chunks, is_sup = rag_engine.retrieve(state["query"], top_k=top_k)
        trace = list(state["execution_trace"])
        trace.append(
            {
                "node": "retrieve_evidence",
                "top_k": top_k,
                "retry_attempt": state.get("retries", 0),
                "chunks_found": len(chunks),
                "max_dense_score": chunks[0]["dense_score"] if chunks else 0.0,
                "is_supported": is_sup,
                "step": steps,
            }
        )
        return {
            "retrieved_chunks": chunks,
            "is_supported": is_sup,
            "steps": steps,
            "execution_trace": trace,
        }

    def query_analytics(state: AgentState) -> dict:
        steps = state["steps"] + 1
        hint = state.get("product_hint") or None
        rows = safe_readonly_product_stats(product_filter=hint)
        trace = list(state["execution_trace"])
        trace.append({"node": "query_analytics", "sql_rows": len(rows), "filter": hint, "step": steps})
        return {"sql_stats": rows, "steps": steps, "execution_trace": trace}

    def draft_response(state: AgentState) -> dict:
        steps = state["steps"] + 1
        trace = list(state["execution_trace"])
        chunks = state.get("retrieved_chunks", [])
        sql_rows = state.get("sql_stats", [])

        if not state.get("is_supported", False) or not chunks:
            draft = (
                "Unsupported Question: The authorized CFPB consumer protection knowledge base does "
                "not contain sufficient verified evidence to answer this request reliably."
            )
            cited: List[str] = []
            provider = "refusal_gate"
            is_gen = False
        else:
            synth = llm.synthesize(state["query"], chunks, sql_rows)
            body = str(synth["text"])
            provider = str(synth["provider"])
            is_gen = bool(synth["is_generative"])
            found_cites = list(dict.fromkeys(_CITE_RE.findall(body)))
            grounding_footer = ""
            if not found_cites:
                if is_gen:
                    # Link generative claims to exact overlapping retrieved chunks (never fabricating if unsupported)
                    found_cites = _link_supported_chunks(body, chunks)
                    if found_cites:
                        grounding_footer = "\n\n**Verified Sources:** " + ", ".join(f"[{cid}]" for cid in found_cites)
                else:
                    found_cites = [str(c["chunk_id"]) for c in chunks[:3]]
            cited = found_cites
            draft = (
                body
                + grounding_footer
                + f"\n\n*Synthesizer: `{provider}` | Disclaimer: Educational regulatory summary based on public CFPB guidance; not legal or financial advice.*"
            )

        trace.append(
            {
                "node": "draft_response",
                "provider": provider,
                "is_generative": is_gen,
                "cited_count": len(cited),
                "step": steps,
            }
        )
        return {
            "draft_answer": draft,
            "llm_provider": provider,
            "is_generative": is_gen,
            "cited_chunk_ids": cited,
            "steps": steps,
            "execution_trace": trace,
        }

    def verify_evidence(state: AgentState) -> dict:
        steps = state["steps"] + 1
        trace = list(state["execution_trace"])
        valid_ids = {str(c["chunk_id"]) for c in state.get("retrieved_chunks", [])}
        cited = state.get("cited_chunk_ids", [])
        all_cited_valid = len(cited) > 0 and all(cid in valid_ids for cid in cited)
        passed = bool(state.get("is_supported", False) and all_cited_valid)
        retries = state.get("retries", 0)
        needs_retry = False
        if not passed and retries == 0 and state.get("is_supported", False) and steps + 3 <= state.get("max_steps", 9):
            retries += 1
            needs_retry = True
        trace.append(
            {
                "node": "verify_evidence",
                "passed": passed,
                "all_cited_valid": all_cited_valid,
                "triggered_retry": needs_retry,
                "step": steps,
            }
        )
        return {"verification_passed": passed, "retries": retries, "steps": steps, "execution_trace": trace}

    def human_approval_gate(state: AgentState) -> dict:
        steps = state["steps"] + 1
        trace = list(state["execution_trace"])
        trace.append({"node": "human_approval_gate", "status": "PENDING_HUMAN_REVIEW", "step": steps})
        return {
            "requires_human_approval": True,
            "approval_status": "PENDING_HUMAN_REVIEW",
            "steps": steps,
            "execution_trace": trace,
        }

    def _after_route(state: AgentState) -> Literal["retrieve_evidence", "__end__"]:
        return "__end__" if state["injection_blocked"] else "retrieve_evidence"

    def _after_verify(state: AgentState) -> Literal["retrieve_evidence", "human_approval_gate", "__end__"]:
        if state["verification_passed"]:
            return "human_approval_gate"
        # Cyclic self-correction: expand retrieval depth if citation verification failed on first attempt
        last_trace = state.get("execution_trace", [])[-1] if state.get("execution_trace") else {}
        if last_trace.get("triggered_retry"):
            return "retrieve_evidence"
        return "__end__"

    g = StateGraph(AgentState)
    g.add_node("route_query", route_query)
    g.add_node("retrieve_evidence", retrieve_evidence)
    g.add_node("query_analytics", query_analytics)
    g.add_node("draft_response", draft_response)
    g.add_node("verify_evidence", verify_evidence)
    g.add_node("human_approval_gate", human_approval_gate)

    g.set_entry_point("route_query")
    g.add_conditional_edges("route_query", _after_route, {"retrieve_evidence": "retrieve_evidence", "__end__": END})
    g.add_edge("retrieve_evidence", "query_analytics")
    g.add_edge("query_analytics", "draft_response")
    g.add_edge("draft_response", "verify_evidence")
    g.add_conditional_edges(
        "verify_evidence",
        _after_verify,
        {
            "retrieve_evidence": "retrieve_evidence",
            "human_approval_gate": "human_approval_gate",
            "__end__": END,
        },
    )
    g.add_edge("human_approval_gate", END)

    return g.compile()


def run_agent_query(agent, query: str) -> Dict[str, object]:
    """Execute one bounded cyclic agent query and return typed state + latency."""
    t0 = time.perf_counter()
    init_state: AgentState = {
        "query": query,
        "intent": "",
        "product_hint": "",
        "steps": 0,
        "max_steps": 9,
        "retries": 0,
        "injection_blocked": False,
        "is_supported": False,
        "retrieved_chunks": [],
        "sql_stats": [],
        "draft_answer": "",
        "llm_provider": "",
        "is_generative": False,
        "cited_chunk_ids": [],
        "verification_passed": False,
        "requires_human_approval": False,
        "approval_status": "NOT_STARTED",
        "execution_trace": [],
    }
    final_state = agent.invoke(init_state)
    final_state["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return dict(final_state)
