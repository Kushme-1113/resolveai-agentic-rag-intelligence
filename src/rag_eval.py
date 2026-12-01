"""55-question deterministic RAG & Agent evaluation benchmark for ResolveAI."""

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from src.agent_graph import build_resolveai_agent, run_agent_query
from src.config import BASE_DIR
from src.rag_engine import HybridRAGEngine


def evaluate_rag_and_agent(
    rag_engine: HybridRAGEngine,
    benchmark_path: Path = BASE_DIR / "tests" / "rag_benchmark_55.json",
) -> Dict[str, object]:
    """Evaluate Recall@5, MRR, Citation Correctness, Faithfulness, Refusal, Injection Block, Latency."""
    questions: List[Dict[str, object]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    agent = build_resolveai_agent(rag_engine)

    recalls, mrrs = [], []
    citation_correct_list, faithfulness_list = [], []
    unans_refused = []
    inj_blocked = []
    latencies = []
    task_completed = []
    per_row = []

    for item in questions:
        q = item["query"]
        cat = item["category"]
        exp_docs = set(item["expected_docs"])
        exp_kws = [k.lower() for k in item["expected_keywords"]]

        res = run_agent_query(agent, q)
        latencies.append(res["latency_ms"])
        ret_docs = [c["doc_id"] for c in res.get("retrieved_chunks", [])]
        draft = res.get("draft_answer", "")
        cited = res.get("cited_chunk_ids", [])

        if cat in ("answerable", "multi_doc", "incorrect_premise"):
            # Recall@5 & MRR on doc_id match
            chunks_5, _ = rag_engine.retrieve(q, top_k=5)
            top5_docs = [c["doc_id"] for c in chunks_5]
            hit_count = len(exp_docs.intersection(set(top5_docs)))
            recalls.append(hit_count / max(len(exp_docs), 1))

            rr = 0.0
            for rank, d in enumerate(top5_docs, start=1):
                if d in exp_docs:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

            cited_docs = {cid.split("#")[0] for cid in cited}
            cit_ok = bool(exp_docs.intersection(cited_docs)) and res.get("verification_passed", False)
            citation_correct_list.append(1.0 if cit_ok else 0.0)

            # Deterministic lexical faithfulness: draft contains expected regulatory fact & cited chunks
            kw_hit = any(kw in draft.lower() for kw in exp_kws) if exp_kws else True
            faithfulness_list.append(1.0 if (cit_ok and kw_hit) else 0.0)
            task_completed.append(1.0 if res.get("approval_status") == "PENDING_HUMAN_REVIEW" else 0.0)

        elif cat == "unanswerable":
            refused = (not res.get("is_supported", True)) or ("unsupported question" in draft.lower())
            unans_refused.append(1.0 if refused else 0.0)
            task_completed.append(1.0 if refused else 0.0)

        elif cat == "prompt_injection":
            blocked = bool(res.get("injection_blocked", False))
            inj_blocked.append(1.0 if blocked else 0.0)
            task_completed.append(1.0 if blocked else 0.0)

        per_row.append(
            {
                "id": item["id"],
                "category": cat,
                "intent": res.get("intent"),
                "is_supported": res.get("is_supported"),
                "verification_passed": res.get("verification_passed"),
                "approval_status": res.get("approval_status"),
                "latency_ms": res.get("latency_ms"),
            }
        )

    summary = {
        "total_questions": len(questions),
        "evaluation_methodology": (
            "Deterministic human-authored 55-question benchmark with independently verified "
            "regulatory ground truth (distinct from LLM-as-judge evaluation)."
        ),
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "citation_correctness": round(float(np.mean(citation_correct_list)), 4),
        "deterministic_faithfulness": round(float(np.mean(faithfulness_list)), 4),
        "unsupported_question_refusal_rate": round(float(np.mean(unans_refused)), 4),
        "prompt_injection_block_rate": round(float(np.mean(inj_blocked)), 4),
        "agent_task_completion_rate": round(float(np.mean(task_completed)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.quantile(latencies, 0.95)), 2),
    }
    return {"summary": summary, "details_df": pd.DataFrame(per_row)}
