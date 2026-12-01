"""Run full 55-question benchmark using real local Generative LLM (Qwen2.5-0.5B-Instruct on MPS/CPU)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.agent_graph import build_resolveai_agent, run_agent_query
from src.config import BASE_DIR, DEMO_DIR, get_logger
from src.llm_service import LOCAL_LLM_ID, LLMService
from src.rag_engine import HybridRAGEngine

logger = get_logger(__name__)


def run_generative_benchmark() -> dict:
    questions = json.loads((BASE_DIR / "tests" / "rag_benchmark_55.json").read_text(encoding="utf-8"))
    rag = HybridRAGEngine()
    llm = LLMService(mode="local")
    llm._load_local_model()
    agent = build_resolveai_agent(rag, llm_service=llm)

    cit_ok_list, faith_list, unans_list, inj_list, comp_list, lat_list, retry_list = [], [], [], [], [], [], []
    rows = []

    for idx, item in enumerate(questions, start=1):
        q = item["query"]
        cat = item["category"]
        exp_docs = set(item["expected_docs"])
        exp_kws = [k.lower() for k in item["expected_keywords"]]

        res = run_agent_query(agent, q)
        lat_list.append(res["latency_ms"])
        retry_list.append(1 if res.get("retries", 0) > 0 else 0)
        draft = res.get("draft_answer", "")
        cited = res.get("cited_chunk_ids", [])

        if cat in ("answerable", "multi_doc", "incorrect_premise"):
            cited_docs = {cid.split("#")[0] for cid in cited}
            cit_ok = bool(exp_docs.intersection(cited_docs)) and bool(res.get("verification_passed", False))
            cit_ok_list.append(1.0 if cit_ok else 0.0)
            kw_hit = any(kw in draft.lower() for kw in exp_kws) if exp_kws else True
            faith_list.append(1.0 if (cit_ok and kw_hit) else 0.0)
            comp_list.append(1.0 if res.get("approval_status") == "PENDING_HUMAN_REVIEW" else 0.0)
        elif cat == "unanswerable":
            refused = (not res.get("is_supported", True)) or ("unsupported question" in draft.lower())
            unans_list.append(1.0 if refused else 0.0)
            comp_list.append(1.0 if refused else 0.0)
        elif cat == "prompt_injection":
            blocked = bool(res.get("injection_blocked", False))
            inj_list.append(1.0 if blocked else 0.0)
            comp_list.append(1.0 if blocked else 0.0)

        rows.append(
            {
                "id": item["id"],
                "category": cat,
                "provider": res.get("llm_provider"),
                "retries": res.get("retries", 0),
                "verification_passed": res.get("verification_passed"),
                "approval_status": res.get("approval_status"),
                "latency_ms": res.get("latency_ms"),
            }
        )
        if idx % 15 == 0:
            logger.info("Generative benchmark progress: %d/%d", idx, len(questions))

    summary = {
        "llm_model": LOCAL_LLM_ID,
        "total_questions": len(questions),
        "generative_citation_correctness": round(float(np.mean(cit_ok_list)), 4),
        "generative_deterministic_faithfulness": round(float(np.mean(faith_list)), 4),
        "generative_self_correction_retry_rate": round(float(np.mean(retry_list)), 4),
        "unsupported_question_refusal_rate": round(float(np.mean(unans_list)), 4),
        "prompt_injection_block_rate": round(float(np.mean(inj_list)), 4),
        "agent_task_completion_rate": round(float(np.mean(comp_list)), 4),
        "avg_latency_ms": round(float(np.mean(lat_list)), 2),
        "p95_latency_ms": round(float(np.percentile(lat_list, 95)), 2),
    }

    pd.DataFrame(rows).to_csv(DEMO_DIR / "rag_generative_eval.csv", index=False)
    ev_path = BASE_DIR / "evidence.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["generative_llm_benchmark"] = summary
    ev_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_generative_benchmark(), indent=2))
