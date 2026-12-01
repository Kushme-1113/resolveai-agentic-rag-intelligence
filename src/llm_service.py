"""Multi-provider Generative AI LLM integration for ResolveAI (External API + Local Qwen2.5-0.5B-Instruct)."""

import os
from typing import Dict, List, Tuple
import requests
import torch

from src.config import get_device, get_logger

logger = get_logger(__name__)
LOCAL_LLM_ID = os.getenv("RESOLVEAI_LOCAL_LLM", "Qwen/Qwen2.5-0.5B-Instruct")


class LLMService:
    """Grounded Generative AI synthesizer supporting OpenAI/Gemini HTTP APIs, local Qwen2.5-0.5B, and extractive fallback."""

    def __init__(self, mode: str = "auto") -> None:
        self.requested_mode = mode
        self._tok = None
        self._mdl = None
        self._device = get_device()

    def _local_weights_cached(self) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(LOCAL_LLM_ID, "config.json")
            return isinstance(cached, str)
        except Exception:
            return False

    def _load_local_model(self) -> None:
        if self._mdl is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading local Generative LLM %s on %s...", LOCAL_LLM_ID, self._device.type)
        self._tok = AutoTokenizer.from_pretrained(LOCAL_LLM_ID)
        dtype = torch.float16 if self._device.type in ("mps", "cuda") else torch.float32
        self._mdl = AutoModelForCausalLM.from_pretrained(LOCAL_LLM_ID, dtype=dtype).to(self._device)
        self._mdl.eval()

    def _build_prompt(
        self, query: str, chunks: List[Dict[str, object]], sql_stats: List[Dict[str, object]]
    ) -> Tuple[str, str]:
        ctx_lines = [f"[{c['chunk_id']}] ({c['title']}): {c['text']}" for c in chunks]
        sql_line = ""
        if sql_stats:
            parts = [
                f"{r.get('product_group', 'Unknown')}: {r.get('complaints', r.get('total_complaints', 0))} complaints ({r.get('timely_pct', r.get('timely_response_pct', 0))}% timely)"
                for r in sql_stats[:4]
            ]
            sql_line = "\nRead-Only DuckDB Analytics:\n" + "; ".join(parts)

        sys_msg = (
            "You are ResolveAI, a consumer financial compliance assistant. "
            "Answer strictly using the provided Regulatory Chunks and DuckDB Analytics. "
            "Every claim MUST end with an exact bracketed chunk ID copied verbatim from the chunks, e.g.: "
            "'Cardholder liability for unauthorized use is capped at $50 [DOC_REGZ_03#C4].' "
            "Never invent chunk IDs or numbers. Keep answers under 95 words."
        )
        user_msg = f"Verified Regulatory Chunks:\n" + "\n".join(ctx_lines) + sql_line + f"\n\nUser Question: {query}"
        return sys_msg, user_msg

    def _call_openai_compat(self, sys_msg: str, user_msg: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.1,
                "max_tokens": 180,
            },
            timeout=25,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_local_qwen(self, sys_msg: str, user_msg: str) -> str:
        self._load_local_model()
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        prompt = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._tok([prompt], return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._mdl.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self._tok.decode(gen, skip_special_tokens=True).strip()

    def synthesize(
        self,
        query: str,
        chunks: List[Dict[str, object]],
        sql_stats: List[Dict[str, object]],
        allow_local_download: bool = False,
    ) -> Dict[str, object]:
        """Generate citation-grounded answer using API LLM, local Qwen2.5-0.5B, or extractive fallback."""
        sys_msg, user_msg = self._build_prompt(query, chunks[:4], sql_stats)

        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        if api_key and self.requested_mode in ("auto", "api"):
            try:
                ans = self._call_openai_compat(sys_msg, user_msg)
                return {"text": ans, "provider": "external_api_llm", "is_generative": True}
            except Exception as exc:
                logger.warning("External LLM API failed (%s); falling back.", exc)

        if self.requested_mode in ("auto", "local") and (allow_local_download or self._local_weights_cached()):
            try:
                ans = self._call_local_qwen(sys_msg, user_msg)
                return {"text": ans, "provider": f"local_llm:{LOCAL_LLM_ID}", "is_generative": True}
            except Exception as exc:
                logger.warning("Local Generative LLM failed (%s); falling back.", exc)

        # Deterministic extractive retrieval-only synthesis (when no LLM weights cached / constrained cloud)
        ev_lines = [f"- {c['text']} [{c['chunk_id']}]" for c in chunks[:3]]
        sql_note = ""
        if sql_stats:
            summary_parts = [
                f"{r.get('product_group', 'Unknown')}: {r.get('complaints', r.get('total_complaints', 0))} complaints ({r.get('timely_pct', r.get('timely_response_pct', 0))}% timely)"
                for r in sql_stats[:3]
            ]
            sql_note = "\n\n**Read-Only DuckDB Complaint Analytics:** " + "; ".join(summary_parts)
        return {
            "text": "**Evidence-Grounded Regulatory Summary (Extractive Fallback):**\n" + "\n".join(ev_lines) + sql_note,
            "provider": "extractive_fallback",
            "is_generative": False,
        }
