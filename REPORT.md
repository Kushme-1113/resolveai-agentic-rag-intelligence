# Technical & Evaluation Report — ResolveAI

## 1. Temporal NLP Complaint Classification (`n = 1,500` Holdout)
We avoided uniform random train/test splitting and evaluated models on a future chronological cutoff (`>= 2023-10-19`):
- **Fine-Tuned `all-MiniLM-L6-v2` (3 epochs on MPS):** `82.27%` accuracy, `0.8223` Macro F1 (`3,507.87 ms` batch test inference).
- **TF-IDF (1–2 n-grams, 20k vocab) + Logistic Regression:** `82.00%` accuracy, `0.8196` Macro F1 (`116.76 ms` CPU batch inference — **30× faster** inference latency at nearly parity F1!).
- **TF-IDF + LinearSVC:** `81.87%` accuracy, `0.8172` Macro F1 (`116.42 ms`).
- **Key Error Mode:** `Debt collection` (`F1 = 0.7112`) and `Credit reporting` (`F1 = 0.7590`) share overlapping vocabulary around collection tradelines furnished to credit bureaus, whereas `Mortgage` (`F1 = 0.9226`) and `Checking or savings` (`F1 = 0.8885`) separate cleanly.

## 2. Generative AI Synthesis, Hybrid Retrieval & Cyclic LangGraph Agent
- **Multi-Provider Generative LLM (`src/llm_service.py`):** Supports external OpenAI-compatible HTTP APIs (`.env`), local instruction-tuned **`Qwen/Qwen2.5-0.5B-Instruct`** on Apple Silicon MPS (`~975 ms` average per query), and deterministic extractive fallback on constrained hosts.
- **Hybrid Index (`src/rag_engine.py`):** 450-char chunks with 80-char overlap (`31` chunks) indexed simultaneously in normalized `faiss.IndexFlatIP` (`all-MiniLM-L6-v2`) and `BM25Okapi`.
- **Cyclic LangGraph State Machine (`src/agent_graph.py`):** `route_query -> retrieve_evidence -> query_analytics -> draft_response -> verify_evidence` with a conditional **self-correction retry edge** back to `retrieve_evidence` (`top_k` `4 -> 6`, `max_steps = 9`) before `human_approval_gate`.

## 3. 55-Question Benchmark Audit & Statistical EDA
- **Generative (`Qwen2.5-0.5B-Instruct` MPS):** `100%` citation correctness, **`78.95%` deterministic lexical faithfulness** (concise paraphrasing omits ~21% of verbatim statutory keywords vs. `97.37%` extractive mode), `90.0%` refusal, `100%` prompt-injection block rate, `98.18%` completion, `975.0 ms` mean latency (`2,544.59 ms` p95).
- **Statistical EDA (`n = 7,500`):** Chi-Square independence across products shows significant timely-response ($\chi^2 = 42.83, p = 1.123\times 10^{-8}, V = 0.0756$) and response-outcome divergence ($\chi^2 = 1749.23, p < 10^{-100}$), while Kruskal-Wallis ($H = 377.22, p = 2.319\times 10^{-80}$) confirms longer narratives in `Mortgage` (median `199` words) vs. `Debt collection` (`111` words).
