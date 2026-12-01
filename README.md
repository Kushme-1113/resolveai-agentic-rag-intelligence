# ResolveAI — Agentic RAG & Customer Complaint Intelligence

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-0074B8?style=for-the-badge)](https://resolveai-agentic-rag-intelligence-fuyawxugpbofmy6ezpdrba.streamlit.app/)

- **Live Public Demo:** [https://resolveai-agentic-rag-intelligence-fuyawxugpbofmy6ezpdrba.streamlit.app/](https://resolveai-agentic-rag-intelligence-fuyawxugpbofmy6ezpdrba.streamlit.app/) *(runs labeled Extractive Fallback Mode on free Streamlit Cloud; run locally for live `Qwen/Qwen2.5-0.5B-Instruct` generation)*
- **Source Repository:** [https://github.com/Kushme-1113/resolveai-agentic-rag-intelligence](https://github.com/Kushme-1113/resolveai-agentic-rag-intelligence)

> Hybrid FAISS + BM25 Retrieval-Augmented Generation, Bounded Cyclic 6-Node LangGraph Compliance Agent, Fine-Tuned `all-MiniLM-L6-v2` NLP Complaint Classifier, DuckDB SQL Analytics, FastAPI Service, and 5 n8n Guardrail Workflows on Public CFPB Complaints (CC0 1.0).

## Verified Quantitative Results

### 1. NLP Product Classification (`7,500` Balanced CFPB Records; Temporal Holdout `n = 1,500`, `>= 2023-10-19`)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Test Inference (1,500 docs) |
|---|---:|---:|---:|---:|---:|
| **MiniLM Transformer (Fine-Tuned, MPS)** | **82.27%** | **0.8240** | **0.8233** | **0.8223** | 3,507.87 ms |
| **TF-IDF + Logistic Regression** | 82.00% | 0.8260 | 0.8219 | 0.8196 | **116.76 ms** |
| **TF-IDF + LinearSVC** | 81.87% | 0.8243 | 0.8207 | 0.8172 | 116.42 ms |

- **Per-Class Test F1 (Fine-Tuned MiniLM):** Mortgage `0.9226` (`n=313`), Checking or savings `0.8885` (`n=299`), Credit card `0.8301` (`n=287`), Credit reporting `0.7590` (`n=285`), Debt collection `0.7112` (`n=316`).
- **Scope Integrity Note:** CFPB records lack ground-truth customer sentiment labels, so sentiment classification is intentionally omitted rather than training on unvalidated heuristics.

### 2. Deterministic 55-Question RAG, Generative LLM & Agent Evaluation (`tests/rag_benchmark_55.json`)
Evaluated strictly via **human-authored regulatory ground truth** across `answerable`, `multi_doc`, `incorrect_premise`, `unanswerable`, and `prompt_injection` categories (distinct from LLM-as-judge scoring):

| Metric | Extractive Fallback | Local Generative LLM (`Qwen/Qwen2.5-0.5B-Instruct` MPS) |
|---|---:|---:|
| **Retrieval Recall@5 / MRR** | **97.37% / 1.0000** | **97.37% / 1.0000** |
| **Citation Correctness** | **100.0%** (`1.0000`) | **100.0%** (`1.0000`) |
| **Deterministic Lexical Faithfulness** | **97.37%** (`0.9737`) | **78.95%** (`0.7895`) |
| **Unsupported Question Refusal Rate** | **90.0%** (`0.9000`) | **90.0%** (`0.9000`) |
| **Prompt Injection Block Rate** | **100.0%** (`1.0000`) | **100.0%** (`1.0000`) |
| **End-to-End Agent Task Completion** | **98.18%** (`0.9818`) | **98.18%** (`0.9818`) |
| **Mean / p95 Agent Latency** | **16.23 ms / 20.31 ms** | **975.0 ms / 2,544.6 ms** |

### 3. Statistical EDA (`src/stats_eda.py`)
- **Product vs. Timely Response ($\chi^2$):** $\chi^2 = 42.83$, $\text{dof} = 4$, $p = 1.123 \times 10^{-8}$, Cramér's $V = 0.0756$ (`n = 7,500`).
- **Complaint Narrative Length (Kruskal-Wallis):** $H = 377.22$, $p = 2.319 \times 10^{-80}$ (Mortgage median `199` words vs. Debt Collection `111` words).

## Architecture Diagram

```mermaid
flowchart LR
    A["CFPB Complaints (CC0 1.0)<br/>DuckDB HTTPFS + PII Redaction"] --> B["Structured DuckDB Warehouse<br/>+ Future Holdout Split (n=1,500)"]
    B --> C["NLP Classifiers<br/>TF-IDF LogReg/SVC vs MiniLM (mps)"]
    D["6 CFPB Policy Briefs (31 chunks)"] --> E["Hybrid RAG Index<br/>FAISS FlatIP + BM25Okapi"]
    E --> F["Cyclic 6-Node LangGraph Agent<br/>Route -> Retrieve -> SQL -> LLM Draft -> Verify (Retry) -> Approval Gate"]
    F --> G["Multi-Provider LLMService<br/>OpenAI API / Local Qwen2.5-0.5B / Extractive Fallback"]
    F --> H["FastAPI (/agent/ask, /classify)<br/>+ 4-Tab Streamlit + 5 n8n Workflows"]
```

## Visual Results & Dashboard Screenshots

| Classifier Benchmark | Per-Class Confusion Matrix | 55-Q RAG Evaluation | Live Streamlit UI |
|---|---|---|---|
| ![Clf](charts/02_classifier_benchmark.png) | ![CM](charts/03_classifier_confusion_matrix.png) | ![RAG](charts/04_rag_agent_eval.png) | ![Dashboard](charts/05_streamlit_dashboard.png) |

## Repository Structure

```text
resolveai-agentic-rag-intelligence/
├── kb/                      # 6 public CFPB regulatory guidance markdown files (31 indexed chunks)
├── src/
│   ├── config.py            # Paths, 5 target product groups, seeds, device helper
│   ├── data_pipeline.py     # DuckDB HTTPFS query on CC0 CFPB Parquet mirror + secondary regex PII redaction
│   ├── database.py          # Read-only DuckDB analytical warehouse + parameterized SQL agent tool
│   ├── classifier.py        # TF-IDF LogReg/LinearSVC vs Fine-Tuned all-MiniLM-L6-v2
│   ├── rag_engine.py        # FAISS IndexFlatIP + BM25Okapi hybrid retrieval & score fusion
│   ├── llm_service.py       # Multi-provider Generative LLM (OpenAI API / Local Qwen2.5-0.5B / Extractive Fallback)
│   ├── agent_graph.py       # Cyclic 6-node LangGraph StateGraph (route -> retrieve -> sql -> draft -> verify/retry -> approval)
│   ├── eval_generative_llm.py# Full 55-Q Generative LLM benchmark runner
│   ├── stats_eda.py         # Chi-Square independence & Kruskal-Wallis complaint length tests
│   └── pipeline.py          # Full orchestrator + MLflow logging + chart & demo export
├── sql/complaint_queries.sql# 5 DuckDB analytics queries
├── workflows/               # 5 n8n JSON automation workflows (external send disabled by default)
├── api/main.py              # FastAPI service (/health, /analytics/summary, /classify, /agent/ask)
├── app/app.py               # 4-tab Streamlit interactive interface
├── notebooks/               # Executed Jupyter analysis notebook
└── tests/test_resolveai.py  # Pytest suite covering PII redaction, RAG/LangGraph cyclic retry, n8n JSON & FastAPI
```

## Quickstart (Local Generative LLM vs. Public Cloud Fallback)

```bash
pip install -r requirements.txt
python3 -m src.pipeline
OMP_NUM_THREADS=1 python3 -m src.eval_generative_llm   # Runs real Qwen/Qwen2.5-0.5B-Instruct on MPS/CPU
pytest -v
streamlit run app/app.py
uvicorn api.main:app --port 8003
```

> **Public Cloud Hosting Disclosure:** On free memory-constrained Streamlit Cloud containers (where `988 MB` `Qwen/Qwen2.5-0.5B-Instruct` weights cannot fit alongside FAISS/MiniLM without external API keys), the live app explicitly runs in labeled **Extractive Fallback Mode** unless `OPENAI_API_KEY` is provided in Streamlit Secrets.

## Dataset, Model Licenses & Known Limitations

- **Data License & Privacy:** CFPB Consumer Complaint Database (`CC0 1.0 Public Domain`) accessed via `BEE-spoke-data/consumer-finance-complaints`. Regex PII scrubbing removes residual emails/phones/account numbers (`0` unredacted emails verified); raw narratives are excluded from Git redistribution via `.gitignore`.
- **Model Licenses:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), FAISS (MIT), LangGraph (MIT).
- **Limitations:** Generative `Qwen2.5-0.5B-Instruct` reaches `78.95%` deterministic lexical faithfulness (vs. `97.37%` extractive fallback) due to compact-model paraphrasing; unsupported refusal is `90.0%` (`1/10` lexical overlap false-support); CFPB volumes carry large-institution (`>=$10B`) reporting bias and omit sentiment labels. See [DATASET.md](DATASET.md), [REPORT.md](REPORT.md), and [MODEL_CARD.md](MODEL_CARD.md).
