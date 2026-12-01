# Model & Agent Card — ResolveAI

## Artifacts & Components
1. **Product Triage Classifier:** Fine-tuned `sentence-transformers/all-MiniLM-L6-v2` (and fast `1.6 MB` `TF-IDF + Logistic Regression` serving fallback) predicting 5 CFPB product families.
2. **Generative Multi-Provider LLM + Hybrid RAG + Cyclic LangGraph Workflow:** Dense FAISS + sparse BM25 over 6 curated CFPB markdown briefs (`31` chunks), synthesizing grounded responses via external OpenAI-compatible APIs or local `Qwen/Qwen2.5-0.5B-Instruct` on MPS/CPU (with attribution linking, cyclic `verify_evidence -> retrieve_evidence` self-correction retry, and extractive fallback on constrained hosts) gated behind `PENDING_HUMAN_REVIEW`.

## Intended Use & Safety Boundaries
- **Intended:** Educational complaint routing analytics, regulatory citation lookup, and bounded compliance-drafting prototype with mandatory human sign-off.
- **Out-of-Scope:** Legal representation, automated consumer email dispatch (outbound n8n webhook node is explicitly `disabled: true`), financial advisory, or predicting customer sentiment without ground-truth labels.

## Known Limitations
1. **Compact Local LLM vs. Cloud Hosting:** Local evaluation runs `Qwen/Qwen2.5-0.5B-Instruct` on Apple Silicon MPS (`78.95%` deterministic lexical faithfulness vs. `97.37%` extractive fallback); free cloud hosts without API secrets gracefully fall back to extractive mode to stay under `1 GB` RAM limits.
2. **Closed 6-Document KB:** Questions outside the 6 CFPB regulations (`FCRA`, `FDCPA/Reg F`, `Reg Z`, `Reg E`, `RESPA`, `CFPB Portal`) must trigger refusal (`90.0%` verified refusal rate; `10%` false-support tail remains possible on borderline lexical overlap).
3. **Institutional Reporting Bias:** CFPB volumes reflect large institutions (`>= $10B` assets) rather than all U.S. financial providers.
