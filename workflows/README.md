# ResolveAI — n8n Automation Workflows

ResolveAI exposes 5 modular, importable n8n workflow definitions engineered around **human-in-the-loop safety** and bounded tool execution:

| Workflow File | Trigger | Pipeline Action | External Send Guardrail |
|---|---|---|---|
| [`01_cfpb_ingestion.json`](01_cfpb_ingestion.json) | `Daily Schedule Trigger` | Polls CFPB source status & prepares bounded PII-redacted ingestion job | Read-only ingestion prep |
| [`02_scheduled_analytics_report.json`](02_scheduled_analytics_report.json) | `Weekly Analytics Trigger` | Queries FastAPI `/analytics/summary` & formats structured KPI digest | Internal summary only |
| [`03_kb_refresh.json`](03_kb_refresh.json) | `Authenticated Webhook Trigger` | Queues hybrid FAISS + BM25 knowledge base reindexing | Authenticated webhook gate |
| [`04_agent_api_invocation.json`](04_agent_api_invocation.json) | `Authenticated Query Webhook` | Invokes bounded LangGraph RAG endpoint (`/agent/ask`) | Bounded max steps + citations |
| [`05_human_approved_notification.json`](05_human_approved_notification.json) | `Review Decision Webhook` | Routes through `Human Approved & Verified?` (`if`) gate before downstream POST | **Outbound HTTP node `disabled: true` by default** |

## Usage Notes
- Start the FastAPI backend (`uvicorn api.main:app --host 0.0.0.0 --port 8003`) before triggering HTTP workflows.
- Workflow `05_human_approved_notification.json` keeps external notification dispatch disabled (`"disabled": true`) by default to prevent unreviewed consumer communications.
