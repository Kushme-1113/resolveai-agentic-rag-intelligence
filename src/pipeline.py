"""End-to-end execution pipeline for ResolveAI."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns

from src.classifier import train_and_benchmark_classifiers
from src.config import (
    BASE_DIR,
    CHARTS_DIR,
    DEMO_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PRODUCT_GROUPS,
    get_logger,
)
from src.data_pipeline import fetch_cfpb_complaints, prepare_structured_and_split
from src.database import build_duckdb, run_analytical_queries
from src.rag_engine import HybridRAGEngine
from src.rag_eval import evaluate_rag_and_agent

logger = get_logger(__name__)


def _save_charts(
    sql_res: dict,
    clf_out: dict,
    eval_out: dict,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Product Complaint Volume & Timely Rate
    ps = sql_res["product_summary"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sns.barplot(data=ps, x="total_complaints", y="product_group", color="#163B65", ax=ax)
    ax.set_title("CFPB Complaint Sample Volume by Consolidated Product Group")
    ax.set_xlabel("Complaints")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_product_volume.png", dpi=160)
    plt.close(fig)

    # 2. Classifier Benchmark (Macro F1 & Accuracy)
    comp = clf_out["comparison_df"]
    melted = comp.melt(id_vars="model", value_vars=["test_accuracy", "macro_f1"], var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Temporal Holdout Classifier Comparison (Latest 20% Chronological Split)")
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_classifier_benchmark.png", dpi=160)
    plt.close(fig)

    # 3. Confusion Matrix (Best Classifier)
    cm = np.array(clf_out["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=PRODUCT_GROUPS, yticklabels=PRODUCT_GROUPS, ax=ax)
    ax.set_title(f"Confusion Matrix — {clf_out['best_model_name']}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_classifier_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 4. RAG 55-Question Evaluation Summary
    s = eval_out["summary"]
    metrics_plot = pd.DataFrame(
        [
            {"Metric": "Recall@5", "Score": s["recall_at_5"]},
            {"Metric": "MRR", "Score": s["mrr"]},
            {"Metric": "Citation Correctness", "Score": s["citation_correctness"]},
            {"Metric": "Faithfulness", "Score": s["deterministic_faithfulness"]},
            {"Metric": "Unanswerable Refusal", "Score": s["unsupported_question_refusal_rate"]},
            {"Metric": "Injection Block", "Score": s["prompt_injection_block_rate"]},
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=metrics_plot, x="Score", y="Metric", color="#0074B8", ax=ax)
    ax.set_xlim(0, 1.08)
    ax.set_title("ResolveAI 55-Question RAG & Agent Safety Evaluation")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_rag_agent_eval.png", dpi=160)
    plt.close(fig)


def run_pipeline() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    raw_pq = fetch_cfpb_complaints(per_product=1500)
    data_info = prepare_structured_and_split(raw_pq)
    db_path = build_duckdb()
    sql_res = run_analytical_queries(db_path)

    corpus_df = pd.read_parquet(PROCESSED_DIR / "cfpb_ml_corpus.parquet")
    clf_out = train_and_benchmark_classifiers(corpus_df, epochs=3)

    # Save lightweight TF-IDF + LogReg model (permitted & fast for public CPU deployment)
    joblib.dump(
        {"pipeline": clf_out["tfidf_lr_pipeline"], "classes": PRODUCT_GROUPS},
        MODELS_DIR / "tfidf_logreg_classifier.joblib",
    )
    # Save fine-tuned MiniLM locally
    trf_dir = MODELS_DIR / "minilm_classifier"
    trf_dir.mkdir(parents=True, exist_ok=True)
    clf_out["transformer_model"].save_pretrained(trf_dir)
    clf_out["tokenizer"].save_pretrained(trf_dir)

    rag = HybridRAGEngine()
    eval_out = evaluate_rag_and_agent(rag)

    _save_charts(sql_res, clf_out, eval_out)

    # Export PII-free aggregated CSVs into demo_data/ (zero raw complaint narratives!)
    sql_res["product_summary"].to_csv(DEMO_DIR / "product_summary.csv", index=False)
    sql_res["monthly_complaint_trend"].to_csv(DEMO_DIR / "monthly_complaint_trend.csv", index=False)
    sql_res["company_response_summary"].to_csv(DEMO_DIR / "company_response_summary.csv", index=False)
    sql_res["top_issues"].to_csv(DEMO_DIR / "top_issues.csv", index=False)
    sql_res["top_states"].to_csv(DEMO_DIR / "top_states.csv", index=False)
    clf_out["comparison_df"].to_csv(DEMO_DIR / "classifier_comparison.csv", index=False)
    eval_out["details_df"].to_csv(DEMO_DIR / "rag_eval_details.csv", index=False)

    # MLflow SQLite logging
    mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("resolveai_nlp_and_rag")
    for row in clf_out["comparison_df"].to_dict(orient="records"):
        with mlflow.start_run(run_name=row["model"]):
            mlflow.log_param("model", row["model"])
            mlflow.log_metric("test_accuracy", row["test_accuracy"])
            mlflow.log_metric("macro_f1", row["macro_f1"])

    evidence = {
        "project": "ResolveAI — Agentic RAG & Customer Intelligence Platform",
        "dataset": data_info,
        "nlp_classification": {
            "best_model": clf_out["best_model_name"],
            "comparison": clf_out["comparison_df"].to_dict(orient="records"),
            "per_class_best_model": clf_out["per_class_report"],
            "sentiment_omission_note": clf_out["sentiment_omission_note"],
        },
        "rag_and_agent_evaluation": eval_out["summary"],
        "kb_chunks_indexed": len(rag.chunks),
    }
    (BASE_DIR / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    logger.info("ResolveAI pipeline complete! Best classifier: %s", clf_out["best_model_name"])
    return evidence


if __name__ == "__main__":
    ev = run_pipeline()
    print("Best classifier:", ev["nlp_classification"]["best_model"])
    print(pd.DataFrame(ev["nlp_classification"]["comparison"]).to_string(index=False))
    print("\nRAG & Agent Benchmark:")
    print(json.dumps(ev["rag_and_agent_evaluation"], indent=2))
