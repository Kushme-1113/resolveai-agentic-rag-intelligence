"""Statistical EDA & contingency tests for ResolveAI CFPB Complaints."""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

from src.config import BASE_DIR, PROCESSED_DIR


def compute_complaint_statistical_eda(processed_dir: Path = PROCESSED_DIR) -> Dict[str, object]:
    """Run Chi-Square independence tests & Kruskal-Wallis word-length variance across 5 CFPB products."""
    df = pd.read_parquet(processed_dir / "cfpb_ml_corpus.parquet")
    df["word_count"] = df["narrative_clean"].astype(str).str.split().str.len()

    ct_timely = pd.crosstab(df["product_group"], df["timely"])
    chi2_t, p_t, dof_t, _ = stats.chi2_contingency(ct_timely)
    n_tot = int(ct_timely.to_numpy().sum())
    k_min = max(1, min(ct_timely.shape) - 1)
    cramers_v_timely = float(np.sqrt(chi2_t / (n_tot * k_min)))

    ct_resp = pd.crosstab(df["product_group"], df["company_response"])
    chi2_r, p_r, dof_r, _ = stats.chi2_contingency(ct_resp)

    groups_wc = [g["word_count"].to_numpy() for _, g in df.groupby("product_group")]
    kw_wc, pkw_wc = stats.kruskal(*groups_wc)

    wc_summary = (
        df.groupby("product_group")["word_count"]
        .agg(["count", "mean", "median", "std", lambda x: np.percentile(x, 90)])
        .rename(columns={"<lambda_0>": "p90"})
        .round(1)
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "n_records": int(len(df)),
        "narrative_word_count_by_product": wc_summary,
        "statistical_tests": {
            "product_vs_timely_chi2": {
                "chi2": round(float(chi2_t), 2),
                "dof": int(dof_t),
                "p_value": float(f"{p_t:.3e}"),
                "cramers_v": round(cramers_v_timely, 4),
            },
            "product_vs_response_chi2": {
                "chi2": round(float(chi2_r), 2),
                "dof": int(dof_r),
                "p_value": float(f"{p_r:.3e}"),
            },
            "narrative_length_kruskal_wallis": {
                "H_stat": round(float(kw_wc), 2),
                "p_value": float(f"{pkw_wc:.3e}"),
            },
        },
    }


if __name__ == "__main__":
    out = compute_complaint_statistical_eda()
    ev_path = BASE_DIR / "evidence.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["statistical_eda"] = out
    ev_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print("ResolveAI Chi2 (product vs timely):", out["statistical_tests"]["product_vs_timely_chi2"])
