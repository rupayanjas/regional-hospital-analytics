"""End-to-end local pipeline: ingest -> NLP extract -> impute -> persist."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from src.cleaning.impute_missing import evaluate_against_truth, impute_missing
from src.data.generate_sample_data import generate
from src.nlp.clinical_extractor import extract_dataframe

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def run(n: int = 2500, seed: int = 42) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    raw_path = RAW / "patient_records.csv"
    if not raw_path.exists():
        print("Raw data not found — generating synthetic sample...")
        df = generate(n=n, seed=seed)
        df.to_csv(raw_path, index=False)
    else:
        df = pd.read_csv(raw_path)

    t0 = time.perf_counter()
    print(f"Extracting clinical entities from {len(df):,} notes (local spaCy)...")
    entities = extract_dataframe(df)

    print("Imputing missing / corrupted demographic fields...")
    cleaned, report = impute_missing(df)
    truth_metrics = evaluate_against_truth(cleaned)

    patients = cleaned[
        [
            "patient_id",
            "admit_date",
            "department",
            "age",
            "sex",
            "length_of_stay",
            "acuity",
            "readmit_30d",
        ]
    ].copy()

    extractions = entities.merge(
        cleaned[["patient_id", "clinical_note"]],
        on="patient_id",
        how="left",
    )
    # Prefer NLP diagnosis; fall back handled in dashboard
    patients = patients.merge(
        extractions[["patient_id", "extracted_diagnosis"]],
        on="patient_id",
        how="left",
    )

    elapsed = time.perf_counter() - t0
    metrics = {
        "total_rows": report.total_rows,
        "corrupted_rows": report.corrupted_rows,
        "salvaged_rows": report.salvaged_rows,
        "salvage_rate": round(report.salvage_rate, 4),
        "pipeline_seconds": round(elapsed, 2),
        **{f"fill_{k}": round(v, 4) for k, v in report.field_fill_rates.items()},
        **{k: round(v, 4) for k, v in truth_metrics.items()},
    }

    patients.to_csv(PROCESSED / "patients_clean.csv", index=False)
    extractions.to_csv(PROCESSED / "clinical_extractions.csv", index=False)
    pd.DataFrame([{"metric_name": k, "metric_value": v} for k, v in metrics.items()]).to_csv(
        PROCESSED / "pipeline_metrics.csv", index=False
    )
    (PROCESSED / "pipeline_metrics.json").write_text(json.dumps(metrics, indent=2))

    # SQLite demo store for Streamlit when PostgreSQL is unavailable
    import sqlite3

    db_path = PROCESSED / "hospital_analytics.db"
    with sqlite3.connect(db_path) as conn:
        patients.to_sql("patients", conn, if_exists="replace", index=False)
        extractions.to_sql("clinical_extractions", conn, if_exists="replace", index=False)
        pd.DataFrame([{"metric_name": k, "metric_value": v} for k, v in metrics.items()]).to_sql(
            "pipeline_metrics", conn, if_exists="replace", index=False
        )

    print(json.dumps(metrics, indent=2))
    print(f"Artifacts written to {PROCESSED}")
    return metrics


if __name__ == "__main__":
    run()
