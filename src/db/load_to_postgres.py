"""Load cleaned analytics tables into local PostgreSQL."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
SCHEMA = Path(__file__).with_name("schema.sql")


def load() -> None:
    load_dotenv(ROOT / ".env")
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Copy .env.example to .env first.")

    patients = pd.read_csv(PROCESSED / "patients_clean.csv")
    extractions = pd.read_csv(PROCESSED / "clinical_extractions.csv")
    metrics = pd.read_csv(PROCESSED / "pipeline_metrics.csv")

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(SCHEMA.read_text()))
        patients.to_sql("patients", conn, if_exists="replace", index=False, method="multi")
        extractions.to_sql("clinical_extractions", conn, if_exists="replace", index=False, method="multi")
        metrics.to_sql("pipeline_metrics", conn, if_exists="replace", index=False, method="multi")

    print(f"Loaded {len(patients):,} patients and {len(extractions):,} extractions into PostgreSQL.")


if __name__ == "__main__":
    load()
