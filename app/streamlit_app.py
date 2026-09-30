"""Streamlit accelerator for treatment-trend queries (<15s interactive)."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
load_dotenv(ROOT / ".env")


@st.cache_data(ttl=300, show_spinner=False)
def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgresql"):
        try:
            from sqlalchemy import create_engine

            engine = create_engine(url)
            patients = pd.read_sql("SELECT * FROM patients", engine)
            extractions = pd.read_sql("SELECT * FROM clinical_extractions", engine)
            metrics = pd.read_sql("SELECT * FROM pipeline_metrics", engine)
            return patients, extractions, metrics
        except Exception:
            pass

    db = PROCESSED / "hospital_analytics.db"
    if db.exists():
        with sqlite3.connect(db) as conn:
            patients = pd.read_sql("SELECT * FROM patients", conn)
            extractions = pd.read_sql("SELECT * FROM clinical_extractions", conn)
            metrics = pd.read_sql("SELECT * FROM pipeline_metrics", conn)
            return patients, extractions, metrics

    # CSV fallback
    patients = pd.read_csv(PROCESSED / "patients_clean.csv")
    extractions = pd.read_csv(PROCESSED / "clinical_extractions.csv")
    metrics = pd.read_csv(PROCESSED / "pipeline_metrics.csv")
    return patients, extractions, metrics


def main() -> None:
    st.set_page_config(page_title="Regional Hospital Treatment Analytics", layout="wide")
    st.title("Regional Hospital Treatment Analytics")
    st.caption("Local-first clinical trend queries for audit & care-quality teams")

    t0 = time.perf_counter()
    try:
        patients, extractions, metrics = load_tables()
    except FileNotFoundError:
        st.error("Processed data not found. Run: `python -m src.pipeline.run_pipeline`")
        st.stop()

    load_ms = (time.perf_counter() - t0) * 1000

    m = {r["metric_name"]: r["metric_value"] for _, r in metrics.iterrows()}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{int(m.get('total_rows', len(patients))):,}")
    c2.metric("Salvage rate", f"{100 * float(m.get('salvage_rate', 0)):.1f}%")
    c3.metric("Rows salvaged", f"{int(m.get('salvaged_rows', 0)):,}")
    c4.metric("Data load", f"{load_ms:.0f} ms")

    with st.sidebar:
        st.header("Filters")
        departments = sorted(patients["department"].dropna().unique())
        dept = st.multiselect("Department", departments, default=departments)
        acuity = st.multiselect(
            "Acuity",
            sorted(patients["acuity"].dropna().unique()),
            default=list(patients["acuity"].dropna().unique()),
        )
        date_min = pd.to_datetime(patients["admit_date"]).min()
        date_max = pd.to_datetime(patients["admit_date"]).max()
        date_range = st.date_input("Admit date range", value=(date_min.date(), date_max.date()))

    q0 = time.perf_counter()
    view = patients.copy()
    view["admit_date"] = pd.to_datetime(view["admit_date"])
    if dept:
        view = view[view["department"].isin(dept)]
    if acuity:
        view = view[view["acuity"].isin(acuity)]
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        view = view[(view["admit_date"] >= start) & (view["admit_date"] <= end)]

    merged = view.merge(extractions, on="patient_id", how="left", suffixes=("", "_ext"))
    query_s = time.perf_counter() - q0

    st.success(f"Query returned {len(merged):,} encounters in {query_s:.3f}s (target < 15s)")

    left, right = st.columns(2)
    with left:
        by_dept = (
            merged.groupby("department", dropna=False)
            .agg(encounters=("patient_id", "count"), avg_los=("length_of_stay", "mean"), readmit_rate=("readmit_30d", "mean"))
            .reset_index()
            .sort_values("encounters", ascending=False)
        )
        fig = px.bar(by_dept, x="department", y="encounters", title="Encounters by department")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(by_dept.round(3), use_container_width=True)

    with right:
        dx = (
            merged.dropna(subset=["extracted_diagnosis"])
            .groupby("extracted_diagnosis")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(15)
        )
        fig2 = px.bar(dx, x="count", y="extracted_diagnosis", orientation="h", title="Top extracted diagnoses")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Readmission risk by acuity")
    risk = (
        merged.groupby(["acuity", "department"], dropna=False)["readmit_30d"]
        .mean()
        .reset_index(name="readmit_rate")
    )
    fig3 = px.density_heatmap(
        risk,
        x="department",
        y="acuity",
        z="readmit_rate",
        color_continuous_scale="Teal",
        title="30-day readmission rate",
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Sample extracted medications & dosages")
    sample_cols = [
        "patient_id",
        "department",
        "extracted_diagnosis",
        "extracted_medications",
        "extracted_dosages",
        "extracted_procedures",
    ]
    present = [c for c in sample_cols if c in merged.columns]
    st.dataframe(merged[present].head(50), use_container_width=True)

    with st.expander("Pipeline metrics"):
        st.json(m)


if __name__ == "__main__":
    main()
