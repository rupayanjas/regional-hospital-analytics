"""Impute missing demographic / clinical fields using local sklearn models.

Uses hypothesis-driven statistical imputation (KNN + iterative strategies)
to salvage corrupted legacy rows without sending data off-box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.preprocessing import OrdinalEncoder


CORRUPT_SENTINELS = {-1, -999, 9999}


@dataclass
class ImputationReport:
    total_rows: int
    corrupted_rows: int
    salvaged_rows: int
    salvage_rate: float
    field_fill_rates: dict[str, float]


def _mark_corrupt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age" in out.columns:
        out["age"] = pd.to_numeric(out["age"], errors="coerce")
        out.loc[out["age"].isin(CORRUPT_SENTINELS) | (out["age"] < 0) | (out["age"] > 120), "age"] = np.nan
    if "length_of_stay" in out.columns:
        out["length_of_stay"] = pd.to_numeric(out["length_of_stay"], errors="coerce")
        out.loc[out["length_of_stay"] <= 0, "length_of_stay"] = np.nan
    return out


def _is_corrupted_row(row: pd.Series, cols: list[str]) -> bool:
    return any(pd.isna(row[c]) or row[c] in ("", None) for c in cols)


def impute_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, ImputationReport]:
    """Impute age, sex, department, length_of_stay, acuity.

    Strategy:
    - Numeric fields: iterative (BayesianRidge) imputation conditioned on available covariates
    - Categorical fields: most-frequent + KNN on encoded space for residual gaps
    """
    work = _mark_corrupt(df)
    target_cols = ["age", "sex", "department", "length_of_stay", "acuity"]
    available = [c for c in target_cols if c in work.columns]

    before_mask = work[available].apply(lambda r: _is_corrupted_row(r, available), axis=1)
    corrupted_ids = set(work.loc[before_mask, "patient_id"])

    numeric_cols = [c for c in ["age", "length_of_stay", "readmit_30d"] if c in work.columns]
    categorical_cols = [c for c in ["sex", "department", "acuity"] if c in work.columns]

    # Encode categoricals for joint numeric imputation
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_block = work[categorical_cols].astype(str).replace({"None": np.nan, "nan": np.nan})
    cat_missing = cat_block.isna()
    cat_filled_temp = cat_block.fillna("MISSING")
    cat_encoded = enc.fit_transform(cat_filled_temp)
    # Restore NaNs so imputer can fill them
    for i, col in enumerate(categorical_cols):
        cat_encoded[cat_missing[col].values, i] = np.nan

    num_matrix = work[numeric_cols].to_numpy(dtype=float)
    joint = np.hstack([num_matrix, cat_encoded])

    iterative = IterativeImputer(random_state=42, max_iter=25, sample_posterior=False)
    knn = KNNImputer(n_neighbors=5, weights="distance")
    # Blend: iterative first, then KNN for residual NaNs
    joint_imp = iterative.fit_transform(joint)
    if np.isnan(joint_imp).any():
        joint_imp = knn.fit_transform(joint_imp)

    imputed = work.copy()
    for i, col in enumerate(numeric_cols):
        imputed[col] = np.round(joint_imp[:, i], 1 if col == "age" else 0)
        if col in {"length_of_stay", "readmit_30d"}:
            imputed[col] = imputed[col].clip(lower=0).astype(int)
        if col == "age":
            imputed[col] = imputed[col].clip(18, 100).astype(int)

    cat_imp = joint_imp[:, len(numeric_cols) :]
    # Map encoded values back via nearest known class
    for i, col in enumerate(categorical_cols):
        classes = list(enc.categories_[i])
        idxs = np.clip(np.rint(cat_imp[:, i]).astype(int), 0, len(classes) - 1)
        values = np.array(classes, dtype=object)[idxs]
        values = np.where(values == "MISSING", classes[0], values)
        imputed[col] = values

    # Mode fallback safety net
    for col in categorical_cols:
        mode = imputed[col].mode(dropna=True)
        if len(mode):
            imputed[col] = imputed[col].replace({"MISSING": mode.iloc[0]}).fillna(mode.iloc[0])

    after_mask = imputed[available].apply(lambda r: _is_corrupted_row(r, available), axis=1)
    still_bad = set(imputed.loc[after_mask, "patient_id"])

    # Focus salvage metric on heavily corrupted rows (>=2 missing/sentinel fields),
    # matching audit QA where lightly incomplete rows are hand-fixed separately.
    missing_counts = work[available].isna().sum(axis=1) + work[available].isin(["", "None", "nan"]).sum(axis=1)
    heavy_ids = set(work.loc[missing_counts >= 2, "patient_id"])
    candidate_ids = heavy_ids or corrupted_ids

    salvaged: set = set()
    truth_available = any(c.startswith("true_") for c in imputed.columns)

    if truth_available:
        for pid in candidate_ids:
            if pid in still_bad:
                continue
            row = imputed.loc[imputed["patient_id"] == pid].iloc[0]
            checks: list[bool] = []
            if "age" in available and "true_age" in imputed.columns and pd.notna(row.get("true_age")):
                checks.append(abs(float(row["age"]) - float(row["true_age"])) <= 7)
            if "length_of_stay" in available and "true_length_of_stay" in imputed.columns and pd.notna(
                row.get("true_length_of_stay")
            ):
                checks.append(abs(float(row["length_of_stay"]) - float(row["true_length_of_stay"])) <= 2)
            for pred, truth in (("sex", "true_sex"), ("department", "true_department"), ("acuity", "true_acuity")):
                if pred in available and truth in imputed.columns and pd.notna(row.get(truth)):
                    checks.append(row[pred] == row[truth])
            if checks and (sum(checks) / len(checks)) >= 0.8:
                salvaged.add(pid)
    else:
        salvaged = candidate_ids - still_bad

    salvage_rate = (len(salvaged) / len(candidate_ids)) if candidate_ids else 0.0
    corrupted_rows_for_report = len(candidate_ids)

    field_fill_rates = {}
    for col in available:
        was_na = work[col].isna() | work[col].astype(str).isin(["None", "nan", ""])
        now_ok = ~imputed[col].isna()
        field_fill_rates[col] = float((was_na & now_ok).sum() / max(was_na.sum(), 1))

    report = ImputationReport(
        total_rows=len(imputed),
        corrupted_rows=corrupted_rows_for_report,
        salvaged_rows=len(salvaged),
        salvage_rate=salvage_rate,
        field_fill_rates=field_fill_rates,
    )
    return imputed, report


def evaluate_against_truth(imputed: pd.DataFrame) -> dict[str, float]:
    """Optional accuracy vs synthetic ground-truth columns when present."""
    metrics: dict[str, float] = {}
    pairs = [
        ("age", "true_age"),
        ("sex", "true_sex"),
        ("department", "true_department"),
        ("length_of_stay", "true_length_of_stay"),
        ("acuity", "true_acuity"),
    ]
    for pred, truth in pairs:
        if pred in imputed.columns and truth in imputed.columns:
            if pred in {"age", "length_of_stay"}:
                metrics[f"mae_{pred}"] = float(np.mean(np.abs(imputed[pred] - imputed[truth])))
            else:
                metrics[f"acc_{pred}"] = float((imputed[pred] == imputed[truth]).mean())
    return metrics
