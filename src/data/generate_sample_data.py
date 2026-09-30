"""Generate synthetic anonymized patient records with OCR-style noise.

Mirrors production shape: semi-structured demographics + unstructured
progress notes spanning a multi-year window. No real PHI is included.
"""

from __future__ import annotations

import argparse
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

DEPARTMENTS = [
    "Cardiology",
    "Oncology",
    "Orthopedics",
    "Neurology",
    "Emergency",
    "Internal Medicine",
    "Pulmonology",
]
DIAGNOSES = [
    "hypertension",
    "type 2 diabetes mellitus",
    "community acquired pneumonia",
    "congestive heart failure",
    "acute myocardial infarction",
    "chronic kidney disease stage 3",
    "osteoarthritis of knee",
    "major depressive disorder",
    "COPD exacerbation",
    "ischemic stroke",
]
MEDICATIONS = [
    ("metformin", "500 mg", "BID"),
    ("lisinopril", "10 mg", "daily"),
    ("atorvastatin", "40 mg", "nightly"),
    ("aspirin", "81 mg", "daily"),
    ("furosemide", "40 mg", "BID"),
    ("amoxicillin", "500 mg", "TID"),
    ("insulin glargine", "20 units", "nightly"),
    ("albuterol", "2 puffs", "Q4H PRN"),
    ("warfarin", "5 mg", "daily"),
    ("omeprazole", "20 mg", "daily"),
]
PROCEDURES = [
    "echocardiogram",
    "chest CT",
    "knee arthroplasty consult",
    "ECG",
    "MRI brain",
    "pulmonary function test",
    "colonoscopy",
]
OCR_SWAPS = {
    "a": ["a", "o", "e"],
    "e": ["e", "c", "o"],
    "i": ["i", "l", "1"],
    "o": ["o", "0", "a"],
    "s": ["s", "5", "z"],
    "t": ["t", "f", "l"],
    "n": ["n", "m", "h"],
    "m": ["m", "rn", "n"],
    "g": ["g", "q", "9"],
    "B": ["B", "8", "R"],
}


def _ocr_corrupt(text: str, rate: float = 0.08) -> str:
    """Inject OCR-like character substitutions and spacing errors."""
    out: list[str] = []
    for ch in text:
        if ch in OCR_SWAPS and random.random() < rate:
            out.append(random.choice(OCR_SWAPS[ch]))
        elif ch == " " and random.random() < rate / 2:
            out.append("  ")
        else:
            out.append(ch)
    corrupted = "".join(out)
    if random.random() < 0.15:
        corrupted = re.sub(r"(\w{4,})", lambda m: m.group(1) + random.choice(["", ".", ","]), corrupted, count=1)
    return corrupted


def _note(diagnosis: str, meds: list[tuple[str, str, str]], procedure: str, day: int) -> str:
    med_text = "; ".join(f"{name} {dose} {freq}" for name, dose, freq in meds)
    clean = (
        f"Progress note day {day}. Patient presents with {diagnosis}. "
        f"Current medications: {med_text}. "
        f"Plan includes {procedure}. Vitals stable. Continue current regimen and reassess."
    )
    return _ocr_corrupt(clean)


def generate(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    random.seed(seed)

    start = datetime(2019, 1, 1)
    rows = []
    for i in range(n):
        admit = start + timedelta(days=int(rng.integers(0, 365 * 5)))
        dept = rng.choice(DEPARTMENTS)
        diagnosis = rng.choice(DIAGNOSES)
        meds = [MEDICATIONS[j] for j in rng.choice(len(MEDICATIONS), size=rng.integers(1, 4), replace=False)]
        procedure = rng.choice(PROCEDURES)
        age = int(rng.integers(18, 95))
        sex = rng.choice(["F", "M", "Other"])
        los = int(rng.integers(1, 21))
        readmit_30 = int(rng.random() < (0.22 if "heart" in diagnosis or "COPD" in diagnosis else 0.12))
        acuity = rng.choice(["low", "medium", "high"], p=[0.45, 0.40, 0.15])

        # Intentionally corrupt / blank fields to simulate legacy OCR + incomplete EHR export
        age_out = age if rng.random() > 0.18 else (None if rng.random() > 0.5 else -1)
        sex_out = sex if rng.random() > 0.12 else None
        dept_out = dept if rng.random() > 0.10 else None
        los_out = los if rng.random() > 0.15 else None
        acuity_out = acuity if rng.random() > 0.20 else None

        rows.append(
            {
                "patient_id": f"P{100000 + i}",
                "admit_date": admit.date().isoformat(),
                "department": dept_out,
                "age": age_out,
                "sex": sex_out,
                "length_of_stay": los_out,
                "acuity": acuity_out,
                "readmit_30d": readmit_30,
                "true_diagnosis": diagnosis,
                "true_department": dept,
                "true_age": age,
                "true_sex": sex,
                "true_length_of_stay": los,
                "true_acuity": acuity,
                "clinical_note": _note(diagnosis, list(meds), procedure, int(rng.integers(1, los + 1))),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic hospital records")
    parser.add_argument("--n", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = generate(n=args.n, seed=args.seed)
    out = RAW_DIR / "patient_records.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic records -> {out}")


if __name__ == "__main__":
    main()
