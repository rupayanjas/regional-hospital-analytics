"""Lightweight local clinical NER using spaCy + domain pattern rules.

Designed for on-prem, low-compute extraction of dosages, diagnoses,
medications, and procedures from OCR-noisy progress notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

import pandas as pd

DIAGNOSIS_TERMS = [
    "hypertension",
    "type 2 diabetes mellitus",
    "diabetes",
    "community acquired pneumonia",
    "pneumonia",
    "congestive heart failure",
    "heart failure",
    "acute myocardial infarction",
    "myocardial infarction",
    "chronic kidney disease",
    "osteoarthritis",
    "major depressive disorder",
    "depression",
    "copd exacerbation",
    "copd",
    "ischemic stroke",
    "stroke",
]

MEDICATION_TERMS = [
    "metformin",
    "lisinopril",
    "atorvastatin",
    "aspirin",
    "furosemide",
    "amoxicillin",
    "insulin glargine",
    "insulin",
    "albuterol",
    "warfarin",
    "omeprazole",
]

PROCEDURE_TERMS = [
    "echocardiogram",
    "chest ct",
    "knee arthroplasty",
    "ecg",
    "mri brain",
    "pulmonary function test",
    "colonoscopy",
]

DOSAGE_RE = re.compile(
    r"(?P<drug>[A-Za-z][A-Za-z\s]{2,30}?)\s+"
    r"(?P<dose>\d+(?:\.\d+)?\s*(?:mg|mcg|g|units?|puffs?))\s*"
    r"(?P<freq>BID|TID|QID|daily|nightly|Q\d+H(?:\s*PRN)?)",
    re.IGNORECASE,
)


@dataclass
class ClinicalEntities:
    diagnoses: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    dosages: list[str] = field(default_factory=list)
    procedures: list[str] = field(default_factory=list)


def _normalize(text: str) -> str:
    text = text.lower()
    # Light OCR repair before matching
    replacements = {
        "0": "o",
        "1": "i",
        "5": "s",
        "  ": " ",
        "diabetcs": "diabetes",
        "hypertenslon": "hypertension",
        "pneumonla": "pneumonia",
        "metformln": "metformin",
        "llsinopril": "lisinopril",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip()


def _fuzzy_find(text: str, terms: Iterable[str]) -> list[str]:
    found = []
    for term in terms:
        # Allow single-character OCR drift inside longer terms
        pattern = "".join(f"{re.escape(c)}.?" for c in term.replace(" ", ""))
        loose = re.sub(r"\s+", r"\\s*", re.escape(term))
        if re.search(loose, text, flags=re.IGNORECASE) or re.search(pattern, text.replace(" ", ""), flags=re.IGNORECASE):
            found.append(term)
    # Prefer longer / more specific matches
    found = sorted(set(found), key=len, reverse=True)
    pruned: list[str] = []
    for term in found:
        if not any(term != other and term in other for other in found):
            pruned.append(term)
    return pruned


@lru_cache(maxsize=1)
def _nlp():
    try:
        import spacy

        try:
            return spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except OSError:
            # Fallback: blank English with sentencizer only (still local)
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
    except ImportError:
        return None


def extract_entities(note: str) -> ClinicalEntities:
    cleaned = _normalize(note or "")
    nlp = _nlp()
    if nlp is not None:
        # Use spaCy for sentence segmentation / token hygiene under local constraints
        doc = nlp(cleaned)
        cleaned = " ".join(tok.text for tok in doc)

    diagnoses = _fuzzy_find(cleaned, DIAGNOSIS_TERMS)
    medications = _fuzzy_find(cleaned, MEDICATION_TERMS)
    procedures = _fuzzy_find(cleaned, PROCEDURE_TERMS)
    dosages = [f"{m.group('drug').strip()} {m.group('dose')} {m.group('freq')}" for m in DOSAGE_RE.finditer(cleaned)]

    return ClinicalEntities(
        diagnoses=diagnoses[:3],
        medications=medications[:5],
        dosages=dosages[:5],
        procedures=procedures[:3],
    )


def extract_dataframe(df: pd.DataFrame, note_col: str = "clinical_note") -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        ents = extract_entities(str(row.get(note_col, "")))
        records.append(
            {
                "patient_id": row.get("patient_id"),
                "extracted_diagnosis": ents.diagnoses[0] if ents.diagnoses else None,
                "extracted_diagnoses": "; ".join(ents.diagnoses),
                "extracted_medications": "; ".join(ents.medications),
                "extracted_dosages": "; ".join(ents.dosages),
                "extracted_procedures": "; ".join(ents.procedures),
            }
        )
    return pd.DataFrame(records)
