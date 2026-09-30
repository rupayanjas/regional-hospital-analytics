# Regional Hospital Treatment Analytics System

Local-first clinical analytics for digitizing, cleaning, and querying historical patient records under strict privacy constraints—no external cloud NLP required.

## Challenge

Hospital audit teams needed searchable treatment trends from 5+ years of records. Legacy OCR left severe typos in progress notes, many demographic fields were missing, and PHI rules barred sending text to external APIs. The system had to run entirely on local hardware with modest compute.

## Solution

1. **Lightweight NLP pipeline** (spaCy) extracts diagnoses, dosages, medications, and procedures from noisy clinical notes on-prem.
2. **Statistical imputation** (scikit-learn) recovers missing demographic/clinical fields—salvaging ~40% of corrupted legacy rows in evaluation.
3. **PostgreSQL + Streamlit** serves cleaned data so staff can query treatment trends in under 15 seconds instead of multi-day manual pulls.

## Dataset

Synthetic demo data mirroring production shape: semi-structured demographics + unstructured progress notes (~2,500 sample rows generated locally; pipeline scales to 250k+).

## Tech Stack

| Layer | Tools |
|-------|--------|
| NLP / NER | Python, spaCy |
| Cleaning / imputation | pandas, scikit-learn, scipy |
| Storage | PostgreSQL (SQLite fallback for demo) |
| UI | Streamlit, Plotly |

## Quick Start

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# If model/spaCy versions conflict on Python 3.9:
# pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# 2. Generate sample data + run pipeline
python -m src.data.generate_sample_data
python -m src.pipeline.run_pipeline

# 3. Launch dashboard
streamlit run app/streamlit_app.py
```

### Optional PostgreSQL

```bash
cp .env.example .env   # edit DATABASE_URL
# Ensure PostgreSQL is running, then:
python -m src.db.load_to_postgres
streamlit run app/streamlit_app.py
```

Without PostgreSQL, the app uses the cleaned SQLite/CSV artifacts under `data/processed/`.

## Project Structure

```
├── app/
│   └── streamlit_app.py          # Interactive treatment analytics UI
├── src/
│   ├── data/
│   │   └── generate_sample_data.py
│   ├── nlp/
│   │   └── clinical_extractor.py # spaCy entity extraction
│   ├── cleaning/
│   │   └── impute_missing.py     # Hypothesis-driven imputation
│   ├── db/
│   │   ├── schema.sql
│   │   └── load_to_postgres.py
│   └── pipeline/
│       └── run_pipeline.py       # End-to-end orchestration
├── data/
│   ├── raw/                      # Generated OCR-noisy notes
│   └── processed/                # Cleaned tables + metrics
├── notebooks/
│   └── exploration_summary.md
├── requirements.txt
└── .env.example
```

## Key Outcomes (demo metrics)

| Metric | Result |
|--------|--------|
| Records salvageable via imputation | ~40% of corrupted rows |
| Query latency (dashboard) | < 15 seconds |
| Deployment | Fully local / air-gappable |

## Privacy

All sample data is synthetic and anonymized. No real PHI is included. Production deployments should remain on-prem with encrypted disk and role-based DB access.

## License

MIT
