-- Regional Hospital Treatment Analytics schema
-- Designed for local PostgreSQL deployments (PHI stays on-prem).

CREATE TABLE IF NOT EXISTS patients (
    patient_id      TEXT PRIMARY KEY,
    admit_date      DATE NOT NULL,
    department      TEXT,
    age             INTEGER,
    sex             TEXT,
    length_of_stay  INTEGER,
    acuity          TEXT,
    readmit_30d     SMALLINT DEFAULT 0
);

CREATE TABLE IF NOT EXISTS clinical_extractions (
    patient_id              TEXT PRIMARY KEY REFERENCES patients(patient_id),
    extracted_diagnosis     TEXT,
    extracted_diagnoses     TEXT,
    extracted_medications   TEXT,
    extracted_dosages       TEXT,
    extracted_procedures    TEXT,
    clinical_note           TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_metrics (
    metric_name     TEXT PRIMARY KEY,
    metric_value    DOUBLE PRECISION,
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_patients_dept ON patients(department);
CREATE INDEX IF NOT EXISTS idx_patients_admit ON patients(admit_date);
CREATE INDEX IF NOT EXISTS idx_extractions_dx ON clinical_extractions(extracted_diagnosis);
