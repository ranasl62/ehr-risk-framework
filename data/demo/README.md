# Bundled demo datasets

Teaching / CI fixtures only — **not** clinical data and not for patient care.

| File | Role |
|------|------|
| `ehr_data.csv` | Tiny longitudinal demo (~10 patients) for Run demo / smoke tests |
| `sample_ehr.csv` | Legacy tabular sample |
| `predict_features.json` | Schema-aligned feature row for `ehr-ai predict` after longitudinal demo training |

**Your real data** goes in `data/uploads/` via the Datasets page or `ehr-ai ingest` into `data/processed/` (never commit PHI).

Tabular schema sample: `sample_ehr.csv` (`patient_id`, `age`, `glucose`, `blood_pressure`, `cholesterol`, `chronic_disease`). Extra numeric columns are kept. Longitudinal minimum: `patient_id`, `timestamp`, plus `label` or `chronic_disease`.

In the workbench: **Datasets → Browse → “Show bundled demo datasets”** can be turned off so only your imports appear.

Paper-scale synthetic cohort remains under `data/raw/paper_synthetic_cohort.csv` (also tagged as bundled synthetic in the catalog).

Compatibility: `data/raw/ehr_data.csv` and `data/raw/sample_ehr.csv` are symlinks into this folder so older scripts keep working.
