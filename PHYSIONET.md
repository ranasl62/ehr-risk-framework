# PhysioNet software deposit — EHR Risk Framework

**Resource type:** Software  
**Version:** 1.1.1  
**License:** MIT  
**DOI (Zenodo):** [10.5281/zenodo.21448693](https://doi.org/10.5281/zenodo.21448693)  
**Source:** <https://github.com/ranasl62/ehr-chronic-disease-risk-prediction>  
**Docs:** <https://ehr.larucare.com/>  
**Live demo:** <https://ehr-risk-framework.larucare.com/>  
**API:** <https://ehr-api.larucare.com/>  
**Contact:** support@larucare.com · Md Rana Hossain (Maharishi International University)

---

## Copy into PhysioNet “Create New Project”

### Resource type

**Software** (do not select Dataset)

### Title

```
EHR Risk Framework: Leakage-Aware, Calibrated, Explainable Open Software for EHR Risk Prediction
```

### Abstract

```
EHR Risk Framework is open research software for building, auditing, and serving binary
risk-prediction models from longitudinal electronic health record (EHR)–style event tables.
It is designed for research and education, not for clinical care or regulated decision-making.

The package provides a reusable pipeline that emphasizes temporal integrity and trustworthy
evaluation: index-time / horizon-aware feature construction, train–validate–test temporal
splits, leakage audits, multi-model comparison (logistic regression, random forest, XGBoost,
optional LightGBM), probability calibration (isotonic) with Brier score and expected
calibration error (ECE), SHAP-based explainability, exploratory fairness summaries, and
exportable evaluation packs (JSON / ZIP). A FastAPI research API and Angular workbench
support dataset health checks, schema mapping, configuration, training jobs, analytics, and
prediction for de-identified or synthetic data. Docker Compose enables one-command local
reproduction; published container images are available on Docker Hub.

This deposit ships source code, documentation, unit/integration tests, task YAML presets,
and synthetic teaching datasets for offline verification. Restricted EHR corpora such as
MIMIC-IV are not redistributed; credentialed users may connect their own extracts under the
applicable data use agreements. Outputs are research probabilities only and are not clinical
recommendations.

Homepage: https://ehr.larucare.com/
Live demo: https://ehr-risk-framework.larucare.com/
Citation metadata: CITATION.cff
Zenodo DOI: 10.5281/zenodo.21448693
```

---

## What is in this package

| Path | Role |
|------|------|
| `openhealth/` | Framework package and CLI (`ehr-ai`) |
| `api/` | FastAPI research API |
| `web/` | Angular researcher workbench (source; run `npm install`) |
| `training/`, `models/`, `feature_engineering/`, `preprocessing/` | ML pipeline |
| `explainability/`, `fairness/`, `inference/`, `monitoring/` | Trust / report jobs |
| `tasks/` | Task YAML presets (diabetes, heart failure, custom, …) |
| `data/demo/`, `data/raw/` | Synthetic / teaching CSVs only |
| `tests/` | Automated tests |
| `docs/` | Documentation site source + guides |
| `Dockerfile`, `docker-compose*.yml` | Local / reproducible deploy |
| `INSTALLATION.md`, `README.md`, `ARCHITECTURE.md` | Install and design docs |
| `LICENSE`, `CITATION.cff`, `LIMITATIONS.md` | Legal, citation, scope |

**Not included (by design):** Python venvs, `node_modules`, trained `*.pkl` weights, PHI,
MIMIC extracts, local academic drafts under `research-paper/` / `book/`, large self-zips.

---

## Quick start (reviewers)

```bash
# From the extracted package root
docker compose up --build
# UI  http://localhost:8080
# API http://localhost:8000/docs
```

Or:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
PYTHONPATH=. pytest tests/ -m "not e2e" -q
ehr-ai doctor
```

Full install notes: [`INSTALLATION.md`](INSTALLATION.md).

---

## Intended use and limitations

- **Use:** Research prototypes, methods teaching, reproducible leakage/calibration workflows.
- **Do not use:** Diagnosis, treatment, triage, or production clinical decision support without
  institutional governance and regulatory pathway.
- Full scope: [`LIMITATIONS.md`](LIMITATIONS.md), [`WHY_THIS_FRAMEWORK.md`](WHY_THIS_FRAMEWORK.md).

---

## How to upload on PhysioNet

1. Create project → **Software** → paste **Title** and **Abstract** above.
2. Upload the archive produced by `scripts/build_physionet_package.sh`
   (e.g. `dist/physionet/ehr-risk-framework-v1.1.1-physionet-*.zip`).
3. Confirm license (MIT), authors, and that no restricted U.S. patient data files are included.
4. Optionally link homepage, GitHub, Zenodo DOI, and live demo in project metadata/description.
5. Submit for editorial review within 180 days of project creation.

---

## Citation

See [`CITATION.cff`](CITATION.cff). Prefer the Zenodo DOI when citing the software release.
