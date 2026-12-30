# EHR Risk Framework

[![CI](https://github.com/ranasl62/ehr-risk-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/ranasl62/ehr-risk-framework/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.0-informational.svg)](CHANGELOG.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21448693.svg)](https://doi.org/10.5281/zenodo.21448693)
[![Docs](https://img.shields.io/badge/docs-ehr.larucare.com-2a6b5a)](https://ehr.larucare.com/)
[![Live demo](https://img.shields.io/badge/demo-ehr--risk--framework.larucare.com-2a6b5a)](https://ehr-risk-framework.larucare.com/)

**An open-source framework for leakage-safe, calibrated, explainable, and cyber-resilient EHR / CVD risk prediction (research).**

Leakage-aware **clinical machine learning** workbench for research and education: temporal splits, leakage audits, Brier/ECE calibration, SHAP, skops artifact integrity, cyber-resilience stress tests, FastAPI + Angular + Docker.  
Default demos cover chronic-disease-style and CVD task presets (`tasks/cvd_*.yaml`); any binary outcome with an index time and horizon can use the same pipeline.  
Package `openhealth` · CLI `ehr-ai` · version **2.0.0**.

> **Later development branch.** This is **2.0.0** work. JOSS review uses default branch [`main`](https://github.com/ranasl62/ehr-risk-framework) and tag [`v1.2.0`](https://github.com/ranasl62/ehr-risk-framework/releases/tag/v1.2.0). Reviewer notes on `main`: [`JOSS.md`](https://github.com/ranasl62/ehr-risk-framework/blob/main/JOSS.md).

> **For research and education only.** Outputs are not clinical recommendations and are not intended for patient care. We are working toward broader general-purpose use in the future.

**Website:** [https://ehr.larucare.com/](https://ehr.larucare.com/) · **Live demo:** [https://ehr-risk-framework.larucare.com/](https://ehr-risk-framework.larucare.com/) · **Maintainer:** Md Rana Hossain · **Contact:** [support@larucare.com](mailto:support@larucare.com) · [LinkedIn](https://www.linkedin.com/in/mdranahossain/)

> **Live demo note:** Free demo server — it may be slow. Check it with a small amount of data. For larger workloads or freer experimentation, run locally or on your own server.

## What problem does this solve?

Ad-hoc notebooks often skip index-time integrity, calibration, and reproducible audits—so EHR risk models look strong until honest temporal evaluation. This framework gives labs and courses a **shared, leakage-aware loop**: ingest → train → audit → calibrate → explain → serve (research API).

| Doc | Link |
|-----|------|
| **Documentation website** | [ehr.larucare.com](https://ehr.larucare.com/) (source [`docs/`](docs/)) |
| **How it works (A–Z)** | [Guide with screenshots](https://ehr.larucare.com/guide/) |
| **Live demo (workbench)** | [ehr-risk-framework.larucare.com](https://ehr-risk-framework.larucare.com/) — free demo server; may be slow; use small data (or run locally for larger workloads) |
| **Live API** | [ehr-api.larucare.com](https://ehr-api.larucare.com/) |
| Blog / tutorials | [Prevent data leakage](https://ehr.larucare.com/blog/prevent-data-leakage-clinical-ai/) · [Risk model quickstart](https://ehr.larucare.com/blog/ehr-risk-prediction-quickstart/) |
| Compare / alternatives | [vs notebooks](https://ehr.larucare.com/compare/vs-ad-hoc-notebooks/) · [vs opaque AutoML](https://ehr.larucare.com/alternatives/opaque-clinical-automl/) |
| Architecture | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| Cyber-resilience | [`docs/cyber_resilience.md`](docs/cyber_resilience.md) · [`docs/safe_serialization.md`](docs/safe_serialization.md) · [`docs/abstention_guardrails.md`](docs/abstention_guardrails.md) · [`docs/threat_model.md`](docs/threat_model.md) |
| Research workflow | [`docs/RESEARCH_WORKFLOW.md`](docs/RESEARCH_WORKFLOW.md) · [`docs/GAP_CLOSURES.md`](docs/GAP_CLOSURES.md) |
| Install | [`INSTALLATION.md`](INSTALLATION.md) |
| PhysioNet deposit | [`PHYSIONET.md`](PHYSIONET.md) · build: `scripts/build_physionet_package.sh` |
| Data | [`DATA_GUIDE.md`](DATA_GUIDE.md) · teaching fixtures in `data/demo/` |
| Why / limits | [`WHY_THIS_FRAMEWORK.md`](WHY_THIS_FRAMEWORK.md) · [`LIMITATIONS.md`](LIMITATIONS.md) |
| SEO checklist | [`docs/SEO_PLAYBOOK.md`](docs/SEO_PLAYBOOK.md) |
| Cite | [`CITATION.cff`](CITATION.cff) · [`docs/citing_and_doi.md`](docs/citing_and_doi.md) |

### Alternatives (short)

Prefer this workbench when you need shared tasks, leakage audits, and calibration reports. Prefer raw notebooks for one-off EDA. Prefer credentialed hospital systems—not this repo—for patient care. See [compare](https://ehr.larucare.com/compare/vs-ad-hoc-notebooks/) and [limits](https://ehr.larucare.com/limits/).

---

## 5-minute trust demo (hero path)

```bash
git clone https://github.com/ranasl62/ehr-risk-framework.git
cd ehr-risk-framework
pip install -e .
PYTHONPATH=. python -m training.train --format longitudinal --data data/raw/ehr_data.csv --model logreg --split-by-patient
# Default artifact is model.skops (+ SHA-256 sidecar); legacy .pkl needs --allow-unsafe-pickle
PYTHONPATH=. python scripts/leakage_audit.py --artifact model.skops
PYTHONPATH=. python -m openhealth.cli resilience --artifact model.skops --epsilon-z 0.5 --out reports/resilience_report.json
# Optional fairness (Fairlearn if installed): POST /v1/jobs/fairness or scripts/fairness_report.py
```

Teaching leaky contrast: `tasks/teaching_leaky_contrast.yaml` + `data/demo/`.  
Security notes for demos: [`SECURITY.md`](SECURITY.md) · threat model: [`docs/threat_model.md`](docs/threat_model.md).

## 5-minute start — Docker (recommended)

### Build from source

```bash
git clone https://github.com/ranasl62/ehr-risk-framework.git
cd ehr-risk-framework
docker compose up --build
# detached: make researcher-up-d
# stop:     docker compose down   # or: make researcher-down
```

### Pull published images (no local build)

Images are on **Docker Hub** (public):

```bash
docker pull ranasl62/ehr-risk-api:latest
docker pull ranasl62/ehr-risk-web:latest
```

Then clone and run Compose (bind-mounts still need the repo tree):

```bash
git clone https://github.com/ranasl62/ehr-risk-framework.git
cd ehr-risk-framework
docker compose -f docker-compose.yml -f docker-compose.publish.yml pull
docker compose -f docker-compose.yml -f docker-compose.publish.yml up
# or: make researcher-up-pull
```

| Image | Default ref | Hub |
|-------|-------------|-----|
| API / prepare / train | `ranasl62/ehr-risk-api:latest` | [hub.docker.com/r/ranasl62/ehr-risk-api](https://hub.docker.com/r/ranasl62/ehr-risk-api) |
| Angular workbench | `ranasl62/ehr-risk-web:latest` | [hub.docker.com/r/ranasl62/ehr-risk-web](https://hub.docker.com/r/ranasl62/ehr-risk-web) |

Docs: [`docs/docker-images/`](docs/docker-images/) · [`docs/quickstart/`](docs/quickstart/).

Override with `IMAGE_API` / `IMAGE_WEB` in `.env` (see [`.env.example`](.env.example)). Still clone the repo — Compose bind-mounts `.` so `data/`, `reports/`, and `model.pkl` persist on the host.

Optional: `cp .env.example .env` (set `API_KEY` / `API_KEY_READONLY`, ports). GPU / overrides: `cp docker-compose.override.example.yml docker-compose.override.yml`.

| Service | URL | Local build | Published |
|---------|-----|-------------|-----------|
| Angular workbench | http://127.0.0.1:8080 | `ehr-risk-web:local` | `ranasl62/ehr-risk-web` |
| API + OpenAPI | http://127.0.0.1:8000/docs (also http://127.0.0.1:8080/api-docs) | `ehr-risk-api:local` | `ranasl62/ehr-risk-api` |
| Results ZIP | http://127.0.0.1:8000/v1/reports/download.zip | — | — |
| **Docs website** | [ehr.larucare.com](https://ehr.larucare.com/) ([`docs/`](docs/)) | — | — |
| **Live demo** | [ehr-risk-framework.larucare.com](https://ehr-risk-framework.larucare.com/) (free; may be slow — prefer small data) | — | — |
| **Live API** | [ehr-api.larucare.com](https://ehr-api.larucare.com/) | — | — |

**First loop:** Datasets (bundled teaching demos + health) → Train → Results / Analytics → Predict.  
Full research sequence (wizard, trust pack, leakage, external/multi-site validate, drift, registry, analysis pack, ROC/PR/calibration curves, ZIP/methods, cohort scoring): [`docs/RESEARCH_WORKFLOW.md`](docs/RESEARCH_WORKFLOW.md). Real-use gap status: [`docs/REAL_USE_GAPS.md`](docs/REAL_USE_GAPS.md).
Teaching fixtures are `data/demo/ehr_data.csv` (default longitudinal Train path) and `data/demo/sample_ehr.csv`; legacy `data/raw/` references resolve as compatibility fallbacks.
Demo CSVs only — no PHI. **For research and education only.** Outputs are not clinical recommendations and are not intended for patient care. We are working toward broader general-purpose use in the future.

**Stop / clean:** `docker compose down` · `docker compose down --rmi local` (also drop local images).

Task presets: [`tasks/`](tasks/). Install notes: [`INSTALLATION.md`](INSTALLATION.md). Architecture: [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## How this framework helps

| Pain | Framework response |
|------|-------------------|
| Future data leaking into features | Index/horizon truncation + leakage audit job |
| Uncalibrated probabilities | Isotonic calibration + Brier / ECE |
| Opaque tree models | SHAP in API and UI |
| Notebook-only workflows | Docker + Angular + task YAML + results ZIP |
| Unclear product boundaries | [`LIMITATIONS.md`](LIMITATIONS.md) |

If you use this project, please email feedback or open a GitHub issue — details in [`docs/HOW_IT_HELPS.md`](docs/HOW_IT_HELPS.md).

---

## What you can do

- Train logistic regression, random forest, or XGBoost on longitudinal or tabular demo data
- Import BYO CSV (with column mapping), optional SQL / thin OMOP·FHIR adapters
- Run a reproducible multi-model **benchmark** (`ehr-ai benchmark`) with clinical ML metrics and disk artifacts
- Point the same pipeline at **real** extracts (`EHR_DATA_MODE=real`) or public tables (`--mode public`) without mixing them up with demo data
- Run dataset health, multi-model compare, named experiment runs
- Hide bundled demos, browse dataset rows, or delete selected allowed datasets (idempotent if a selected file is already absent)
- Export metrics, audits, and figures; call `POST /v1/predict` with schema-aligned features
- Review light HPO as a best-trial card and trial table, with unavailable metrics rendered as `n/a`
- Customize UI theme/density and train defaults in Config Center

Software verification metrics (synthetic, not clinical) live under the local-only
`research-paper/` package: `make -C research-paper paper-quick` → `research-paper/reports/`.
Credentialed MIMIC (local only): [`docs/mimic_lock_checklist.md`](docs/mimic_lock_checklist.md).

---

## Stack at a glance

```text
Data ingest → health → task YAML → multi-window features → train/compare
    → leakage / SHAP / fairness → FastAPI + Angular
```

| Area | Paths |
|------|--------|
| Framework | `openhealth/`, `tasks/`, `config/` |
| ML | `training/`, `feature_engineering/`, `models/` |
| API / jobs | `api/` |
| UI | `web/` (Angular workbench) |
| Trust scripts | `scripts/leakage_audit.py`, `explain_shap.py`, … |

---

## Screenshots

| Home | Datasets | Train | Results |
|------|----------|-------|---------|
| ![Home](docs/media/01_home_checklist.png) | ![Datasets](docs/media/02_datasets_health.png) | ![Train](docs/media/04_train_compare.png) | ![Results](docs/media/05_results_zip.png) |

| Analytics | Predict | Config | OpenAPI |
|-----------|---------|--------|---------|
| ![Analytics](docs/media/08_analytics_dashboard.png) | ![Predict](docs/media/06_predict_banner.png) | ![Config](docs/media/03_config_center.png) | ![OpenAPI](docs/media/07_api_docs.png) |

Full UI tour: [`docs/workbench/`](docs/workbench/). Refresh: `bash scripts/capture_docs_website_screenshots.sh`.

---

## Development

```bash
pip install -r requirements.txt && pip install -e .
PYTHONPATH=. pytest tests/ -m "not e2e" -q
cd web && npm install && npm start   # UI :4200 → API :8000
# optional browser smoke (UI must be up): cd web && npm i -D @playwright/test && npm run e2e:install && npm run e2e
```

### Benchmark (local, reproducible)

Default config uses the bundled **synthetic** paper cohort (or the tiny demo fallback) and labels every artifact as software verification — not clinical performance.

```bash
make benchmark-light          # logreg smoke → reports/benchmark/light
make benchmark                # logreg + random forest + XGBoost → reports/benchmark/<run_id>
# equivalent:
ehr-ai benchmark --config config/benchmark.yaml
ehr-ai benchmark --light --models logreg
```

Leaderboard and plots: `reports/benchmark/<run_id>/leaderboard.csv`, `summary.json`, `plots/`.

### Real and public data

```bash
# Your extract (fails closed if the file is missing or is a bundled demo)
ehr-ai ingest --input /path/to/cohort.csv --out data/processed/cohort.csv --format longitudinal
EHR_DATA_MODE=real EHR_DATA_PATH=data/processed/cohort.csv ehr-ai benchmark --mode real --data data/processed/cohort.csv

# Public research tables (downloaded on demand, cached under data/processed/public/)
ehr-ai benchmark --mode public --dataset uci_heart
ehr-ai benchmark --mode public --dataset pima_diabetes
```

Schema, env vars, and MIMIC: [`DATA_GUIDE.md`](DATA_GUIDE.md) · [`docs/mimic_extract_splits_runbook.md`](docs/mimic_extract_splits_runbook.md).

```bash
make train                    # demo longitudinal logreg
make evaluate
# predict against model.pkl (feature names must match the trained schema)
ehr-ai predict --json '{"age": 55, "glucose": 130}'
```

Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md). Conduct: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Authors: [`AUTHORS.md`](AUTHORS.md).

---

## Cite this repository

If you use this software in research, teaching, or a methods pipeline, please cite it.

**Preferred:** GitHub → **Cite this repository** (reads [`CITATION.cff`](CITATION.cff)).

```bibtex
@software{ehr_risk_framework_hossain_2026,
  author       = {Hossain, Md Rana},
  title        = {{EHR Risk Framework}: Leakage-Aware, Calibrated, Explainable Open Software},
  version      = {1.1.1},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21448693},
  url          = {https://doi.org/10.5281/zenodo.21448693},
  license      = {MIT}
}
```

**DOI:** [https://doi.org/10.5281/zenodo.21448693](https://doi.org/10.5281/zenodo.21448693) (concept / parent) · version record [10.5281/zenodo.21499392](https://doi.org/10.5281/zenodo.21499392) · details: [`docs/citing_and_doi.md`](docs/citing_and_doi.md).  
JOSS short paper (draft): [`joss/paper.md`](joss/paper.md) · venue: [`paper/PUBLISHING.md`](paper/PUBLISHING.md).

---

## License & disclaimer

[MIT](LICENSE). For research and education only. Outputs are not clinical recommendations and are not intended for patient care. We are working toward broader general-purpose use in the future. You are responsible for PHI, IRB/DUA, and PhysioNet rules when using real data.

**AI assistance:** Cursor was used in this project for drafting, editing, and routine code or documentation maintenance. The maintainer reviewed those outputs and remains responsible for the software, documentation, and claims.
