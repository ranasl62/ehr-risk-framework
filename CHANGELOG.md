# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### JOSS review line

- Restored `main` to the submitted 1.2.0 review snapshot; later 2.0.0 work remains on branch `v2.0.0`
- Aligned package version metadata and reviewer docs with the JOSS 1.2.0 paper
- Added `JOSS.md` reviewer notes and `DISCLAIMER.md` (research-only scope and AI-assistance statement)
- Fixed `ehr-ai compare --task diabetes` so it uses the task dataset and index-time settings
- Documented the latest Zenodo version DOI and pointed JOSS reviewers at default branch `main`
- Hosted demo UI calls the live API host; API images train the demo model when `model.pkl` is missing
- API startup recovers a missing demo model even when the process starts with `uvicorn`
- README and API docs predict examples use the longitudinal demo schema
- `ehr-ai predict --json` accepts long inline JSON payloads and `data/demo/predict_features.json`
- `ehr-ai benchmark --mode real` no longer inherits `source_type: synthetic` from the default config
- PhysioNet notes and JOSS reviewer notes now point at software 1.2.0, GitHub `main`, and the live API host
- Added a deterministic test so heavy-job serialization stays inside the 100% coverage gate
- Isolated compare runs so tests no longer overwrite `reports/model_comparison.json` with pytest temp paths
- Results tables and comparison charts show `n/a` when ROC/PR-AUC is undefined
- `ehr-ai doctor` reports whether the Docker daemon is actually reachable
- Reviewer docs now warn that tag `v1.2.0` still contains stale version metadata

### Trust / security / fairness

- `SECURITY.md` + `docs/threat_model.md`; demo hardening notes in `.env.example`
- `openhealth.safe_serialize` — pickle warnings, SHA-256 sidecar, checked load
- `openhealth.resilience` — artifact hash verify, tabular noise stress, educational membership probe
- Jobs/API: `POST /v1/jobs/resilience-audit`, `GET /v1/reports/resilience`; CLI `ehr-ai resilience`
- Fairlearn bridge (`fairness/fairlearn_bridge.py`) + group calibration table; fairness job uses bridge
- Packaging: `pyproject.toml`, pinned `requirements.txt`, extras `[fairness]` / `[sql]` / `[lightgbm]`
- Trust pack includes `resilience_report.json` / `fairness_report.json`
- CI: resilience CLI smoke + dedicated **e2e** job (`tests/test_e2e_features.py` incl. fairness+resilience)

### Benchmarking and real data

- Config-driven local benchmark (`config/benchmark.yaml`, `ehr-ai benchmark` / `make benchmark`) with patient-level train/val/test splits, AUROC/AUPRC/F1/precision/recall/specificity/Brier/ECE, confusion matrices, optional bootstrap CIs and subgroup slices, JSON/CSV/plots under `reports/benchmark/`
- Honest data modes: `synthetic` (bundled demo), `public` (UCI Heart / Pima, downloaded on demand), `real` (user CSV / MIMIC extract). Real mode never silently uses demo files
- `ehr-ai ingest` / `scripts/ingest_real_csv.py` validate schema and write `data/processed/` (gitignored)
- Hold-out metrics now include specificity, NPV, and a confusion matrix; tabular training median-imputes missing values

## [1.2.0] — 2026-12-04

### JOSS release

- Model-resilience jobs (artifact checksum verify, tabular noise stress, educational membership probe)
- Trust packs, filesystem registry with rollback, drift/multi-site helpers, cohort scoring surfaces
- JOSS paper pack (`joss/paper.md`), Code of Conduct, community guidelines in CONTRIBUTING
- Version aligned for JOSS submission

## [1.1.1] — 2026-08-06

### PhysioNet packaging

- Version bump for PhysioNet software resubmission
- `PHYSIONET.md` submission fields and lean deposit builder (`scripts/build_physionet_package.sh`)
- Research workbench polish: wizard tours, SHAP safety, ROC/PR/calibration curves UX, analytics export, trust packs

## [1.0.0] — 2026-07-19

### Framework

- Working package `openhealth` with CLI `ehr-ai` (`start`, `train`, `doctor`, …)
- Task YAML presets under `tasks/` (diabetes, heart failure, custom)
- Dataset health checks, schema map-preview/import, Config Center (`config/workspace.yaml`)
- Named experiment runs under `reports/runs/` with promote-to-active
- Multi-model compare, leakage audit, SHAP, fairness job paths
- Thin OMOP / FHIR subset adapters; clinical-research worklist prototype
- Honest scope docs: `LIMITATIONS.md`, `WHY_THIS_FRAMEWORK.md`

### Product surface

- **Primary UI:** Angular researcher workbench (`web/`) — Streamlit legacy UI removed
- FastAPI researcher/framework routes
- Docker Compose one-command stack (UI :8080, API :8000)
- Downloadable results ZIP; academic verification via local `research-paper/` package (`make -C research-paper paper-quick`)

### Ops / data

- Synthetic software-verification track under local-only `research-paper/reports/` (package is gitignored)
- MIMIC lock path: `make -C research-paper mimic-lock` + `docs/mimic_lock_checklist.md` (credentialed extract required; never commit PHI)
- Citation metadata: `CITATION.cff`

### Quality

- Expanded pytest coverage (API, adapters, jobs, schema map, CLI edges)
- CI: train, leakage audit, temporal split, group CV, Docker smoke
