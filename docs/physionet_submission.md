# PhysioNet resubmission checklist

Use with the form at [PhysioNet Create Project](https://physionet.org/projects/new/)
and the archive from `scripts/build_physionet_package.sh`.

## Project fields

| Field | Value |
|-------|--------|
| Resource type | **Software** (cannot change later) |
| Title | EHR Risk Framework: Leakage-Aware, Calibrated, Explainable Open Software for EHR Risk Prediction |
| Abstract | Copy the Abstract block in [`../PHYSIONET.md`](../PHYSIONET.md) |
| License | MIT (`LICENSE`) |
| Version | 1.2.0 |

## Content to upload

- Primary: `dist/physionet/ehr-risk-framework-v1.2.0-physionet-YYYYMMDD.zip`
- Optional mirror: same basename `.tar.gz`
- Checksums: sibling `.sha256` / `.MANIFEST.txt`

Do **not** upload:

- The old multi-GB zip (`ehr-risk-framework.zip` in repo root)
- Any MIMIC / PHI CSV
- `.env` or API keys
- Only the website URL without files

## External links (description / project page)

- Docs: https://ehr.larucare.com/
- Demo: https://ehr-risk-framework.larucare.com/
- API: https://ehr-api.larucare.com/
- Code: https://github.com/ranasl62/ehr-risk-framework
- DOI: https://doi.org/10.5281/zenodo.21448693

## Pre-submit checks

- [ ] Extract zip on a clean machine; `docker compose up --build` or `pytest` works
- [ ] `PHYSIONET.md` is inside the archive root folder
- [ ] Synthetic demo data present under `data/demo/`
- [ ] README / INSTALLATION present
- [ ] No `node_modules`, venv, or MIMIC extracts
- [ ] Abstract states research-only + no redistributed restricted EHR data
- [ ] Author location/data policy: this software deposit is **code + synthetic fixtures**, not a U.S. patient dataset (relevant if DOJ geopolicy banner applies)

## Why the previous submission failed

Editorial note was: *not fully developed and no content was uploaded.*  
Live demo URLs alone do not count as a PhysioNet resource. Always attach the zip.
