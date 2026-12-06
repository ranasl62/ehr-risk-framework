# Cyber-resilience (research pillar)

**Audience:** methods researchers and instructors evaluating tabular CVD risk models.  
**Not:** hospital cybersecurity, SOC/SIEM, FDA SaMD, or production PHI tooling.

## What this pillar covers

1. Artifact integrity (skops + SHA-256 trust packs)
2. Simulated evasion (ℓ∞ feature budgets) and poisoning (label/feature rates)
3. Input guards (physiological plausibility, Isolation Forest / Mahalanobis)
4. Calibration-aware abstention (`ACCEPT` / `DEFER_TO_CLINICIAN`)
5. SHAP rank stability (Spearman + RBO@k)

## Commands

```bash
PYTHONPATH=. python -m openhealth.cli resilience \
  --artifact model.skops --epsilon-z 0.5 --run-id demo \
  --out reports/resilience_report.json

PYTHONPATH=. python -m openhealth.cli federated-sim --n-sites 3 --epsilon-dp 2.0
```

## API

- `POST /v1/jobs/resilience` (alias of `/v1/jobs/resilience-audit`)
- `GET /v1/resilience/{run_id}`
- `GET /v1/reports/resilience`

## Honesty bar

See [`docs/threat_model.md`](threat_model.md). A green report does **not** certify cyber readiness of an EHR or clinical model in production.
