# Security policy (research software)

**EHR Risk Framework is research and education software.** It is **not** a medical device, hospital cybersecurity product, or production PHI platform.

## Supported versions

| Version | Supported |
|---------|-----------|
| 1.0.x   | Yes (best-effort) |

## Threat model (summary)

See [`docs/threat_model.md`](docs/threat_model.md).

| Asset | Risk if misused |
|-------|-----------------|
| Public demo API without `API_KEY` | Open prediction / job endpoints |
| Legacy `joblib` / pickle model files | Arbitrary code execution if loading **untrusted** `.pkl` (refused unless `--allow-unsafe-pickle`) |
| skops artifacts | Safer default; still review `trusted_types` before load |
| CSV uploads | Path abuse if not confined under project data dirs |
| SQL import | Must stay read-only / SELECT allowlist (local research) |

## Hardening for internet-facing demos

1. Set `API_KEY` (operator) and require `X-API-Key` on protected routes.
2. Optional `API_KEY_READONLY` for GET-only viewers; set `EHR_REQUIRE_API_KEY=1` so missing keys fail closed.
3. Set `RATE_LIMIT_PER_MINUTE` (e.g. `60`).
4. Set explicit `CORS_ORIGINS`.
5. Load **only** model artifacts you trained or whose SHA-256 matches the trust pack / registry.
6. Never upload real PHI to the public demo.
7. Review `GET /v1/audit/data-ops` (`reports/data_ops_audit.jsonl`) after imports/deletes/promotes.

Example (`.env`):

```bash
API_KEY=replace-me-operator
API_KEY_READONLY=replace-me-viewer
EHR_REQUIRE_API_KEY=1
RATE_LIMIT_PER_MINUTE=60
CORS_ORIGINS=https://ehr-risk-framework.larucare.com
MAX_UPLOAD_BYTES=536870912
```

## Reporting a vulnerability

Email **support@larucare.com** with steps to reproduce. Do not open a public issue for exploitable defects until a fix is available.

## Research-only cyber-resilience tools

Optional evaluation helpers live under `openhealth.resilience`:

- Artifact hash checks against trust packs
- Tabular noise / feature-drop stress and bounded L∞ (z-score) feature shifts
- Isolation-forest input anomaly screening and abstain / refuse-to-score coverage
- Educational membership-inference score-gap probes

Use **synthetic or demo** data only. They are **not** penetration testing, IDS, SaMD, or hospital cybersecurity, and must not be run on real patient data. See [`docs/threat_model.md`](docs/threat_model.md) (v2 cyber-resilience extension).
