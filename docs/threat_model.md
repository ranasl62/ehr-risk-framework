# Threat model (research demo)

**Scope:** Local Docker / optional public research demo of the EHR Risk Framework.  
**Out of scope:** Hospital production EHR, FDA SaMD, SOC/SIEM, ransomware response.

## Assets

- Model artifacts (`model.pkl`, trust pack hashes)
- Demo / synthetic CSV under `data/`
- FastAPI job queue and reports
- Angular workbench (no secrets beyond optional API key)

## Adversaries (relevant)

| Actor | Interest |
|-------|----------|
| Curious internet user | Abuse open demo (DoS, scrape) |
| Malicious uploader | Trick operator into loading untrusted pickle |
| Research peer | Reproduce metrics; should verify hashes |

## Controls in this repo

| Control | Location |
|---------|----------|
| Operator / viewer API keys | `api/security.py` (`API_KEY`, `API_KEY_READONLY`, `EHR_REQUIRE_API_KEY`) |
| Body size + rate limit | `api/production_middleware.py` (`MAX_BODY_BYTES` / `MAX_UPLOAD_BYTES`) |
| CORS allow-list | `api/cors_config.py` |
| Artifact SHA-256 in trust pack | `openhealth/trust_pack.py` |
| Registry checksum + rollback | `openhealth/registry.py`, `POST /v1/registry/rollback` |
| Data-ops audit log | `openhealth/data_audit.py`, `GET /v1/audit/data-ops` |
| Hash verify before load | `openhealth.resilience.artifact_trust` |
| Pickle trust warning | `inference/predict.py`, `openhealth.safe_serialize` |
| Resilience audit report | `openhealth.resilience.report` |

## Residual risk

Untrusted pickle remains dangerous by design of `joblib`. Prefer training your own models or verifying trust-pack hashes. For safer interchange, use `openhealth.safe_serialize` helpers when exporting metadata sidecars.
