# Threat model (research demo)

**Scope:** Local Docker / optional public research demo of the EHR Risk Framework.  
**Out of scope:** Hospital production EHR, FDA SaMD, SOC/SIEM, ransomware response.

## Assets

- Model artifacts (`model.pkl`, trust pack hashes)
- Demo / synthetic CSV under `data/`
- FastAPI job queue and reports
- Angular workbench (no secrets beyond optional API key)
- Inference-time tabular feature vectors and predicted risk scores (research matrices only)

## Adversaries (relevant)

| Actor | Interest |
|-------|----------|
| Curious internet user | Abuse open demo (DoS, scrape) |
| Malicious uploader | Trick operator into loading untrusted pickle |
| Research peer | Reproduce metrics; should verify hashes |
| Feature manipulator (simulated) | Change individual scores via bounded tabular feature shifts at inference |
| Missingness / omission actor (simulated) | Zero or drop features that matter for a score |
| Data poisoner (simulated, training-time) | Contaminate a fraction of training labels or features before fit |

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
| skops default serialization | `openhealth.safe_serialize` (`.pkl` only with allow-unsafe) |
| Pickle trust warning | `inference/predict.py`, `openhealth.safe_serialize` |
| Resilience audit report | `openhealth.resilience.report` / `resilience/` |
| Physiological plausibility | `preprocessing/plausibility.py` |
| Poison / OOD screener | `preprocessing/poison_guard.py` |
| Abstention decisions | `inference/abstention.py` |
| Percentile input clip (research) | `openhealth.resilience.input_guard` |
| Isolation-forest input anomaly screen | `openhealth.resilience.input_guard.AnomalyScreener` |
| Abstain / refuse-to-score by anomaly | `openhealth.resilience.input_guard.abstain_by_anomaly` |
| Bounded L∞ tabular stress (z-score) | `openhealth.resilience.bounded_perturb` |

## Cyber-resilience of clinical prediction models (v2 extension)

**Intent (research framing):** Detect compromised tabular inputs and measure when a model should refuse to score. This is **model / data-integrity** evaluation for clinical ML artifacts — not network pentesting, intrusion detection, or a medical device.

### In-scope simulated threats (methods)

| ID | Threat | Budget / signal | Repo probe |
|----|--------|-----------------|------------|
| CR-HASH | Tampered or swapped model artifact | SHA-256 vs trust pack | `artifact_trust` |
| CR-NOISE | Unstructured feature noise / drop | Gaussian σ, random zeroing | `tabular_perturb` |
| CR-LINF | Bounded feature manipulation | ε in z-score L∞ units | `bounded_perturb` |
| CR-OOD | Out-of-distribution / corrupted rows | IsolationForest score vs train | `input_guard` |
| CR-ABS | Operator needs a refuse-to-score policy | Keep lowest-anomaly fraction | `abstain_by_anomaly` |
| CR-MEM | Over-memorization hint (toy) | Train vs hold-out score gap | `membership_probe` |

### Explicitly out of scope (unchanged)

- Hospital EHR ransomware, SOC/SIEM, endpoint detection
- FDA SaMD / clinical decision support claims
- Live PHI, production identity systems, or real breach response
- Claiming that resilience reports certify cyber readiness

Attacks and defenses above are **simulated on research matrices**. A green `resilience_report.json` does not mean an EHR or model is safe in production.

## Residual risk

Untrusted pickle remains dangerous by design of `joblib`. Prefer training your own models or verifying trust-pack hashes. For safer interchange, use `openhealth.safe_serialize` helpers when exporting metadata sidecars.

Anomaly screens and abstention improve **evaluation honesty** under simulated corruption; they do not block a determined adversary with write access to features or artifacts, and they must not be run on real patient data in this research tooling path.
