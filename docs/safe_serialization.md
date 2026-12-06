# Safe model serialization

Default artifact format is **skops** (`.skops`) with a JSON sidecar that stores:

- SHA-256 of the estimator file
- Non-estimator metadata (`feature_columns`, `training_manifest`, `dataset_sha256`, …)
- Explicit `trusted_types` list for `skops.io.load`

## Loading policy

| Format | Default | Override |
|--------|---------|----------|
| `.skops` | Allowed; hash checked when sidecar present | — |
| `.pkl` / joblib | **Refused** | `--allow-unsafe-pickle` / `EHR_ALLOW_UNSAFE_PICKLE=1` |

## Training

`training.train` writes skops unless `EHR_ALLOW_UNSAFE_PICKLE=1`.

## Predict fail-closed

`POST /v1/predict` loads via `openhealth.safe_serialize`. SHA-256 mismatches return **HTTP 422**.

Research / education only — skops reduces pickle RCE risk; it does not make untrusted files safe to load without reviewing `trusted_types`.
