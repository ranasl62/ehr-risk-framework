# Abstention guardrails (research)

Inference can return:

- `ACCEPT` — score returned for research inspection
- `DEFER_TO_CLINICIAN` — model recommends not acting on the score alone

## Signals (combined)

1. Physiological / plausibility findings (`preprocessing/plausibility.py`)
2. Optional OOD / poison flags (`preprocessing/poison_guard.py`)
3. Mid-probability uncertainty band (default 0.4–0.6)

Implemented in `inference/abstention.py` and wired into `inference.predict.predict_row`.

## Important

This is a **methods helper**, not a clinical refuse-to-score gate, not CDS, and not FDA-cleared. Never use on real PHI in this research tooling path without institutional governance outside this repository.
