## Summary

<!-- 1–3 bullets: what and why -->

During JOSS review, target `main` (1.2.0 line). Later 2.0.0 work belongs on branch `v2.0.0`.

## Checklist

- [ ] Temporal integrity preserved (no post-index features in training paths touched)
- [ ] No PHI / credentialed MIMIC extracts in the PR
- [ ] `PYTHONPATH=. pytest tests/ -m "not e2e" -q` passes
- [ ] README / LIMITATIONS / ARCHITECTURE updated if public surface changed
- [ ] New API route includes tests (happy + 4xx) when applicable

## Test plan

- [ ]
