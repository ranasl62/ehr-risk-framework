"""Top-level cyber-resilience package (re-exports openhealth.resilience suite).

Research / education evaluation helpers only — not a cybersecurity product.
"""

from openhealth.resilience.evasion import evasion_stress_sweep, linf_perturb
from openhealth.resilience.poisoning import feature_corrupt, label_flip, poisoning_sensitivity
from openhealth.resilience.suite import run_resilience_suite, write_suite_report
from openhealth.resilience.xai_stability import rank_biased_overlap, shap_stability_audit

__all__ = [
    "evasion_stress_sweep",
    "linf_perturb",
    "label_flip",
    "feature_corrupt",
    "poisoning_sensitivity",
    "shap_stability_audit",
    "rank_biased_overlap",
    "run_resilience_suite",
    "write_suite_report",
]
