"""Research-only model integrity / cyber-resilience evaluation helpers.

Detect compromised tabular inputs and measure when a model should refuse to
score under simulated stress. Not a cybersecurity product. Synthetic or demo
data only — never PHI.
"""

from openhealth.resilience.artifact_trust import verify_artifact_against_trust_pack
from openhealth.resilience.bounded_perturb import (
    bounded_linf_feature_attack,
    bounded_linf_stress_test,
)
from openhealth.resilience.evasion import evasion_stress_sweep
from openhealth.resilience.input_guard import (
    AnomalyScreener,
    abstain_by_anomaly,
    evaluate_input_guards,
)
from openhealth.resilience.membership_probe import educational_membership_gap
from openhealth.resilience.poisoning import poisoning_sensitivity
from openhealth.resilience.report import build_resilience_report, write_resilience_report
from openhealth.resilience.suite import run_resilience_suite
from openhealth.resilience.tabular_perturb import tabular_noise_stress_test
from openhealth.resilience.xai_stability import shap_stability_audit

__all__ = [
    "verify_artifact_against_trust_pack",
    "educational_membership_gap",
    "tabular_noise_stress_test",
    "bounded_linf_feature_attack",
    "bounded_linf_stress_test",
    "AnomalyScreener",
    "abstain_by_anomaly",
    "evaluate_input_guards",
    "evasion_stress_sweep",
    "poisoning_sensitivity",
    "shap_stability_audit",
    "run_resilience_suite",
    "build_resilience_report",
    "write_resilience_report",
]
