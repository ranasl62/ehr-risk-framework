"""Setuptools entry (delegates metadata to pyproject.toml when present)."""

from pathlib import Path

from setuptools import find_packages, setup

_ROOT = Path(__file__).resolve().parent
_req = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
_install_requires = [
    line.strip()
    for line in _req.splitlines()
    if line.strip() and not line.startswith("#") and not line.startswith("-")
]
_readme = (_ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="ehr-chronic-disease-risk-prediction-system",
    version="2.0.0",
    description="Leakage-aware EHR clinical prediction research framework (OpenHealth working package)",
    long_description=_readme,
    long_description_content_type="text/markdown",
    author="Md Rana Hossain",
    author_email="support@larucare.com",
    url="https://github.com/ranasl62/ehr-risk-framework",
    project_urls={
        "Source": "https://github.com/ranasl62/ehr-risk-framework",
        "Issues": "https://github.com/ranasl62/ehr-risk-framework/issues",
        "Documentation": "https://ehr.larucare.com/",
        "Why": "https://github.com/ranasl62/ehr-risk-framework/blob/main/WHY_THIS_FRAMEWORK.md",
        "Limitations": "https://github.com/ranasl62/ehr-risk-framework/blob/main/LIMITATIONS.md",
        "Security": "https://github.com/ranasl62/ehr-risk-framework/blob/main/SECURITY.md",
    },
    license="MIT",
    license_files=["LICENSE"],
    packages=find_packages(exclude=["notebooks", "data", "tests", "web", "docs", "research-paper"]),
    python_requires=">=3.10",
    install_requires=_install_requires,
    extras_require={
        "fairness": ["fairlearn>=0.10"],
        # SQLAlchemy is also a core install_requires; extras keep older docs working.
        "sql": ["SQLAlchemy>=2.0"],
        "lightgbm": ["lightgbm>=4.0"],
    },
    entry_points={
        "console_scripts": [
            "ehr-ai=openhealth.cli:main",
        ],
    },
    keywords=[
        "ehr",
        "electronic-health-records",
        "calibration",
        "shap",
        "temporal-leakage",
        "clinical-ml",
        "fairness",
        "openhealth",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
)
