# Citing this software and obtaining a DOI

Researchers should cite the **software artifact** when they use the EHR Risk Framework pipeline (and cite any future journal paper separately once published).

## Quick cite

1. On GitHub, open this repository → **Cite this repository** (uses [`CITATION.cff`](../CITATION.cff)).
2. Or copy the BibTeX below.

```bibtex
@software{ehr_risk_framework_hossain_2026,
  author       = {Hossain, Md Rana},
  title        = {{EHR Risk Framework}: Leakage-Aware, Calibrated, Explainable Open Software},
  version      = {1.2.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21448693},
  url          = {https://doi.org/10.5281/zenodo.21448693},
  license      = {MIT}
}
```

**DOI (concept / parent of all versions):** [https://doi.org/10.5281/zenodo.21448693](https://doi.org/10.5281/zenodo.21448693) (`10.5281/zenodo.21448693`).  
**DOI (latest archived version record):** [https://doi.org/10.5281/zenodo.21817238](https://doi.org/10.5281/zenodo.21817238) (`10.5281/zenodo.21817238`).

Cite **one** archive in a paper. JOSS/arXiv should use the **version DOI** `10.5281/zenodo.21817238` and mention the concept DOI as parent. Do not present both as separate software products.

The 4 December 2026 Zenodo record metadata lists version `1.1.1`, and the attached archive filename is `ehr-risk-framework-v1.2.0.zip`. GitHub `main` is the JOSS 1.2.0 review line. An earlier deposit remains available at `10.5281/zenodo.21499392`. JOSS may later request a fresh archive of the accepted revision; that deposit would mint a newer version DOI under the same concept DOI. Do **not** invent DOIs.

## Zenodo DOI

This repository is archived on Zenodo:

- **Version DOI (latest record):** [https://doi.org/10.5281/zenodo.21817238](https://doi.org/10.5281/zenodo.21817238)
- **Concept DOI (parent):** [https://doi.org/10.5281/zenodo.21448693](https://doi.org/10.5281/zenodo.21448693)
- **Earlier version record:** [https://doi.org/10.5281/zenodo.21499392](https://doi.org/10.5281/zenodo.21499392)
- JOSS short paper (submitted): [`../joss/paper.md`](../joss/paper.md) · review notes: [`../JOSS.md`](../JOSS.md) · venue: [`../paper/PUBLISHING.md`](../paper/PUBLISHING.md)

Citation metadata lives in [`CITATION.cff`](../CITATION.cff), [`.zenodo.json`](../.zenodo.json), and the README “Cite this repository” section.

For later versions: create a new GitHub Release with Zenodo–GitHub still enabled; Zenodo mints a version DOI while the concept DOI stays stable. Release hygiene: [`release_checklist.md`](release_checklist.md).

## Paper vs software

| Artifact | When to cite |
|----------|----------------|
| This GitHub / Zenodo software DOI | You used the code, Docker images, or the local academic verification pipeline (`make -C research-paper paper-quick`) |
| Future journal article DOI | You rely on the peer-reviewed methods narrative |

Do not treat synthetic verification AUCs in `research-paper/reports/` as clinical performance when citing.

## License

MIT — see [`LICENSE`](../LICENSE). Author metadata: [`AUTHORS.md`](../AUTHORS.md).
