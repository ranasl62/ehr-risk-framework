# JOSS paper — EHR Risk Framework

Diamond open access (**$0 APC**). Software is the contribution.

| File | Role |
|------|------|
| [`paper.md`](paper.md) | JOSS manuscript (required sections) |
| [`paper.bib`](paper.bib) | Bibliography |
| [`paper.pdf`](paper.pdf) | Preview PDF (Pandoc) |
| [`SUBMISSION.md`](SUBMISSION.md) | **Submit checklist + form fields** |
| [`../paper/PUBLISHING.md`](../paper/PUBLISHING.md) | Venue strategy |

## Cite the archive

Latest version DOI **10.5281/zenodo.21817238** · Concept DOI **10.5281/zenodo.21448693**

## Submit now

1. Confirm checklist in [`SUBMISSION.md`](SUBMISSION.md).  
2. Open https://joss.theoj.org/papers/new  
3. Repository: `https://github.com/ranasl62/ehr-risk-framework` · paper path: `joss/paper.md`  
4. Optional: arXiv the short [`paper.pdf`](paper.pdf) in parallel.

**Not for JOSS:** the long [`../paper/full-manuscript.pdf`](../paper/full-manuscript.pdf) (≥20 pages).

## Preview PDF

```bash
pandoc paper.md -o paper.pdf --citeproc --bibliography=paper.bib -V geometry:margin=1in
```

## Review snapshot

JOSS review uses default branch `main`. See [`../JOSS.md`](../JOSS.md). Later work is on branch `v2.0.0`.

## Repo hygiene for reviewers

- License: `LICENSE` (MIT)  
- Contribute / support / issues: `CONTRIBUTING.md`  
- Conduct: `CODE_OF_CONDUCT.md`  
- Install + examples: `README.md`  
- Tests: `PYTHONPATH=. pytest tests/ -m "not e2e" -q`  
- CI: GitHub Actions `ci.yml`  
