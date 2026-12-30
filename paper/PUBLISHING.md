# Publishing decision (EHR Risk Framework)

**Locked sequence for NIW + cost:** JOSS paper → arXiv preprint of the same short software manuscript → optional SoftwareX later → BMC MIDM only after upgrades, if prestige is still wanted.

Do **not** submit the current ~8.5k-word `research-paper/manuscript.md` to *BMC Medical Informatics and Decision Making* now. APC is about $3000, the draft is synthetic-only tools/methods, and desk-reject / expensive revision risk is real.

## Why JOSS first

| Criterion | JOSS | BMC MIDM (current draft) |
|-----------|------|--------------------------|
| APC | **$0** | ~$3000 |
| Object of review | Software (matches the named artifact) | Long tools article; editors often want credentialed users or clinical follow-up |
| Authorship | First-author, sole maintainer | Same, but a weaker cost/odds ratio |
| NIW exhibit | Peer-reviewed software paper + DOI, aligned with the endeavor | Same topic, worse spend |

JOSS-ready text: [`joss/paper.md`](../joss/paper.md) (bibliography [`joss/paper.bib`](../joss/paper.bib)).

## What not to do yet

- Do **not** send the long manuscript to BMC MIDM / JAMIA Open as the first shot.
- Do **not** switch the main paper to an imaging conference piece (worse NIW fit: not the named Framework artifact).
- Do **not** add MIMIC or clinical AUCs, named fake users, SaMD/CareSphere language, or device claims.

Keep `research-paper/manuscript.md` as a later **SoftwareX / BMC** candidate after JOSS/arXiv are on the record.

## Zenodo DOI (one primary cite)

Zenodo minted two identifiers for the same deposit family:

| DOI | Role | Use |
|-----|------|-----|
| **10.5281/zenodo.21817238** | **Version DOI** (latest archived record) | **Cite this** in JOSS / arXiv |
| 10.5281/zenodo.21448693 | **Concept DOI** (parent of all versions; used in `CITATION.cff`) | Note as parent; do not treat as a second software |
| 10.5281/zenodo.21499392 | Earlier version record | Historical deposit; not the latest archive |

JOSS will later ask for a tagged release archive at acceptance; that may mint a newer version DOI under the same concept DOI.

## In-repo completion (2026-12-04)

| Deliverable | Status |
|-------------|--------|
| Short JOSS manuscript [`joss/paper.md`](../joss/paper.md) (required sections + AI disclosure + COI) | **Done** |
| Bibliography [`joss/paper.bib`](../joss/paper.bib) | **Done** |
| Citeable PDF [`joss/paper.pdf`](../joss/paper.pdf) (~4 pp) | **Done** |
| `CODE_OF_CONDUCT.md` + community table in `CONTRIBUTING.md` | **Done** |
| Submit pack [`joss/SUBMISSION.md`](../joss/SUBMISSION.md) | **Done** |
| **Full tools manuscript PDF** [`full-manuscript.pdf`](full-manuscript.pdf) | **Done** — not for JOSS |
| Scope honesty (no SaMD / no credentialed AUCs / no invented users) | **Done** |
| Six-month public history (first commits 2026-03-29) | **Met** (as of Dec 2026) |
| arXiv upload of the short PDF | **Human next** (optional parallel) |
| JOSS portal submit | **Submitted** 4 Dec 2026 — [paper record](https://joss.theoj.org/papers/f53424451fd0959f2c5a5fde4fd6a996); review `main` |
| Long BMC draft submit | **Do not** — deferred |

See also [`joss/README.md`](../joss/README.md) and [`joss/SUBMISSION.md`](../joss/SUBMISSION.md).

## JOSS pre-review gates (human)

1. **Six-month public history.** First commits 2026-03-29 → gate cleared after ~2026-09-29. **Ready now.**
2. **Research use evidence.** Developer use (synthetic verification + methods book) is the honest floor. Do not invent external adopters.
3. **Open-source hygiene.** Tests/CI, MIT, docs, CONTRIBUTING, CoC, changelog/releases — in-repo.
4. Submit at [https://joss.theoj.org/papers/new](https://joss.theoj.org/papers/new) · paper path `joss/paper.md` · follow [`joss/SUBMISSION.md`](../joss/SUBMISSION.md).

## arXiv (do not block on JOSS)

Post [`joss/paper.pdf`](../joss/paper.pdf) (or rebuild from `joss/paper.md` with Pandoc/Inara) to arXiv for a **dated public cite** even before JOSS accept. JOSS allows preprints. Likely categories: `cs.LG` or `cs.SE` (endorsement may be required for first-time submitters). Do **not** upload the 8.5k BMC draft as the preprint.

## Optional later

- **SoftwareX** if JOSS is slow and APC is far below BMC.
- **BMC MIDM** only after a real upgrade (governed extract and/or documented teaching use) *and* if prestige is still wanted.

## GlucoTwin (parallel only)

If a GlucoTwin manuscript is submission-ready, submit **for receipt only**. It is not the main NIW paper.
