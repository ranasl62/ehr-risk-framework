# Papers — EHR Risk Framework

Two manuscripts, different lengths and venues:

| Artifact | Length | References | Role |
|----------|--------|------------|------|
| [`../joss/paper.md`](../joss/paper.md) + [`../joss/paper.pdf`](../joss/paper.pdf) | Short JOSS software note | 12 in-text cites | **Submitted** 4 Dec 2026; review `main` / `v1.2.0` |
| [`full-manuscript.pdf`](full-manuscript.pdf) | **≥20 pages** (currently ~30) | **≥30** bib entries (currently 45) | Longer tools/methods article for later SoftwareX / BMC / JAMIA Open |

Source for the long PDF (local/gitignored package): `research-paper/manuscript.md` + `research-paper/references.bib`. Rebuild:

```bash
cd research-paper && FORCE_CHROME_PDF=1 ./build_pdf.sh
cp -f manuscript.pdf ../paper/full-manuscript.pdf
```

Venue lock and APC notes: [`PUBLISHING.md`](PUBLISHING.md).

**Do not** treat the short JOSS PDF as the 20-page paper — use `full-manuscript.pdf`.
