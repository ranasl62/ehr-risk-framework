# JOSS review notes

This repository’s Journal of Open Source Software submission is:

- Paper: [https://joss.theoj.org/papers/f53424451fd0959f2c5a5fde4fd6a996](https://joss.theoj.org/papers/f53424451fd0959f2c5a5fde4fd6a996)
- Submitted: 4 December 2026
- Review version: **1.2.0**
- Review branch: `main`
- Tag: [`v1.2.0`](https://github.com/ranasl62/ehr-risk-framework/releases/tag/v1.2.0)
- Paper files: [`joss/paper.md`](joss/paper.md) and [`paper/paper.md`](paper/paper.md)

Later development continues on branch [`v2.0.0`](https://github.com/ranasl62/ehr-risk-framework/tree/v2.0.0). That branch is **not** the JOSS review snapshot.

## For reviewers

```bash
git clone https://github.com/ranasl62/ehr-risk-framework.git
cd ehr-risk-framework
# default branch is the JOSS 1.2.0 review line
```

`main` is kept on the 1.2.0 JOSS line so a default clone matches the submitted paper. Tag [`v1.2.0`](https://github.com/ranasl62/ehr-risk-framework/releases/tag/v1.2.0) is the original 4 December 2026 filing snapshot. That tag still contains stale version metadata (`pyproject.toml` 1.0.0, README 1.1.1). Review the current `main` tree.

Hosted demo UI: [https://ehr-risk-framework.larucare.com/](https://ehr-risk-framework.larucare.com/). Hosted API checks: [https://ehr-api.larucare.com/v1/ready](https://ehr-api.larucare.com/v1/ready). The UI host is a split deploy; same-origin `/v1` on the UI hostname is for local Compose only.

Install and test instructions: [`INSTALLATION.md`](INSTALLATION.md) and [`joss/README.md`](joss/README.md).
