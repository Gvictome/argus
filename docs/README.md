# ARGUS documentation

**Doing something hands-on? Use the [Quick Start and guides](guides/README.md)** (current as of 2026-11-15).

**Lost? Start at [operations/ACCESS_MAP.md](operations/ACCESS_MAP.md):** machines, URLs, where data lives, where simulations run, and how the parts talk.

Markdown here is the source of truth; `docs/pdf/` holds rendered copies
(`python scripts/build_docs_pdf.py`, `--master`, `--guides`).

| Folder | What is in it | Start with |
|---|---|---|
| [reference/](reference/) | The technical reference, ten sections, current. The master PDF is built from it | [01-system-overview.md](reference/01-system-overview.md) |
| [guides/](guides/) | **Current how-to guides (2026-11-15)**: node setup, Wi-Fi, dashboard, passwords, labeling, federated rounds, daily ops. The October guides are in `archive/guides-2026-10/` | [Quick Start](guides/README.md) |
| [operations/](operations/) | Running it: where everything is, quick start, demo runbook, production FL, Hailo, tunnel, hardware | [ACCESS_MAP.md](operations/ACCESS_MAP.md) |
| [design/](design/) | How the parts are designed and measured: overview, subsystems, federated architecture, threat stage | [OVERVIEW.md](design/OVERVIEW.md) |
| [research/](research/) | Experiments and data: dataset plan, simulations, detector and threat evaluations | [datasets.md](research/datasets.md) |
| [project/](project/) | Proposal, showcase PRD, sprint plan, demo script, daily reports in `reports/` | [reports/](project/reports/) |
| [archive/](archive/) | January-era design docs and the Prometheus voice tool. Kept for history; the reference wins where they disagree | |

## Research

| Doc | Status |
|---|---|
| [datasets.md](research/datasets.md) | Decision 2026-10-12: MEVA replaces CIFAR-10; Stanford Cars + MEVA crops for make; ShanghaiTech for anomaly testing |
| [fine-taxonomy-simulation.md](research/fine-taxonomy-simulation.md) | Done 2026-10-03: 35 features lift FedAvg 0.860 → 0.894; local-only still ahead |
| [detector-comparison.md](research/detector-comparison.md) | Laptop done 2026-10-11; Pi speed still to run |
| [threat-eval.md](research/threat-eval.md) | In progress: weapon test set, download paused |

Team task tracking: [ARGUS roadmap](https://claude.ai/artifact/DVn9kV5xUDup13ohbHnWTJ).
