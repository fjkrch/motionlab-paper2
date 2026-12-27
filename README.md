# MotionLab Paper 2

**When wider temporal access reverses the response of sequence generators to noise covariance**

This repository contains the analysis code and compact measurements for manuscript V6. It tests what happens when a trained sequence generator can read more time positions while its weights remain fixed.

[Run the analysis](#run-the-analysis) · [Data dictionary](docs/DATA.md) · [Experiment chronology](analysis/revision/chronology/Chronology.md) · [Results by direction](analysis/revision/results/directions.csv)

## What changes when the mask opens?

We compare two Gaussian noise distributions with equal expected first- and third-difference energies. For the reference perturbation **H**, the smooth target shows a reversal in all eight configurations. The model produces rougher output under one noise distribution at radius 1 and under the other at radius 8. On the alternating target, both responses remain negative.

The reference direction was explored during development. We separately counted reversals on 100 other covariance directions. Each configuration combines an operator, a training objective and a wide-mask training frequency. We average each signed response across 24 paired training seeds.

| Criterion on 100 additional directions | Smooth | Alternating |
|---|---:|---:|
| At least one configuration reverses | 72 | 48 |
| Mean responses reverse after pooling configurations | 29 | 16 |
| All eight configurations reverse | 4 | 4 |
| All eight retain the same signs in both halves | 3 | 4 |
| All eight meet the adjusted statistical test | 0 | 0 |

![Number of configurations reversing across the four families. Four smooth directions and four different alternating directions have eight observed crossings.](docs/bank.png)

Colored bars count configurations that retain the ordered signs in both measurement halves. Gray shows the other observed crossings. Diamonds mark eight crossings. Each half uses the same trained weights. The horizontal index starts at one within each family. The CSV index starts at zero across the whole bank.

The count analysis is exploratory and conditional on these matrices. Holm adjustment covers 200 target–direction tests per criterion. For the pooled criterion, 12 smooth and seven alternating directions pass. For all eight configurations, the minimum adjusted p-value is 0.166. This leaves several signs uncertain. See the [test results](analysis/revision/results/crossing_tests.csv) and [full frequency table](analysis/revision/results/direction_summary.csv).

## Run the analysis

Use Python 3.12 and a fresh virtual environment. On Windows PowerShell, run the following commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

On Linux or macOS, use the following commands.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The checks run on CPU and require no network after installation. They verify file hashes, reconstruct the paired endpoints, compare 15 regenerated CSVs with the stored results, and generate nine vector figures and 18 LaTeX table files in `build/`. The runner works in a temporary copy. Use `--verbose` for script logs, `--out PATH` for a separate output directory or `--verify-only` for a standard-library integrity check. Keep Python assertions enabled.

A separate [single-model example](analysis/example.md) trains on synthetic data with PyTorch. It is optional. The full training sweeps and simulators are outside the portable checks.

## Find a result

| Question | Evidence |
|---|---|
| What is the widening effect for H? | [Paired estimates](analysis/paired/tables/mixed_primary.csv) and [four equal-size blocks](analysis/revision/results/H_by_block.csv) |
| How do convolution and attention differ? | [Within-seed contrasts](analysis/revision/results/operator_seed.csv) and [adjusted intervals](analysis/revision/results/operators.csv) |
| Why do two covariance baselines appear? | [Recoloring methods and denominators](analysis/revision/recolor/README.md) |
| Do the predictive results survive removal of pilot directions? | [MAE sensitivity](analysis/revision/results/no_pilot_mae.csv) and [direction geometry](analysis/revision/results/geometry.csv) |
| What do the linear controls reproduce? | [Affine controls](analysis/roots/results/affine_effects.csv) and [white-output analysis](analysis/roots/results/audit_summary.csv) |
| Which application results are included? | [MotionSense](analysis/sensor/results/motion.csv), [LIBERO](analysis/sensor/results/libero.csv), [PushT](analysis/sensor/results/pusht.csv) and [other summaries](analysis/sensor/results/) |

## Scope and availability

This snapshot includes synthetic arm means, fixed predictions, seed summaries, simulator outcomes and derived application statistics. It excludes the manuscript, participant recordings, individual participant data, external model checkpoints, fitted weights and the full raw experiment archives. Some replay scripts require those archives. See [reproduction scope and provenance](docs/DATA.md) for details.

The file hashes verify the contents of the snapshot. Internal recording times do not establish public preregistration. The study remains a research manuscript. No publication or independent replication is claimed.

OpenAI ChatGPT and Codex assisted with analysis code, numerical checks, documentation and plotting. Figure values come from the supplied data and mathematical expressions. The study authors are responsible for verifying the analyses and interpretation.
