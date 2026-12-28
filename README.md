# MotionLab Paper 2 · Which input makes the output rougher?

**[Reviewer guide](docs/REVIEW.md)** · [ภาษาไทย](README.th.md) · [Explore or reproduce the results](#run-the-analysis) · [Verification record](docs/VERIFICATION.md)

We gave each model two kinds of random input, A and B. **When the model could see one step in either direction, B produced a rougher line. With eight steps, A did.** We saw this switch in 183 of 192 models trained on smooth sequences.

We then tried **100 other input pairs** on the same models. Only **4 pairs** showed a switch across all eight settings. Which input produces the rougher line depends on how far the model can look and which pair we test.

## What changed in the model?

Imagine drawing a line through 32 readings taken over time. Each model generates a line like this from random input. A higher **roughness score** means the line changes more abruptly.

The two inputs differ in how values at different times relate to each other. The paper calls this pair **H**. We held each model’s weights fixed and changed only how many nearby readings each layer could use.

| Neighbors on each side | A | B | Rougher |
|---|---:|---:|---|
| 1 | 2.465 | **2.647** | **B** |
| 8 | **2.392** | 2.320 | **A** |

**Both scores fell.** B fell further, from 2.647 to 2.320, and ended up below A. This switch in order is what the paper calls a *reversal*. The table shows averages across the 192 models trained on **smooth** sequences, where neighboring readings tend to be similar.

We also trained 192 models on **alternating** sequences, where neighboring readings tend to have opposite signs. For H, B stayed rougher at both window sizes in every one of these models. [Check the scores](analysis/paired/tables/mixed_rows.csv) · [Count individual reversals](analysis/paired/tables/mixed_observed_signs.csv)

## How often did other input pairs switch?

We explored H while developing the study. We then checked 100 other pairs, each with eight model settings. Here are three ways to read the **same 100 pairs** on smooth data.

| What counts as a reversal? | Pairs out of 100 |
|---|---:|
| Average the eight settings first, then look for a switch | **29** |
| Look at each setting separately and see a switch in all eight | **4** |
| Require statistical support in all eight after adjusting for multiple tests | **0** |

For each of the four observed cases, at least one setting was too uncertain to confirm the full pattern. The reversal is possible, but we cannot assume it holds for most inputs. [See how the tests work](docs/REVIEW.md#how-often-does-the-order-reverse)

## Find the evidence in Paper 2

The [reviewer guide](docs/REVIEW.md) follows manuscript V6, *When wider temporal access reverses the response of sequence generators to noise covariance*.

| To check… | Start here |
|---|---|
| Which file supports each claim in the paper? | [V6 figures and tables mapped to evidence](docs/REVIEW.md#where-to-check-each-claim) |
| Were the inputs selected before seeing the results? | [Selection and pilot timeline](analysis/revision/chronology/Chronology.md) |
| Why are there two starting values for covariance error? | [32.71% and 38.09% explained](analysis/revision/recolor/README.md) |
| Which experiments have actually been rerun? | [Verification results and limits](docs/VERIFICATION.md) |
| What do the symbols and CSV columns mean? | [Data dictionary](docs/DATA.md) |

## Run the analysis

1. Download and extract the [repository ZIP](https://github.com/fjkrch/motionlab-paper2/archive/refs/heads/main.zip) or clone this repository.
2. **To explore the results without coding**, open `docs/reader.html` in a browser. It works offline in English and Thai.
3. **To recalculate the tables and figures**, use Python 3.12. Open a terminal in the folder containing `reproduce.py` and choose the commands for your system below. The main analysis runs on CPU.

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe reproduce.py
```

</details>

<details>
<summary><strong>Linux or macOS</strong></summary>

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python reproduce.py
```

</details>

**What to look for.** On the tested Windows setup, the run matched 15 regenerated CSVs, nine figures and 18 LaTeX table files. Open `build/verification.json` to check your run. PDF bytes can vary across platforms. [Full instructions and model replay](docs/VERIFICATION.md) explain how to check the original weights or train a model from scratch.

The repository includes the 384 synthetic models, their measurements and the analysis code. It excludes the manuscript, individual participant recordings, third-party model weights and the full raw archives. [Read the study boundaries](docs/REVIEW.md#what-remains-unverified).

OpenAI ChatGPT and Codex assisted with code, checks, writing and plotting. The authors are responsible for verifying the results and interpretation.
