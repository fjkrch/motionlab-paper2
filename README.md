# MotionLab Paper 2 · Does looking further in time change what a model generates?

**[Reviewer guide](docs/REVIEW.md)** · [Read in Thai / ภาษาไทย](README.th.md) · [Run the analysis](#run-the-analysis) · [Verification results](docs/VERIFICATION.md)

We gave a trained model two kinds of random input, A and B, and asked which produced a rougher sequence. **Changing how far the model could look in time reversed the answer.** We kept the model weights fixed. The reversal appeared consistently for one carefully studied input pair. It was uncommon across 100 other pairs.

This repository accompanies the V6 research manuscript *When wider temporal access reverses the response of sequence generators to noise covariance*.

## See the reversal in four numbers

Think of a sequence as 32 readings taken over time. The model learns to generate readings from noise. In the **smooth** training data, neighboring readings tend to be similar. A higher roughness score means that the output changes more abruptly.

| What each model layer can read | A | B | Rougher output |
|---|---:|---:|---|
| One step on either side | 2.465 | **2.647** | B |
| Eight steps on either side | **2.392** | 2.320 | A |

Both outputs became smoother on average. B changed more, so **the order switched**. These are mean scores across 192 smooth-target fits for the reference input pair, called **H** in the paper. [Inspect the measurements](analysis/paired/tables/mixed_rows.csv).

We also trained models on **alternating** sequences, where neighboring readings tend to have opposite signs. For H, B remained rougher at both settings.

## How often does that happen?

We tested 100 other ways of making the two inputs vary over time. For each pair we used eight training configurations. On the smooth target, **29 pairs** reversed after averaging the configurations together. **Four pairs** reversed in every configuration. After accounting for the number of statistical tests, none had enough evidence to establish a reversal in all eight.

The result shows that a wider window **can** reverse the ordering. It does not establish a general rule that wider models make better or smoother sequences. [See the counts, uncertainty and study design](docs/REVIEW.md#how-often-does-the-order-reverse).

## Review the evidence

| To check… | Start here |
|---|---|
| Which file supports each claim in the paper? | [V6 figures and tables mapped to evidence](docs/REVIEW.md#where-to-check-each-claim) |
| Were the inputs selected before seeing the results? | [Selection and pilot timeline](analysis/revision/chronology/Chronology.md) |
| Why do two covariance baselines appear? | [32.71% and 38.09% explained](analysis/revision/recolor/README.md) |
| Which experiments have actually been rerun? | [Verification results and limits](docs/VERIFICATION.md) |
| What do the symbols and CSV columns mean? | [Data dictionary](docs/DATA.md) |

## Run the analysis

Download the [repository ZIP](https://github.com/fjkrch/motionlab-paper2/archive/refs/heads/main.zip) and extract it, or clone the repository. Open a terminal in the folder containing `reproduce.py`. Use Python 3.12. The main analysis runs on CPU without a GPU, PyTorch or access to private experiment archives.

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
