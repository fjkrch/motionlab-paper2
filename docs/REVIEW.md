# Reviewer guide · MotionLab Paper 2

*When wider temporal access reverses the response of sequence generators to noise covariance* · Manuscript V6

[Plain-language overview](../README.md) · [How to reproduce the results](../README.md#run-the-analysis) · [Verification record](VERIFICATION.md) · [Column definitions](DATA.md)

**Can the same model switch which input produces the rougher output?** Yes. For models trained on smooth data, we tested a reference pair of inputs (H). B produced the rougher output when each layer could read one step on either side. When we widened that window to eight steps, A produced the rougher output. We kept the trained weights fixed.

- **How many models switched for H?** On smooth training data, 183 of 192 models switched. On alternating data, none of the 192 models switched. [Individual results](../analysis/paired/tables/mixed_observed_signs.csv)
- **How many other input pairs showed a switch?** We explored H during development. On smooth data, four of 100 other pairs showed a switch in each of the eight settings. None passed the statistical test for all eight after adjustment. [How the counts differ](#how-often-does-the-order-reverse)

[Find a figure or table](#where-to-check-each-claim) · [See what remains uncertain](#what-remains-unverified) · [Check how the inputs were selected](../analysis/revision/chronology/Chronology.md)

## Read the primary result

We trained models on two types of data. In **smooth** sequences, neighboring values tend to be similar. In **alternating** sequences, they tend to have opposite signs. Each generated sequence contains 32 values. The eight settings combine two model types, two training objectives and two schedules for using the wider window.

The [overview](../README.md) shows the two roughness scores side by side. Table 2 in the paper reports how the **gap** changes. To read the signs, subtract B's score from A's and express the result as a percentage of the training target's roughness. This gives **Y**. Negative means B is rougher. Positive means A is rougher. A reversal requires a change of sign.

| Training data | Y at 1 step | Y at 8 steps | Change (M) |
|---|---:|---:|---:|
| Smooth | −6.84 | +2.70 | +9.54 |
| Alternating | −29.98 | −48.54 | −18.56 |

**Why the signs matter.** The gap changed more on alternating data, but B stayed rougher at both widths. Only the smooth row crosses zero.

**Uncertainty.** M is the change in Y from the narrow to the wide window, in percentage points of target roughness. The adjusted intervals for M were **[9.08, 10.00]** on smooth data and **[−19.92, −17.20]** on alternating data. On smooth data, the intervals for Y also excluded zero at both widths in each of the eight settings.

<details>
<summary><strong>How to check Table 2 from the raw scores</strong></summary>

1. Open [the per-model measurements](../analysis/paired/tables/mixed_rows.csv). Filter to `a = 0.8` for smooth data or `a = -0.8` for alternating data.
2. Group by `radius`. Average `plus` (A) and `minus` (B) separately. On smooth data at radius 1, the means are 2.465 and 2.647. The difference is negative because B is rougher.
3. Average `Y` by radius to recover the first two numbers in each row. Use unrounded measurements. For smooth data the change is +2.70 − (−6.84) = +9.54 percentage points.
4. For the intervals, pair the two widths within each training seed before averaging across settings. The statistical units are the **24 seed blocks**. Each block contains all eight settings. [Table 2](../analysis/paired/tables/mixed_primary.csv) uses a Bonferroni correction across six pooled contrasts. [Table B.1](../analysis/paired/tables/mixed_arms.csv) adjusts the 16 smooth estimates separately.

**Input and score definitions.** A and B are Gaussian draws with covariances I + H and I − H. For example, values three positions apart have correlation +0.30 in A and −0.30 in B. The inputs have equal expected first- and third-difference energies. Their second-difference energies differ. The output score Q₃ averages the squares of the 29 valid third differences. [Definitions and units](DATA.md#responses)

</details>

<details>
<summary><strong>All eight configurations for the smooth target</strong></summary>

We used two model operators, two training objectives and two frequencies of using the wide window during training. These give 2 × 2 × 2 = 8 settings. The last two columns give mean Y at each window size.

| Objective | Operator | Wide during training | Radius 1 | Radius 8 |
|---|---|---:|---:|---:|
| Flow | Convolution | 20% | −10.91 | +1.58 |
| Flow | Convolution | 80% | −3.35 | +2.81 |
| Flow | Attention | 20% | −7.39 | +3.19 |
| Flow | Attention | 80% | −3.00 | +4.84 |
| DDPM | Convolution | 20% | −11.03 | +1.41 |
| DDPM | Convolution | 80% | −5.03 | +1.42 |
| DDPM | Attention | 20% | −8.45 | +2.43 |
| DDPM | Attention | 80% | −5.53 | +3.94 |

Each entry averages 24 training seeds. At the level of individual fitted networks, 183 of 192 smooth fits reversed. The other nine retained two negative responses. [Open the individual sign counts](../analysis/paired/tables/mixed_observed_signs.csv).

</details>

## How often does the order reverse?

The paper calls each way of changing correlations between time positions a **direction**. Each direction defines one pair of inputs. We tested the same 100 pairs on each type of training data. H is separate. We counted switches in either direction, from B to A or from A to B.

| Pairs out of 100 | Smooth | Alternating |
|---|---:|---:|
| Switch in at least one setting | 72 | 48 |
| Switch after averaging the eight settings | 29 | 16 |
| Switch in each of the eight settings | 4 | 4 |
| Same switch in all eight when we check each half of the data separately | 3 | 4 |
| Statistical support for the average after adjustment | 12 | 7 |
| Statistical support for all eight after adjustment | 0 | 0 |

**Why 29, 4 and 0 can all be correct.** On smooth data, 29 pairs switched after averaging. A few large effects can pull the average across zero even when other settings show no switch. Only four showed a switch in all eight settings. For each of those four, the evidence in at least one setting was too uncertain to confirm the full pattern after adjustment.

The rows overlap, so do not add them. The last two rows use Holm adjustment over 200 tests (100 pairs × two training targets), separately for each row. The smallest adjusted p-value for a reversal in all eight settings was 0.166. These counts describe the 100 pairs we examined. They are exploratory.

![Each bar counts up to eight configurations. The smooth target has four full-height bars in Mixed. The alternating target has three in Mixed and one in Long.](bank.png)

Color indicates reversals that retained the same ordered signs in both halves. Gray indicates other observed reversals. The diamonds mark eight crossings. The plot numbers directions from 1 inside each family. The [downloadable results](../analysis/revision/results/directions.csv) use `direction0` from 0 to 99 across all families.

<details>
<summary><strong>Which directions crossed, and what was known beforehand?</strong></summary>

For the smooth target, zero-based IDs 2, 5, 17 and 21 reversed in all eight configurations. Only 5 lost this pattern on splitting. The four alternating IDs were 1, 11, 16 and 48. No direction from Far or Nonstationary reversed in all eight cells on either target.

The bank used 512 pairs per original fit. Dividing the 2,048 pairs of H into [four blocks of 512](../analysis/revision/results/H_by_block.csv) preserves all eight smooth reversals in each block. Splitting measures simulation variability at fixed weights.

A six-seed pilot informed H. The original cohort's white-input forecasts were recorded before a separate four-seed pilot measured the first six directions in each family. The final protocol followed that pilot and preceded the main measurements. Of the 50 designated forecast directions, 12 overlapped the pilot. The [38-direction sensitivity analysis](../analysis/revision/results/no_pilot_mae.csv) retains a lower error for ridge than quadratic regression. These are [internal timestamps](../analysis/revision/chronology/Chronology.md). They do not establish public preregistration.

</details>

[Counts by family](../analysis/revision/results/direction_summary.csv) · [Arm means and intervals](../analysis/revision/results/direction_cells.csv) · [Adjusted tests](../analysis/revision/results/crossing_tests.csv) · [Test implementation](../analysis/revision/contrasts.py)

## Where to check each claim

Page numbers below refer to manuscript V6. The [asset manifest](manuscript-v6.json) records the exact source version.

### Model and main result

- **Fig. 1 and Table 1, p. 3.** Each trained model uses both windows at test time. Check the [model code](../synthetic/model.py) and [training schedule](../analysis/paired/tables/training_slots.csv).
- **Fig. 2 and Table 2, pp. 3–4.** Compare the signs at each window size. Review the [estimates](../analysis/paired/tables/mixed_primary.csv) or [recalculate scores from moments](../synthetic/moments.py).

### What might explain the switch?

- **Fig. 3a, p. 5 and Tables B.12–13.** On smooth data, the difference in M between convolution and attention changes with training. It was +1.73 percentage points when the wide window was used 20% of the time and −2.35 at 80%. [Paired differences](../analysis/revision/results/operators.csv) · [Results by seed](../analysis/revision/results/operator_seed.csv)
- **Fig. 3b, p. 5 and Table B.14.** Recoloring reduced covariance error from 32.71% to 6.41% across the same 768 evaluations. The 38.09% starting value includes 576 extra evaluations. [Why the averages differ](../analysis/revision/recolor/README.md) · [Matching criteria](../analysis/revision/recolor/caliper_counts.csv)
- **Fig. 4, p. 6 and Tables A.1, B.3–6.** The simpler affine model also switched at 20% but missed the switch at 80%. In the exact examples, two models can have the same joint output distribution under white noise and opposite signs for M. [Affine comparison](../analysis/roots/results/affine_effects.csv) · [Exact examples](../analysis/noise/analytic.csv)
- **Fig. 5, p. 8 and Tables B.7–9.** Moving attention from one set of positions to another had different effects at the two training frequencies. [Attention results](../analysis/paired/tables/routes_effects.csv)

### Other inputs and applications

- **Fig. 6, p. 10 and Table B.15.** The frequency of reversals depends on the counting rule and the type of input. [Counts by family](../analysis/revision/results/direction_summary.csv) · [Counts excluding pilot cases](../analysis/revision/results/no_pilot_crossing.csv)
- **Fig. 7, Table 3, pp. 9–10 and Table B.10.** On 50 designated directions, ridge regression had a smaller mean absolute prediction error than quadratic regression (0.2099 versus 0.2331 percentage points). [Forecasts](../analysis/noise/forecasts.csv) · [Measurement noise](../analysis/noise/noise.csv)
- **Table 4, p. 10 and Appendix C.** Even when outputs were smoother on average, errors in frequency content and peaks could increase. [MotionSense](../analysis/sensor/results/motion.csv) · [HAR](../analysis/sensor/results/har_aggregation.csv) · [WISDM](../analysis/sensor/results/wisdm_tests.csv)
- **Appendix D.** [LIBERO](../analysis/sensor/results/libero.csv) measured commands before execution. [PushT](../analysis/sensor/results/pusht.csv) measured task success. The two conditions gave different success outcomes on 11 of 200 paired resets.

## What remains unverified?

**What causes the switch?** Recoloring combines values from different times before scoring. None of the 384 original within-model pairs passed both matching checks. We still cannot quantify the effect of widening alone at fixed output covariance. The affine control changed normalization and activation together, so its result at 80% cannot establish that nonlinearity is necessary.

**How much was rerun?**

- The CPU analysis recalculated the main results from stored measurements. It reproduced 15 CSVs, nine figures and 18 files of LaTeX table rows.
- The model checks covered eight paired draws on each of 384 models, all 2,048 paired draws on 16 models, and one complete training run from scratch.
- For the 100 additional input pairs, we recomputed counts from all stored means and reran 16 of 38,400 model–direction combinations. We did not rerun the participant studies or robot simulations end to end.

[Run the checks](../README.md#run-the-analysis) · [Exact test scope](VERIFICATION.md) · [Inputs and limitations](DATA.md) · [Return to overview](../README.md)
