# Reviewer guide · MotionLab Paper 2

*When wider temporal access reverses the response of sequence generators to noise covariance* · Manuscript V6

[Plain-language overview](../README.md) · [How to reproduce the results](../README.md#run-the-analysis) · [Verification record](VERIFICATION.md) · [Column definitions](DATA.md)

**Question.** If we change only how far each layer can read across time, can the same trained generator switch which of two noise inputs produces rougher outputs?

**Answer.** Yes, for the reference pair H on the smooth target. All eight configuration means switch sign. H was explored during development. On a separate bank of 100 directions, only four show the same pattern in every smooth configuration by point estimate. None meets the adjusted all-configuration test.

## Read the primary result

The generator produces length-32 sequences. Each layer reads up to one or eight positions on either side. Two operators (convolution and attention), two objectives (Flow and DDPM) and two frequencies of wide masks during training (20% and 80%) give eight configurations per target. Each configuration uses 24 training seeds. We compare the same fitted weights at the two radii.

The inputs A and B in the overview are Gaussian draws with covariance **I + H** and **I − H**. They have equal expected first- and third-difference energies. Their second-difference energies differ. The output score Q₃ averages the squares of the 29 valid third differences. A positive response Y means A is rougher. A negative response means B is rougher.

| Target | Radius 1, Y | Radius 8, Y | Shift M with adjusted interval | Ordering |
|---|---:|---:|---:|---|
| Smooth | −6.84 | +2.70 | +9.54 [9.08, 10.00] | B then A |
| Alternating | −29.98 | −48.54 | −18.56 [−19.92, −17.20] | B at both radii |

Y is 100 times the A–B score difference divided by target roughness. M averages the wide-minus-short difference in Y over training exposures. The units are percentage points of target roughness. A nonzero M alone does not imply a reversal. For the smooth target, all 16 arm intervals exclude zero under a separate adjustment.

**Check the calculation.** In [the per-fit data](../analysis/paired/tables/mixed_rows.csv), filter `a = 0.8` and average `plus` and `minus` by `radius` to obtain the four scores in the overview. Average `Y` by radius to obtain the first row here. Calculate paired shifts within each seed before constructing the interval. The 24 seeds are the statistical units. [Table 2 estimates](../analysis/paired/tables/mixed_primary.csv) use a Bonferroni correction across six pooled contrasts. [Table B.1 arm estimates](../analysis/paired/tables/mixed_arms.csv) use a family of 16.

<details>
<summary><strong>All eight configurations for the smooth target</strong></summary>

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

A direction specifies one way to change correlations between time positions. The fixed bank contains 100 directions, separate from H. Checking the two signs after averaging over configurations and checking them separately in every configuration answer different questions.

| Criterion, out of 100 directions | Smooth | Alternating |
|---|---:|---:|
| At least one configuration reverses | 72 | 48 |
| The two means reverse after pooling configurations | 29 | 16 |
| Every configuration reverses | 4 | 4 |
| Every configuration retains the reversal in both measurement halves | 3 | 4 |
| Pooled reversal supported after adjustment | 12 | 7 |
| Reversal in every configuration supported after adjustment | 0 | 0 |

The rows overlap. A pooled result can reflect a few large effects. The all-configuration criterion requires eight separate sign changes. The last two rows use Holm adjustment over 200 target–direction tests **separately for each criterion**. The smallest adjusted p-value for the all-configuration test was 0.166. Weak effects remain uncertain. These exploratory counts describe the fixed bank.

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

| Location | Main finding or check | Evidence |
|---|---|---|
| Fig. 1, Table 1 · p. 3 | Input design and paired mask schedule | [Model](../synthetic/model.py) · [Training slots](../analysis/paired/tables/training_slots.csv) |
| Table 2, Fig. 2 · pp. 3–4 | Both arm signs determine whether the ordering changes | [Estimates](../analysis/paired/tables/mixed_primary.csv) · [Moments check](../synthetic/moments.py) |
| Fig. 3a · p. 5, Tables B.12–13 | On smooth data, the convolution-minus-attention shift is +1.73 pp at 20% wide exposure and −2.35 pp at 80% | [Paired differences](../analysis/revision/results/operators.csv) · [By seed](../analysis/revision/results/operator_seed.csv) |
| Fig. 3b · p. 5, Table B.14 | The same 768 mixed-mask evaluations move from 32.71% to 6.41% covariance error. The 38.09% baseline includes 576 additional references. | [Denominators](../analysis/revision/recolor/README.md) · [Matching criteria](../analysis/revision/recolor/caliper_counts.csv) |
| Fig. 4 · p. 6, Tables A.1, B.3–6 | A learned affine flow reverses at low exposure and misses the high-exposure reversal. The paired output law alone can leave the sign unidentified. | [Affine comparison](../analysis/roots/results/affine_effects.csv) · [Exact examples](../analysis/noise/analytic.csv) |
| Fig. 5 · p. 8, Tables B.7–9 | Reassigning attention mass has different effects at the two exposure levels | [Routing estimates](../analysis/paired/tables/routes_effects.csv) |
| Fig. 6 · p. 10, Table B.15 | Reversal frequencies depend on the criterion and direction family | [Counts](../analysis/revision/results/direction_summary.csv) · [Pilot exclusions](../analysis/revision/results/no_pilot_crossing.csv) |
| Table 3, Fig. 7 · pp. 9–10, Table B.10 | On the primary 50 directions, mean absolute error was 0.2099 pp for ridge and 0.2331 pp for quadratic regression | [Forecasts](../analysis/noise/forecasts.csv) · [Measurement noise](../analysis/noise/noise.csv) |
| Table 4 · p. 10, Appendix C | Smoother averages can coexist with larger spectral and peak errors | [MotionSense](../analysis/sensor/results/motion.csv) · [HAR](../analysis/sensor/results/har_aggregation.csv) · [WISDM](../analysis/sensor/results/wisdm_tests.csv) |
| Appendix D | LIBERO measures commands before execution. PushT measures success over 200 paired resets, with 11 discordant pairs. | [LIBERO](../analysis/sensor/results/libero.csv) · [PushT](../analysis/sensor/results/pusht.csv) |

## What remains unverified?

**Mechanism.** Recoloring mixes time positions before scoring. None of the 384 untransformed within-model pairs satisfied both matching checks. The size of the widening effect at fixed output covariance remains unknown. The affine control changes normalization and activation together. Its failure at high exposure cannot establish that nonlinear processing is necessary.

**Reproduction.** The CPU analysis reconstructs the primary results from recorded moments. The model check evaluated eight pairs on all 384 original fits, the full 2,048 pairs on one 16-fit seed block, and one complete new training run. For the separate bank, the audit recomputed the counts from all stored arm means and reran 16 of 38,400 fit–direction combinations. The original participant studies and robot simulations were not rerun end to end.

[Run the checks](../README.md#run-the-analysis) · [Exact test scope](VERIFICATION.md) · [Inputs and limitations](DATA.md) · [Return to overview](../README.md)
