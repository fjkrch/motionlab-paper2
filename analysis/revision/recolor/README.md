# Covariance recoloring on the original paired draws

## Which baseline applies?

The original 38.09% is the average white audit error over all 1,344 evaluations. The mixed models supplying the widening and interaction estimates start at **32.71%**. Both postprocessing averages round to 6.41%. Every row below uses the same observations before and after recoloring.

| Population | Fits | Mask evaluations | Before (%) | After (%) | Paired change in pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| All | 768 | 1,344 | 38.087 | 6.408 | −31.679 [−32.323, −31.035] |
| Mixed | 384 | 768 | 32.713 | 6.411 | −26.302 [−27.134, −25.470] |
| Mixed, smooth | 192 | 384 | 33.337 | 6.461 | −26.875 [−28.010, −25.741] |
| Mixed, alternating | 192 | 384 | 32.090 | 6.360 | −25.729 [−26.798, −24.660] |

The full mean weights each evaluation equally. Each combination of 24 seeds, two targets, two recipes and two operators contributes seven evaluations. Four use mixed training ($p=.2,.8$) at both radii. One uses $p=0$ at radius 1 and two use $p=1$ at radii 1 and 8. These last 576 reference evaluations average 45.253% before recoloring. In particular, testing the always-wide model at radius 1 gives 76.994% mean error. The weighted average $(4\times32.713+3\times45.253)/7$ recovers 38.087% to rounding.

## What changes on the original probe?

All quantities below are percentage points. Each cell gives a mean and a pointwise paired-seed 95% interval. Within each seed we average the four recipe–operator combinations equally. Each change is computed within seed before constructing $\bar x\pm t_{23,.975}s_x/\sqrt{24}$. These descriptive intervals are separate from the primary multiplicity-adjusted results.

| Target | Effect | Before | After | After minus before |
|---|---|---:|---:|---:|
| Smooth | M | 9.539 [9.207, 9.871] | −0.570 [−0.769, −0.372] | −10.110 [−10.340, −9.879] |
| Smooth | J | −4.117 [−4.537, −3.698] | −0.174 [−0.450, 0.103] | 3.944 [3.598, 4.289] |
| Alternating | M | −18.564 [−19.539, −17.589] | −1.675 [−1.901, −1.448] | 16.889 [15.860, 17.919] |
| Alternating | J | −6.057 [−7.656, −4.459] | −1.547 [−1.861, −1.233] | 4.510 [2.923, 6.098] |

On smooth targets the mean short response moves from −6.836 to 4.501 pp and the wide response from 2.703 to 3.931 pp. All 16 smooth arm means are positive after recoloring. Multiplying the ridge penalty by ten changes each of the four postprocessing estimates above by less than 0.001 pp.

## Reconstruction

For each fitted checkpoint and radius separately, compute the 32-dimensional mean $\hat\mu$ and sample covariance $\hat C$ (divisor 4,095) from 4,096 white calibration outputs. Set $\Sigma_{a,ij}=a^{|i-j|}$ for $a=.8$ (smooth) or $-.8$ (alternating). For column vectors use the principal symmetric roots

$$
\tilde y=\Sigma_a^{1/2}(\hat C+\lambda I)^{-1/2}(y-\hat\mu),\qquad
\lambda=10^{-6}\operatorname{tr}(\hat C)/32.
$$

Apply this same fitted map to the independent 4,096 white audit outputs and both members of the original 2,048 paired draws from $I\pm H$, where $H_{ij}=.05\,1_{|i-j|=2}+.30\,1_{|i-j|=3}$. The sensitivity analysis uses $10\lambda$. No perturbation outcomes enter the fitted maps. Use the same definitions at each stage.

- Audit error $100\|\hat C_{\rm audit}-\Sigma_a\|_F/\|\Sigma_a\|_F$ per mask. For the mask gap, replace the numerator by $100\|\hat C_{8,\rm audit}-\hat C_{1,\rm audit}\|_F$ and count each mixed fit once. The pooled gap falls from 28.252% to 0.437% [0.419, 0.455]. Paired white bases correlate the two covariance estimates, so the gap can be much smaller than either target error.
- $Q_3(y)=\|\Delta^3 y\|^2/29$ over all valid third differences. $D$ is the mean paired $Q_3(y_+)-Q_3(y_-)$ and $Y=100D/(20-30a+12a^2-2a^3)$. The fixed target denominator is identical at both stages.
- $M_p=Y_{p,8}-Y_{p,1}$, $M=(M_{.2}+M_{.8})/2$, $J=M_{.8}-M_{.2}$ and $T=\sum_{r=1,8}(Y_{.8,r}-Y_{.2,r})/2$. The CSV labels M20 and M80 refer to the two exposures. Raw effects substitute $D$ for $Y$.

## Limits of matching

The original calipers compare all 21 unordered pairs of seven evaluations within each seed, target, recipe and operator. On each white split, both target errors must be at most 10%, the covariance gap at most 5%, the absolute mean roughness difference at most 5% of the target and the absolute difference in mean lag-eight correlation at most .03. Of 4,032 proposals, 15 passed calibration and 11 passed both splits. All 11 compared convolution at radius 8 across $p=.8$ and $p=1$. **Zero of 384 same-checkpoint mixed pairs passed.** No observations are filtered for the recoloring analysis.

Recoloring mixes positions and uses different maps for the two radii. It changes the input–output relationship and can change roughness directly. The residual effects describe those transformed generators. They cannot identify the direct effect of widening a native generator at fixed covariance or the proportion mediated by covariance.

## Reproduction

Run from this directory with Python 3.12, NumPy, pandas and SciPy. The tested versions were 3.12.10, 2.5.5, 3.1.2 and 1.18.1, respectively. The first command reconstructs the summary from the supplied compact tables. The second reads the original ZIP64 archive directly and independently recomputes the per-record tables.

```bash
python recolor.py --from-csv . --out replay
python recolor.py --archive /path/to/MotionLab-AD-A-E2.zip --out raw_replay
```

The raw run checks SHA-256 against the archive manifest for every input it reads, then verifies the 1,344 original responses, 56 grouped covariance profiles and all caliper decisions. It uses Study A only, excluding the E2 extension. The archived definitions are in profiles.py, inference.py and stage.py.

- `recolor_arms.csv` and `caliper_pairs.csv` provide per-evaluation and per-proposal measurements. Paired gaps occupy the wide row only. Empty gap fields are intentional.
- `recolor_by_seed.csv` and `recolor_summary.csv` give seed estimates and intervals. The columns pre, post, ridge10 and change represent native, recolored, tenfold ridge and post minus pre.
- `mixed_arm_means.csv` contains all 32 mixed arm means. `caliper_counts.csv` counts overlapping comparison sets.
