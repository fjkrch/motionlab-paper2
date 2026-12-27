# Data dictionary and reproduction scope

## Units of analysis

The main cohort contains 384 independently indexed model fits organized in 24 paired seed blocks. Each block covers two Gaussian targets, two operators, two training objectives and two mask schedules. The replication cohort contains 192 attention fits over a separate set of 24 blocks. Each evaluation switches from radius 1 to radius 8 at fixed weights. The model pairs used to compare convolution against attention were trained separately.

- `a` equals 0.8 for a smooth target and −0.8 for an alternating target.
- `p` equals 0.2 or 0.8 for the fraction of wide-mask updates in mixed training.
- `method` specifies Flow or DDPM. `arch` distinguishes convolution from attention, labeled `transformer` in the CSVs.
- `seed` denotes a shared training block. The sampling unit for training uncertainty is a seed block.
- `old` names the original mixed-mask cohort and `new` names the attention replication. Their measurements use 512 and 256 paired draws per direction, respectively.

## Responses

For length 32, Q₃ is the mean squared valid third difference over 29 windows. D is the mean positive-minus-negative difference in Q₃. The target reference is q(a) = 20 − 30a + 12a² − 2a³. The normalized response Y = 100D/q(a) is expressed in percentage points of target roughness.

For each exposure, M is the wide response minus the short response. M20 and M80 denote the two exposure-specific shifts. The pooled M is their average. J equals M80 minus M20. T averages the high-minus-low exposure difference across radii. A reversal requires the product of short and wide arm means to be negative.

## Measurement files

All paths in this section are relative to [analysis/revision](../analysis/revision/).

| File | Contents and indexing |
|---|---|
| `inputs/candidate_bank.npz` | `K` has shape 100 × 32 × 32. The four groups contain 25 matrices each. The reference H lies outside the bank. |
| `inputs/{old,new}_ids.csv` | Cohort-specific identifiers, training seeds and design cells. Match by model ID before combining measurements and forecasts. |
| `inputs/{old,new}_means.npz` | Raw Q₃ means indexed by model, direction, radius (1, 8), half (first, last) and sign (positive, negative). |
| `inputs/H_blocks.csv` | Four blocks of 512 pairs, each split into two halves. The eight response columns are normalized by target roughness. |
| `results/direction_cells.csv` | Arm means, standard errors, intervals and orientation for each design cell. Pooled rows average arms across cells within seed. |
| `results/directions.csv` | Counts and half-sample stability for each target and direction. Orientation +1 is negative to positive, −1 is positive to negative and 0 means no observed crossing. |
| `results/crossing_tests.csv` | Two-sided tests for all cells and for pooled arms. The two columns ending in `holm200` adjust the respective families separately. |
| `results/operators.csv` | Convolution minus attention. Means and intervals are in target percentage points. Columns beginning with `raw` use unscaled energy. |
| `recolor/recolor_arms.csv` | Native and transformed statistics for 1,344 evaluations. For the main result use 768 mixed-mask rows, identified by p in {0.2, 0.8}. |
| `chronology/timeline.csv` | Internal record times and archive member hashes. Dates use UTC. |

`direction0` indexes Mixed (0–24), Long (25–49), Far (50–74) and Nonstationary (75–99). Far and Nonstationary form the 50 primary forecast directions. The first six entries per family were measured on separate pilot seeds. The [sensitivity analysis](../analysis/revision/results/no_pilot_mae.csv) retains 38 primary directions outside that pilot. The all-cell and pooled crossing analyses were added retrospectively.

## What the runner verifies

The runner checks the archived input digests, original within-seed endpoints and confidence intervals, selected routing identities, forecast errors, white-root signs, and selected application results. It reconstructs the frequency tables, paired comparisons and H blocks, and reconstructs the native and recolored arm means from synthetic first and second moments. The paired records supply the 4,032 proposed pair identities. The eligibility criteria are reapplied to the reconstructed covariances and energies. It checks consistency of the regenerated tables with the stored CSVs to floating-point tolerance. It then renders plots and table rows. A successful run cannot establish the validity of the original training runs by itself.

The [evidence map](../analysis/MotionLab_Evidence_Map_v5.csv) retains its V5 name because it records the earlier studies. The revision directory adds the analyses for V6. Seals may refer to archive members that are outside this portable subset. The `halves.npz` arrays under `roots/results/sealed/` were derived for later checks and are separate from the original frozen predictions.

## Synthetic model and moment data

The [numeric checkpoints](../synthetic/checkpoints/) cover the 384 original mixed-mask fits for the primary design only. Each file has 96 fits in seed, target and training exposure order. Model parameters are float32. The two first-eight arrays store retained per-draw scores solely for comparison with generated outputs. The forward pass uses only the weights and seeded noise. All NumPy files can be loaded with `allow_pickle=False`.

In [the moments file](../synthetic/gaussian_moments.npz), each row is keyed by the archive shard label and within-shard evaluation index. The four entries are calibration, white audit, positive and negative perturbations, with counts 4096, 4096, 2048 and 2048. Each contains a 32-position mean and the 528 entries of the lower triangle of the unbiased sample covariance in NumPy row order. These moments preserve every quadratic score after a fixed affine map. They cannot reconstruct the individual synthetic sequences.

For a split of size n with sample mean m and covariance C, the uncentered sample second moment about a fixed vector b is (n−1)C/n + (m−b)(m−b)ᵀ. The native score uses b = 0. The recolored score subtracts the calibration mean and maps the second moment through the calibrated matrix W on both sides. Taking the trace against the valid third-difference quadratic form gives the mean energy. See [moments.py](../synthetic/moments.py).

## Additional checks requiring the study archives

The source archives are excluded. If available, use a separate working copy for archive-level checks. Some commands rewrite derived inputs. The [chronology](../analysis/revision/chronology/Chronology.md) describes bank recovery, and the [recoloring notes](../analysis/revision/recolor/README.md) describe the calibration and native matching checks. The [archive check table](../analysis/revision/results/archive_checks.csv) records error against the archived half contrasts and retained sequences at stride 96.

The optional `analysis/replay.py` requires the original MotionLab archives. Use its `--refit` option with a separate PyTorch environment to regenerate the fitted affine weights. The [CPU example](../analysis/example.md) is self-contained and demonstrates one training seed.

The original sensor recordings, external policies and raw simulator data remain subject to their respective access conditions. The compact application summaries cover UCI HAR, MotionSense, WISDM, LIBERO and PushT. See [input provenance](../analysis/sensor/results/provenance.csv) and the [member index](../analysis/member_index.csv) for the exact study records.
