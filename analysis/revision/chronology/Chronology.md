# Selection of covariance probes and timing of forecasts

All times are UTC from internal records, truncated to seconds. The hashes link files to recorded decisions. They cannot establish independent registration, who saw a result, or whether other candidates were explored. The studies shared prior results. Inference conditions on the selected matrices.

## Matched probes and sign patterns

**2026-12-26.** Let Uⱼ denote the two diagonals at distance j. For unit-variance stationary input, the change in expected Q₃ is −30k₁ + 12k₂ − 2k₃. H = .05U₂ + .30U₃ preserves expected Q₁ and Q₃. H′ = .10U₁ + .25U₂ preserves expected Q₃ but changes expected Q₁. The scale and lag choices are design choices. The matching equation admits many solutions.

The plan `MotionLab_Paper2_Generalization_TH.md` (lines 43–61, 76–88, 118) reports an exploratory six-seed CPU study of H with opposite response signs on smooth and alternating targets. It describes H′ as a sensitivity probe unused in that pilot. In `MotionLab-Generalization-Evidence.zip`, the plan hash and both probes appear in `train/deliver/results/initial_design.json` at 15:34:37. In that directory, `preregister.json` records the post-development lock at 15:36:45, `predictions_lock.json` records forecasts at 15:39:52 and `test_lock.json` records the test specification at 15:39:55. The combined `plan/preregister.json` came at 15:37:39, after the separate training lock. H was already informed by pilot experience.

**2026-12-27.** The fixed-radius comparison used H★ = OHOᵀ with negative entries at zero-based indices 3, 7, …, 27 only. The later mask comparison repeated (+1, −1, −1, +1, +1) from index zero and truncated to 32. This phase appears in the kit’s worked affine example with opposite signs of the mask contrast (lines 190–205). Its response in that example was known. The records give no search history over phases. Both rotations preserve expected Q₁ and Q₃ at length 32, while the Q₂ slope changes from .100 for H to .00667 and −.060 respectively. The sign test cannot isolate orientation from all input statistics.

## Earlier fixed-radius panel

In `MotionLab-AD-B-E1-E2-F.zip`, `deliver/bank_lock.json` (01:51:22) and `deliver/common.py` specify an independent reconstruction because the companion generator was unavailable. NumPy default_rng(431003481) drew 13 independent standard normal coefficients for lags 4–16 per direction. The first 12 also drew k₃, rejecting |k₃| < .10 before scaling, and set k₂ = k₃/6. The remaining 12 use only lags 4–16. The earlier label “far” for these 12 corresponds to the later Long family. The plan `MotionLab_Paper2_NeurIPS_AD_Plan_TH.md` specifies the rotation and families (lines 200, 415).

In `MotionLab-AD-A-E2.zip`, `protocol_lock.json` (02:02:04) hashes that plan and a pilot H table. In the B archive, `deliver/protocol_lock.json` (02:03:42) includes the bank and sign code. The white forecasts in `deliver/main/seal.json` (02:08:07) precede the A archive’s H completion receipts (02:09:00–02:13:10) and the B archive’s 16 Gaussian shard runs (02:09:48–02:15:16). These 384 fixed-radius anchors differ from the later 384 mixed-mask checkpoints.

## Later mask forecasts

All paths below refer to `MotionLab-Mechanism-Prediction.zip`. The file `candidate_bank.npz` matches the original `MotionLab_Paper2_Mechanism_Kit.zip` byte for byte. Its plan `MotionLab_Paper2_Mechanism_Plan_TH.md` (lines 218–229, 367) names the equally weighted Far and Nonstationary families as primary. Both are orthogonal to stationary lag matrices through 16, including the earlier 24. The kit has no independent timestamp.

The generator `tools/shift_reference.py` used default_rng(406271) with 25 proposals per family. Mixed and Long follow the earlier construction without the .10 filter. Far uses lags 17–28. Nonstationary draws independent standard normals along each upper diagonal 4–16, subtracts each diagonal mean and reflects across the diagonal. Both banks orient the first nonzero upper entry positive, scale the spectral norm to .6 and reject absolute Frobenius cosine above .95 against H or an accepted matrix. Replay found no redraws. The later bank also passed the .95 check against the actual earlier 24 without replacements.

| UTC on 2026-12-27 | Evidence and information available |
|---|---|
| 04:39:24 | `bank.json` hashes the 100 matrices, earlier bank and `base.py` with the phase. Previous H measurements on the mixed checkpoints already existed. |
| 04:42:44 and 04:42:45 | `sealed/dev/seal.json` and `sealed/old/seal.json` record white forecasts. |
| 04:43:20–04:43:43 | Four `devcolor/*.json` completions. The corresponding NPZ files show 256 pairs for the first six directions per family on four disjoint development seeds, including 12 of the primary 50. |
| 04:45:06 | `sealed/new/seal.json` records the attention-only replication forecasts. |
| 04:50:49 | `protocol.json` specifies primary indices 50–99, ridge and zero comparisons, 512 pairs for the original cohort and 256 for replication. It hashes forecast comparisons in `evidence/precolor_*.csv` and pilot errors in `evidence/pilot_means.csv`. The pilot compared methods on the 12 primary directions (`power.py`). Its Monte Carlo error motivated the increase. |
| 04:51:01–05:03:57 and 05:03:28–05:08:50 | `out/main/*.json` records the two cohorts’ overlapping acquisition windows. The sign study ran 04:52:29–05:04:15 (`out/orientation/*.json`). |

The forecasts and primary contrast were recorded before these main measurements. The protocol followed forecast inspection materials and pilot results. A sensitivity excluding every pilot direction retains 76 overall and 38 primary directions. Those exclusions are retrospective.

## Replay

Run `python chronology.py ARCHIVE_DIRECTORY RESULT_DIRECTORY [PLAN_DIRECTORY]` with NumPy. The optional directory holds the original plans and kit. The script checks selected hash links, reads development indices and independently regenerates both banks to absolute tolerance 10⁻¹². It writes `timeline.csv` with full timestamps and member hashes and `directions.csv` with zero-based indices and pilot membership. It uses no model execution.
