# Measured historical dry TINTGR compatibility: two fixed cases

**Tested source snapshot:** `e0355b10c166fbaf6d077ff29673d41e393aee37`, tree `4ca47118018de12f8aa5878ecb9df483fecf5b85`. This is a development snapshot with package/native version 0.2.0, **not a v0.3 release**.

An actual legacy Fortran baseline and the OpenLBM historical dry time integrator were run independently with the same two fixed, strictly dry basic states, thermal forcing, coordinates, physical constants, damping and model clocks. Both cases passed the predeclared numerical review. This is evidence for those historical finite-step integration cases only. It is not a validation of every mode, the modern default steady solver, all atmospheric states, or Fu et al.'s published experiment.

## Method and scope

| Case | Resolution | Nominal timestep | Duration | Old STEP records / new operator calls | Daily samples |
|---|---|---:|---:|---:|---|
| Winter classical thermal case | T21L20 (32 × 64) | 2400 s | 30 d | 1082 | 35, then 36/day |
| Summer synthetic-heating case | T42L20 (64 × 128) | 1200 s | 12 d | 866 | 71, then 72/day |

The old model was the recovered authorized archived legacy 2.2/classic TINTGR executable, not a newly translated surrogate. Two independent executions per case in private cloud compute finished successfully. That environment was not Slurm, the historical laboratory, or WSL. Exact archived executable, source/build artifacts, raw inputs, run receipts, original output files and independent audits are retained privately. Both archived executable/build configurations and available source evidence were verified; no claim is made that either executable was recompiled for this study. The original old input setup contained nonzero basic-state humidity; those earlier outputs remain excluded. The newly executed repair zeroed only the old basic humidity payload, preserved physical basic U/V/T/Ps and exact classical thermal forcing, and added a Q-only verification history. All real daily Q and both terminal restart Q fields were exactly zero, the initial disturbance input was disabled, and forcing was thermal only. No moist OpenLBM path is introduced.

For each actual case the old numerical primary, Q and GA/GB restart payloads repeated byte-for-byte. The compared raw GT3 daily/Q/restart files were not identical byte-for-byte: only the two source-defined file-writing wall-clock timestamp header fields differed (not the physical model clocks). Complete original checksums are preserved; no model output was rewritten to create agreement.

New runs used the actual Linux repaired wheel from [CI run 52053459440](https://github.com/zsy1207/OpenLBM/actions/runs/52053459440), wheel SHA256 `7e36cbdd43c5109e36f0f7f1d270fc72591edcb23ad322216b8ca93625c4b8f0`, native SHA256 `cbd5f34cf730f4b4c4c6e6e2d1e6cb6426b032e27d8d10d8bf772bbb2d6ef7a8`. Both used the same verified historical configuration, one CPU, 2 GiB address-space limit, actual default dispatch policy (opt-in analysis panels inactive). The physical constants are radius 6370000 m, rotation 7.27220521664304e-5 s⁻¹, gravity 9.800000190734863 m/s², dry gas constant 287.0400085449219 J/(kg K), cp 1004.5999755859375 J/(kg K), p_ref 100000 Pa. Use exact registered full/half sigma and Gaussian axes, not rounded example axes. Historical AS vertical scheme, `historical_shifted` momentum diffusion, order 2, e-folding 43200.0/7197.12 s for T21/T42, matched historical explicit damping profiles, zero direct pi damping, explicitly enabled historical dry KE, implicit 1000-day vertical mixing, and the historical leapfrog/bootstrap/sample conventions. The retained previous slot GB uses the one-sided prior filter (1/19 times old GB plus 18/19 times incoming GA), not centered Robert–Asselin filtering. See [historical driver protocol](historical-dry-comparison.md), [historical integration](../../docs/legacy-tintgr-dry.md) and [equations](../../docs/equations.md). Surface pressure is the **physical perturbation** in Pa, not total or mean-sea-level pressure; raw old mb ×100 once, new instantaneous anomaly calculated using the historical formulation before averaging.

## Numerical acceptance (frozen before seeing actual old-new differences)

The physical budget was an independently predeclared stringent **engineering criterion for these cases**, not a universal physical standard: for U/V/T, absolute RMSE ≤1e-5 in respective SI units and absolute L∞ ≤1e-4; for Ps, RMSE ≤1e-3 Pa and peak ≤1e-2 Pa. Independently, above each reference RMS / peak / centered RMS threshold (0.01 m/s for each wind component, 0.01 K, 1 Pa), require relative L2 ≤1e-5 / normalized L∞ ≤1e-4 / anomaly r ≥0.999999, respectively. Each absolute limit applies to every stratum; weak relative signals do not waive absolute error, nonconstant reference estimates collapsed to a constant fail, and undefined correlations are not invented.

After genuine old-only repeatability and raw metadata/precision review, the two exact reference-ledger pins were bound before old-new differences were examined. No thresholds, masks or windows were adjusted afterward. Report first-day durations 84000/85200 seconds, then full 86400-second days; combined all-days metrics use actual elapsed sample duration. Geographic quadrature uses exact Gaussian area and inclusive fixed East Asia 20–45°N, 105–145°E, separate native sigma-thickness and equal-layer aggregate strata and individual layers. This is not a test of every possible geographical region. See the existing stratified version-2 reviewer.

**Result: T21 4154/4154 and T42 1742/1742 daily/all-day strata passed; each separately evaluated terminal GA/current and GB/previous state passed all 134 strata (536 terminal strata across the four physical slots in total).** All exact shape, clock, physical configuration, input, forcing and axis gates passed. No scientific gate failures or unavailable centered-scale decisions were recorded.

## Actual raw daily errors in SI

All-days global values (sigma-thickness/area/time for U/V/T and area/time for Ps):

| Case | Field (SI) | RMSE | L∞ | relative L2 | r |
|---|---|---|---|---|---|
| T21 | U (m/s) | 4.6761048e-08 | 8.9421088e-07 | 2.538455e-08 | 0.9999999999999997 |
| T21 | V (m/s) | 1.7144802e-08 | 2.3822502e-07 | 2.535691e-08 | 0.9999999999999997 |
| T21 | T (K) | 1.9847914e-08 | 2.3829045e-07 | 2.5139982e-08 | 0.9999999999999998 |
| T21 | Ps (Pa) | 1.8039986e-06 | 2.3763186e-05 | 2.4972687e-08 | 0.9999999999999998 |
| T42 | U (m/s) | 1.3782049e-08 | 2.3842689e-07 | 2.5450116e-08 | 0.9999999999999998 |
| T42 | V (m/s) | 8.977015e-09 | 2.3828956e-07 | 2.5257716e-08 | 0.9999999999999996 |
| T42 | T (K) | 5.8069872e-09 | 1.1912332e-07 | 2.5512563e-08 | 0.9999999999999997 |
| T42 | Ps (Pa) | 1.1393603e-06 | 2.2122077e-05 | 2.522457e-08 | 0.9999999999999997 |


Extrema across the specified daily/all-day, global/East Asia, layer and weighting strata (strong-relative measures only where their independent reference threshold applies):

| Case | Field | Min–max RMSE | Max L∞ | Max strong relative L2 | Max strong normalized L∞ | Min required r |
|---|---|---|---|---|---|---|
| T21 | U (m/s) | 6.6534508e-11–1.1184265e-07 | 8.9421088e-07 | 3.7280639e-08 | 5.7808699e-08 | 0.9999999999999727 |
| T21 | V (m/s) | 9.3956683e-11–5.5615695e-08 | 2.3822502e-07 | 3.7796927e-08 | 5.7530295e-08 | 0.9999999999999892 |
| T21 | T (K) | 5.2555273e-11–5.8528127e-08 | 2.3829045e-07 | 3.7422812e-08 | 5.8072552e-08 | 0.9999999999999771 |
| T21 | Ps (Pa) | 9.1217244e-08–2.3413111e-06 | 2.3763186e-05 | 3.3567557e-08 | 5.463492e-08 | 0.9999999999999657 |
| T42 | U (m/s) | 1.5665458e-10–4.7786887e-08 | 2.3842689e-07 | 3.1944061e-08 | 5.718122e-08 | 0.9999999999999937 |
| T42 | V (m/s) | 2.0875071e-10–5.1063154e-08 | 2.3828956e-07 | 3.1711797e-08 | 5.7989229e-08 | 0.9999999999999968 |
| T42 | T (K) | 1.9850857e-11–2.1514089e-08 | 1.1912332e-07 | 3.5229276e-08 | 5.6957685e-08 | 0.9999999999999979 |
| T42 | Ps (Pa) | 3.9933911e-08–1.4539617e-06 | 2.2122077e-05 | 2.9818977e-08 | 5.4975106e-08 | 0.9999999999999992 |


## Separate terminal restart states

The actual old terminal restart fields were UR8, with separate retained filtered previous (GB) and current (GA) slots. GB is not an unfiltered instantaneous state at the terminal timestamp. Dates and clocks were matched to the corresponding new physical states. The following are extrema across the **separately evaluated** GA and GB strata, not an average of the slots:

| Case | Field | Maximum RMSE | Maximum L∞ | Maximum strong relative L2 | Minimum required r |
|---|---|---|---|---|---|
| T21 | U (m/s) | 5.5167566e-12 | 3.693934e-11 | 4.3797759e-12 | 0.9999999999999996 |
| T21 | V (m/s) | 3.0281954e-12 | 2.0516477e-11 | 5.1474146e-12 | 0.9999999999999997 |
| T21 | T (K) | 2.2617235e-12 | 1.3945289e-11 | 3.2800278e-12 | 0.9999999999999998 |
| T21 | Ps (Pa) | 5.5778633e-10 | 2.6561224e-09 | 1.0210188e-11 | 0.9999999999999999 |
| T42 | U (m/s) | 7.1093487e-11 | 1.423297e-10 | 5.042579e-11 | 0.9999999999999997 |
| T42 | V (m/s) | 5.4470536e-11 | 1.2615375e-10 | 2.7579144e-11 | 0.9999999999999997 |
| T42 | T (K) | 2.9880266e-11 | 8.3663743e-11 | 5.1116271e-11 | 0.9999999999999997 |
| T42 | Ps (Pa) | 1.9892597e-09 | 4.2074646e-09 | 4.0352315e-11 | 0.9999999999999999 |


Both state slots passed separately; agreement of daily means and these terminal states does not assert agreement at every unavailable instantaneous substep.

## Old storage precision, kept separate

Actual raw error metrics above retain the full unrounded numerical difference in SI. The old daily history stores UR4 in native units; emulate round-to-nearest-even on the new value in those units (Pa/100 for Ps) and independently inspect conservative storage intervals. Interval excess is evaluated in the native stored units and then converted once to SI. Across 9,744,384 primary samples, 4,878 (0.05006%) differed after rounding, with all matches/nonmatches counted directly. This is **not** bitwise equality at every stored point.

| Case | Field | Stored values | Different nearest-even values | Max excess outside raw rounding interval (SI) |
|---|---|---|---|---|
| T21 | U (m/s) | 1228800 | 217 | 1.0907e-11 |
| T21 | V (m/s) | 1228800 | 230 | 3.5382e-12 |
| T21 | T (K) | 1228800 | 179 | 4.5838e-12 |
| T21 | Ps (Pa) | 61440 | 14 | 4.6707e-10 |
| T42 | U (m/s) | 1966080 | 1402 | 5.8481e-11 |
| T42 | V (m/s) | 1966080 | 1650 | 1.0147e-10 |
| T42 | T (K) | 1966080 | 1135 | 2.2508e-11 |
| T42 | Ps (Pa) | 98304 | 51 | 6.8329e-10 |


The representation interval excess is a separate small diagnostic, not subtracted from physical error and not used to waive any gate. The terminal UR8 results and raw numerical errors support the tested compatibility at the stated tolerance; they are not a bitwise or mathematical-equivalence claim.

## Availability and remaining work

The restricted old executable, original raw data, and private run archives are **not distributed**, nor are they relicensed by this repository. Researchers should obtain authorized historical code and their own lawful inputs. These published aggregate observations and the documented methods are shareable; a replay is a separate actual run with its own source, compiler, inputs, receipts and output rights. The established public Slurm-based historical-driver workflow still requires its own actual scheduler/reference proof and has not been weakened to treat the private cloud launches as Slurm jobs.

The modern default strictly dry linear SB/SHIFTED operator and its independent nonlinear finite-difference verification are separate from this opt-in historical discretization. A true matched old dry steady AIM reference has not yet been verified. The portable reanalysis example supports independent input preparation and a thermal response experiment; its previously reported real October and Fu reconstructions did not prove steady convergence or exact published reproduction. These two historical benchmarks are not an ERA5 or Fu case. Current and later commits, final release wheel(s) and any claims exceeding this fixed scope require fresh evidence.
