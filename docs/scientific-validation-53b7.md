# Independent empirical dry-LBM acceptance — validation snapshot

Commit `53b7d23f1d6932d6d79f8f88606ca2d578c7ec07`, Linux CI run `52111136533`; this wheel still identifies itself as 0.2.0. Not a release record. Repeat on final release assets.

Real independently repeated old Fortran integrations (old classic dry TINTGR) vs actual modern wheel and separate exact clean source build; each comparison binds source/native/actual loaded library, day average, GA current and GB retained filtered previous endpoint, fixed sigma levels, q=0, and report-unit pressure perturbations in Pa. Not a claim of old steady AIM equivalence or fieldwise exact paper reproduction.

Daily metrics below: native Gaussian-area × layer-thickness (surface Ps: area only) × duration; daily sampling verified, no storage noise removed. Regional, per-layer, terminal, weak-signal and strong-signal checks were evaluated separately. **Field order:** u and v [m/s], T [K], ps [Pa].

|Case|Daily + terminal strata per binary|Global all-days weighted RMSE (u, v, T, ps)|Global all-days weighted relative L² range across u/v/T/ps|Minimum of four global all-days weighted anomaly correlations|Worst global relative L² across GA/GB|
|---|---:|---|---:|---:|---:|
|Archived dry control T21, 30 days|4154 + 268|4.6761e-08, 1.7145e-08, 1.9848e-08, 1.804e-06|2.497e-08–2.538e-08|0.9999999999999996|5.745e-12|
|Archived dry control T42, 12 days|1742 + 268|1.3782e-08, 8.977e-09, 5.807e-09, 1.1394e-06|2.522e-08–2.551e-08|0.9999999999999996|1.693e-11|
|Pakistan heating + archived NCEP summer, T42 30 days|4154 + 268|3.9776e-09, 2.5461e-09, 1.9025e-09, 2.3823e-07|2.499e-08–2.59e-08|0.9999999999999994|6.822e-11|
|Identical Pakistan heating + June 2022 ERA5, T42 30 days|4154 + 268|4.0639e-09, 3.2226e-09, 1.7724e-09, 2.4572e-07|2.518e-08–2.556e-08|0.9999999999999996|9.752e-11|

All **15,276/15,276 distinct strata per artifact passed**. The same domain tested by two independent artifacts is not twice as many unique strata. Old daily means are stored in binary32 (UR4); old GA/GB terminal fields in binary64 (UR8). The observed daily residuals are predominantly on the old storage-rounding scale; this does not imply pointwise or bitwise equality.

## Two Pakistan forcing cases

Identical digitized/reconstructed heating, peak 7.48684 K/day before T42 projection and 5.89783 K/day after projection. Native inclusive 24–33°N, 67–79°E box contains 15 cells and 96.4434% of projected squared heating weighted by Gaussian area and layer thickness. This region was fixed from the input before scores and is supplemental, not a release threshold. Only 15 of the 8,192 native horizontal cells lie in this predefined box; its local comparison is reported separately.

The ERA5 sensitivity uses the actual 37 pressure-level monthly mean U/V/T + true surface Ps (not sea-level pressure), 2-m T and 10-m winds for atmospheric near-surface anchors for June 2022. [Archive](https://gdex.ucar.edu/datasets/d633001/). NCSS supplied a 2° point subsample; each source column was vertically mapped by log-p interpolation bracketed above ground then periodically bilinear-interpolated componentwise to the Gaussian grid; no extrapolation or claim of conservative/co-rotating vector remapping. The old GT3 quantization was used identically for both codes; independent reconstruction recovered every rounded U/V/T input cell. Single month is not a climatology. The 30-day clock is synthetic.

|Background|Day 1 local worst-level area RMSE (u, v, T, ps)|Day 30 local worst-level area RMSE (u, v, T, ps)|nonidentical old/new rounded daily cells|
|---|---|---|---:|
|Pakistan heating + archived NCEP summer, T42 30 days|1.2206e-08, 1.3596e-08, 7.3226e-09, 7.8301e-07|2.4577e-08, 2.9138e-08, 2.8326e-08, 6.8066e-07|29,334/14,991,360|
|Identical Pakistan heating + June 2022 ERA5, T42 30 days|1.3631e-08, 1.2843e-08, 6.263e-09, 9.4286e-07|2.6713e-08, 3.9853e-08, 2.7247e-08, 1.4477e-06|33,052/14,991,360|

Engineering budgets fixed preoutcome: u/v/T absolute Linf ≤ 1e−4, RMSE ≤ 1e−5; Ps Linf ≤ 1e−2 Pa, RMSE ≤ 1e−3 Pa. Old-only weak RMS/peak/centered-RMS floors separately 0.01 m/s or K, 1 Pa. When strong, relative L² ≤ 1e−5, normalized Linf ≤ 1e−4, and centered r ≥ 0.999999; complete original constant/collapse rules retained. No post hoc threshold changes and no representability subtraction. Global and East Asia (20–45°N,105–145°E) at every level and each daily mean; aggregate equal- and sigma-layer weights; separate endpoints. The extra box is not a claim of validating all regions or climate regimes.

Exact-source science is separate from performance acceptance, release version bumps, GitHub-protected approvals, and independently testing actual rebuilt release artifacts. No raw restricted/research input or execution paths are distributed in this report.
