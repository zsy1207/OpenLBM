# Comparing OpenLBM with historical LBM: experimental method (draft)

**Status.** Two independently executed historical LBM version 2.2 reference integrations and two modern same-input transient comparison runs are available, with independently verified source/run identity. Numerical results and actual main-push acceptance are documented separately in `public-method-ee528ad-certified-results.md` and `actual-main-acceptance-ee528ad.json`. The data-only validation and synthetic interface tests below establish preflight correctness, not physical agreement between the models. This document and the companion `archive_provenance.json` describe the method without distributing historical source code, private paths, basic states, forcings or field values. Exact reproduction requires legitimate access to the matching archives.

## 1. Scientific question and cases

We ask how the transient atmospheric responses of OpenLBM compare with the historical LBM when using the same archived basic state, heating and numerical grid. This is a controlled **same-input comparison**, not an assertion that every discrete equation, damping term or integrator is identical. Neither historical integration is treated as a converged steady state. The second case is a synthetic PNWI-like heating experiment, not a reproduction of the Fu et al. paper.

| Parameter | Winter classic case | Summer synthetic-heating case |
|---|---:|---:|
| Triangular spectral truncation | T21 | T42 |
| Full sigma layers | 20 | 20 |
| Gaussian latitude × uniform longitude | 32 × 64 | 64 × 128 |
| Nominal time step | 2,400 s | 1,200 s |
| Nominal integration duration | 30 days | 12 days |
| Nominal advances | 1,080 | 864 |
| Fourth-order hyperdiffusion e-folding time | 43,200 s | 7,197.12 s (the historical literal 0.0833 day) |
| Initial perturbations | zero | zero |
| Forcing components | archived heating only | archived heating only |

The winter case uses the archived NCEP winter basic state and historical classic heating on the T21L20 grid. The summer case uses the archived NCEP summer basic state on the T42L20 grid with an independently defined, synthetic heating profile. The archived T42 forcing was generated with a periodic horizontal Gaussian centered at 28.5°N, 73°E (Gaussian width parameters 4.5° latitude, 6° longitude) and the profile \((6.5/86400)[x\exp(1-x)]^3\) K s⁻¹, \(x=\sigma/0.45\). The sampled archived arrays and their checksums, rather than an independently regenerated approximation, are the comparison inputs.

## 2. Data contract and preflight

Use the archived full and interface sigma values directly, ordered surface-to-top. At every full level the interfaces strictly bracket the coordinate, and the interface array spans 1 to 0 monotonically. For three-dimensional grid-point arrays use `(level, latitude, longitude)`; for horizontal pressure arrays use `(latitude, longitude)`. Archive latitudes run north-to-south; native OpenLBM latitude order is south-to-north. Reverse that index explicitly on native input and output, and verify the native grid and level arrays on readback. Longitude samples start at 0° and increase uniformly without a duplicated 360° point. Verify Gaussian nodes and area weights independently. No spatial or vertical interpolation, pressure remapping, or rescaling of fields is required between each paired reference and comparison.

| Quantity | Units and meaning |
|---|---|
| Basic-state zonal/meridional wind | m s⁻¹, absolute vector components |
| Basic-state temperature | K, absolute temperature |
| Basic-state surface pressure \(\bar P_s\) | Pa, absolute pressure |
| Forced vorticity/divergence tendencies | s⁻² |
| Forced thermal tendency | K s⁻¹ |
| Forced log-surface-pressure tendency | s⁻¹, with pressure tendency in Pa s⁻¹ equal to \(\bar P_s\dot\pi\) |
| Historical response wind | m s⁻¹, perturbation |
| Historical response temperature | K, perturbation |
| Historical response surface pressure | Pa, perturbation (historical mb × 100) |

Reject nonfinite, missing, masked, dimensionally inconsistent, or mismatched inputs, rather than silently omit cells. Check absolute basic-state pressure ≥1 Pa and temperature >0 K. The T21 archive does not contain a redundant Pa s⁻¹ forcing array; derive it from the pinned log-pressure forcing and basic-state pressure. The T42 archive contains both forms and requires their numerical consistency. Audit the Gaussian-weighted global mean, RMS and peak of the vorticity/divergence forcing separately at every layer. Removing the physically inadmissible horizontal mean of vorticity/divergence when packing spectral forcing must not alter the intended forcing. If material mean removal is applicable, require independently reviewed historical evidence before comparing the effective forcings. In these two cases the inputs have exactly zero vorticity, divergence and log-pressure forcing; hence this issue does not alter their heating-only forcing.

An independent, data-only Slurm validation checked the archive SHA-256 pins and finite, correctly shaped inputs for both cases; it verified the zero forcings reported above. A separate data-only check independently verified Gaussian latitude/longitude and normalized weights. These checks did not integrate OpenLBM. The separate execution preflight then revalidated actual historical headers, reference-array parity where specified, and exact content hashes before the modern comparison. Future users must repeat the same preflight and reject modified files.

The historical reference is read from the checksum-pinned, native raw GT3 output for U, V, T, and surface-pressure perturbation. Verify big-endian Fortran record markers, 1,024-byte ASCII headers, float32 field representation, declared physical variable/unit, grid and vertical dimensions, correct daily timestamps and interval, no missing sentinel, and no trailing records. Convert numerical values to float64 and pressure from mb to Pa. For T42, the separately archived reference NPZ must match the decoded raw reference arrays and time coordinate exactly. For T21 the reference NPZ checksum documents archive provenance; the independently decoded raw records are the comparison reference. Do not substitute fields from an archive merely because they have the same shape. In particular, historical streamfunction and velocity-potential products cannot be compared directly with vorticity/divergence, and are not primary metrics here.

The accompanying `archive_provenance.json` records the verified input NPZ, historical reference NPZ, historical SYSIN and the four raw historical output SHA-256 hashes by case, plus constants/configuration. These hashes identify the actual data bytes, not a redistributable dataset or an execution-ready manifest. A reproducible modern run additionally records the accepted OpenLBM Git commit and tree, built-library SHA-256, imported Python binding SHA-256, locked manifest and driver SHA-256, packed forcing SHA-256, compiler/runtime environment, numerical thread count, job and outputs. The paired completed report and independent actual-main acceptance record provide these fields for the executed source/tree. The original execution lock recorded a pending actual main push at execution authorization and was left unchanged; the separate actual-main record verifies the later successful CI at the identical source/tree/native and exact run/CSV/manifest checksum pairs.

## 3. Physical constants, damping and known differences

Use the historical run's constants rather than OpenLBM defaults:

| Constant | Value |
|---|---:|
| Earth radius \(a\) | 6,370,000 m |
| Gravity \(g\) | 9.800000190734863 m s⁻² |
| Dry gas constant \(R_d\) | 287.040008544921875 J kg⁻¹ K⁻¹ |
| Heat capacity \(c_p\) | 1004.5999755859375 J kg⁻¹ K⁻¹ |
| Rotation \(\Omega\) | \(2\pi/86400\) rad s⁻¹ |
| Modern reference pressure \(p_{ref}\) | 100,000 Pa |

Initialize the modern model with raw archived grid-point basic-state values (no implicit spectral truncation), and verify exact field readback before integrating. Read back physical axes, momentum/thermal damping profiles and horizontal-diffusion mode from C ABI v2. The modern parameterization uses direct basic-state values and the same forcing arrays, while derivatives and tendencies are determined by the individual models' spectral and vertical operators.

Use the historical explicit relaxation times \(\tau_k\) in days, ordered surface-to-top:

- T21: three 0.5-day layers, fifteen 20-day layers, two 1-day layers.
- T42: three 0.5-day layers, one 5-day layer, fourteen 30-day layers, one 1-day layer, one 0.5-day layer.

The Newtonian cooling rate is \(1/(86400\tau_k)\). The historical momentum damping contains an additional ordinary altitude-dependent Rayleigh rate, even though the optional flow-dependent Rayleigh term is disabled:

\[
\alpha_k^{\rm extra} = \frac{1+\tanh[(z_k-z_{\rm top})/7000]}{30\cdot86400},\qquad z_k=-8000\log\sigma_k,
\]

where \(z_{\rm top}\) is the highest actual full level. Prescribe the sum of explicit and additional damping for modern vorticity/divergence; use the explicit rate alone for thermal damping and zero direct log-pressure damping. Independently verify any archived total rates before use.

For physical spherical harmonics \(n\ge1\), the historical momentum hyperdiffusion rate is proportional to \(([n(n+1)]^2-4)/[T(T+1)]^2\), where \(T\) is truncation, and the thermal rate uses the unshifted numerator \([n(n+1)]^2\). The modern fourth-order shifted momentum convention removes degree-one damping but normalizes with the shifted denominator. Therefore even this selected matching convention is not algebraically identical at all degrees. Modern API power is 2 for fourth-order diffusion. Use the exact historical e-folding times above; do not round the second case to two hours.

Known non-matched operators/time discretizations include historical AS versus modern SB vertical schemes; the historical implicit vertical diffusion setting (timescale 1000 days) is not represented by an identical modern operator; and the historical semi-implicit leapfrog scheme, two bootstrap advances and 0.05 Asselin filter differ from modern IMEX. No attempt is made to compensate by tuning coefficients to the output. Any sensitivity experiment altering these choices must be separately identified and is not a substitute for the primary same-input comparison.

## 4. Matching the recorded historical clock

The historical driver records fields before the next advance. Let \(m=86400/\Delta t\), and use nominal integer sample indices \(j\). The first day consists of \(j=1,\ldots,m-1\); subsequent day \(d\) consists of \(j=(d-1)m,\ldots,dm-1\). The final TEND state is not included. Samples have equal weight \(\Delta t\) within a day, and each daily mean is divided by the actual represented duration:

| Case | First day | All later days |
|---|---|---|
| T21 | 35 samples, 84,000 s | 36 samples, 86,400 s |
| T42 | 71 samples, 85,200 s | 72 samples, 86,400 s |

Daily metadata retains the historical noon timestamp \((d-\tfrac12)86400\) s; this is the label of the historical averaging interval, not the instantaneous sample time or its exact time centroid. When combining daily means, weight each day by the represented duration. Two modern startup choices are provided without conflating them:

- `clock_matched`: a single full modern IMEX step before nominal zero, approximating the elapsed old bootstrap time; 1,081 or 865 native steps over the full integrations.
- `zero_clock`: start from the unadvanced zero perturbation at nominal zero; 1,080 or 864 native steps. This sensitivity isolates the impact of the startup alignment imperfectly; it is not an exact reproduction of the historical leapfrog/Asselin startup in either case.

Averaging is performed over the response and not over absolute temperature/wind. The primary physical pressure perturbation is reconstructed **at every sample**, then averaged:

\[
\overline{P'_s}^{\,d} = \frac{1}{N_d}\sum_{j\in d}\bar P_s\operatorname{expm1}(\pi'_j).
\]

Here \(\pi'=\log(P_s/\bar P_s)\) denotes the log-pressure perturbation. This differs from exponentiating an already time-averaged log-pressure perturbation. Also save the linear pressure companion \(\frac{1}{N_d}\sum_j\bar P_s\pi'_j\). The linear wind and temperature transforms commute with averaging, so the averaged spectral state may be decoded for these quantities. The linear pressure companion must agree with directly averaging sample-linear pressure. The modern solver's successful finite time step is not a convergence criterion for steady-state balance.

## 5. Quantitative verification and reporting

Compare matching historical and modern daily mean perturbations for \(u',v',T',P_s'\) at the native coordinates before any visualization. Axis arrays, sample counts, daily durations, timestamps, and shapes must agree exactly in the aligned analysis files. Treat one day or one aggregated group as a vector; let \(x_i,y_i\) be the historical and modern values and \(w_i>0\) the normalized weights (sum one). Report:

\[
 b\equiv\sum_i w_i(y_i-x_i), \quad
 \mathrm{RMSE}\equiv\sqrt{\sum_i w_i(y_i-x_i)^2}, \quad
 E_{L2}\equiv\frac{\mathrm{RMSE}}{\sqrt{\sum_iw_ix_i^2}},
\]

\[
 r\equiv\frac{\sum_iw_i(x_i-\mu_x)(y_i-\mu_y)}
 {\sqrt{\sum_iw_i(x_i-\mu_x)^2}\sqrt{\sum_iw_i(y_i-\mu_y)^2}},\qquad \mu_x=\sum_iw_ix_i.
\]

Report historical and modern RMS, absolute and reference-normalized maximum error as supplementary statistics. Constant maps have undefined Pearson correlation; when the reference norm is zero, the corresponding relative error is undefined. Store undefined quantities as blank CSV cells rather than zero, ±1 or arbitrary epsilons. Reject invalid values and weights; do not silently intersect masks.

Primary spatial weights are archived Gaussian quadrature weights divided uniformly among longitude points, separately renormalized in each region. Report the global domain and a selected east Asia box (20–45°N, 105–145°E, points inside inclusive bounds). The box is a grid-point subset, not an exact polygon-area integration. For whole-column aggregates use area times the actual \(|\Delta\sigma|\) of each layer; retain equal-layer weighting as a sensitivity. Area × sigma thickness is **not** full atmospheric mass weighting; if a future mass-weighted statistic is needed, additionally multiply by \(\bar P_s/g\). Always include the 20 independent area-weighted level-wise metrics for u, v, and T. All-days metrics flatten the corresponding samples with area/vertical weights multiplied by each daily averaging duration; they are not the unweighted mean of per-day correlations. Global pressure perturbation separately has a signed column-mass equivalent \(4\pi a^2\langle P'_s\rangle_A/g\), not a declaration of strict mass conservation.

For each case/startup, report all-day and final-day metrics as compact tables, retain the complete daily/per-level/region CSV, and provide response maps/sections with shared physical units and color limits separately if permitted. The complete metric CSV has \(2(D+1)[3(K+2)+1]\) records for \(D\) days and \(K\) full layers: 4,154 for T21 and 1,742 for T42 per startup. Retain input/forcing/provenance checks and output hashes alongside the results. Report temporal drift or any disagreement rather than silently discarding it. These diagnostic statistics demonstrate agreement or disagreement for the tested transient responses; they cannot alone prove all linearized equations, or reproduce a published result.

## 6. Reusable interface and execution gates

See the [public examples guide](README.md) in this directory. It provides user-filled, hash-registered T21 and T42 templates, a path/units/rights contract, a sanitized version of the tested scientific driver, and the identical scientific calculation functions (AST record in `scientific-source-audit.json`). No historical dataset, original legacy source, filled private execution manifest or machine-local wrapper is distributed. Registered local archive hashes do not establish exact identity with the reference ledger unless explicitly verified. The public case templates use authorized user-selected absolute archive roots and output paths; the fixed reference checksums are in `archive_provenance.json`.

Pure model-free checks (Python, NumPy, and Git for the temporary checkout fixture):

```sh
python legacy_compare.py --self-test
python primary_metrics.py --self-test
python test_public_template.py
python test_legacy_method.py --driver-dir .
```

The checks cover malformed GT3 records, exact daily indices and durations, pressure-before-time-averaging, constant correlations, invalid weights and axes, the user data/path/checksum contract, and the two fixed cases using small artificial arrays. They do not use historical data or invoke the native model. The actual completed historical validation used checksum-pinned records in allocated Slurm compute jobs. The two primary modern executions instead used authorized actual WSL2 Linux: one CPU affinity per case, exclusive GNU OpenMP runtime, and 2 GiB per-process address-space cap. The private experimental execution was independently audited against its immutable input, output and source lock; the public driver retains the scientific computation but replaces site-specific path policy with explicit user-authorized archive containment. The public guide describes genuine Slurm or WSL2 execution, actual SHA registration, input preflight without model integration, and an explicit new-output integration. Do not run the scientific calculation on a shared-cluster login node or spoof allocation variables.

Once an authorized run finishes, compute the independently implemented metrics from the two aligned primary NPZ result files:

```sh
python primary_metrics.py old_primary.npz new_daily.npz primary_metrics.csv
```

The exact private execution wrapper also retained success markers, original output manifests, and verified lock metadata; the separate metadata-only research report validation checked those and the complete stat table. The private original wrappers and run records are intentionally not part of the public example. The actual dated source/run result has independent post-execution CI acceptance and is described in the [certified primary comparison](public-method-ee528ad-certified-results.md), [acceptance record](actual-main-acceptance-ee528ad.json), [scrubbed provenance](certified-ee528ad-scrubbed-provenance.json) and [separately labeled three T21 sensitivities](T21-sensitivity-appendix-ee528ad.md). None of the sensitivity cases replaces the primary comparison. At no point is statistical agreement or a successful time integration a guarantee of legacy equivalence or the validity of every linearized equation.

The physical comparison files `old_primary.npz`, `new_daily.npz`, `packed_forcing.npz`, filled `manifest.json` and `run.json` may contain restricted source-derived data and machine-local context; they are local verification artifacts rather than automatic public release artifacts. Before sharing a report or source lock, redact local paths, site/machine identifiers, user identifiers and private records. The public report contains only scientific methods, authorized anonymized/checksum provenance and aggregate statistics, not historical source code or original field arrays.
