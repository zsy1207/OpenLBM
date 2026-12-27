# Reanalysis-driven transient experiments

The experiments were executed using OpenLBM source commit **ee528ad11335eaf19b0da456279433db85acbee1** ([actual CI, 10/10](https://github.com/zsy1207/OpenLBM/actions/runs/51726352177) and [Lint](https://github.com/zsy1207/OpenLBM/actions/runs/51726352225)). Executed native library SHA256: e327d6b5a64c1a91be140126b94722486e973663b5dd9dc70f9818e4c136a89c. They illustrate working reanalysis-derived inputs and important stability and validation failures. Finite time integration does not establish a steady response; these cases are not forecasts or observational attribution experiments. The original publication graphics, reanalysis input files and raw model arrays are not distributed in this repository.

## Prepare your own inputs

Acquire ERA5 under applicable data-provider terms. Use true surface pressure (sp, Pa), not mean sea-level pressure, and do not pass pressure/hybrid levels directly to the sigma-coordinate solver. The reference experiments used:

- October 2010: global 0.25 degree monthly 37-pressure-level U/V/T; average of all 31 recorded October daily true-Ps samples; same-month actual 2 m T and 10 m U/V for a near-surface anchor sensitivity. Monthly-field means are not a mean of subdaily sigma profiles.
- Summer: 132 monthly U/V/T pressure records, true Ps, matching 2 m T and 10 m U/V, June/July/August 1979–2022 (44 complete years). Monthly true Ps exclusively from the [Planette ERA5 archive on AWS](https://registry.opendata.aws/planette_era5_reanalysis/), snapshot 6YE1Z5DKSY64170PDQ6G, accessed 25 December 2026. Separate 1979 three-month CDS/AWS pilot had maximum difference about 1.01 Pa and weighted RMSE about 0.35 Pa. Formal 132-month Ps was not a splice of sources; provider processing need not be bitwise identical.
- At each monthly snapshot interpolate using true local Ps and valid adjacent above-ground pressure samples in log-pressure to native sigma, remap geographically to the Gaussian grid, retain masks. Do not bridge unavailable or underground endpoints. For near-surface missing brackets, the explicit anchor variant uses actual 2 m T and 10 m U/V, pressure approximated as `Ps exp(-g*z/(Rd*T2m))`; not original model-level measurements. Only interpolate through valid above-ground brackets, no top extrapolation. Require fully supported basics before constructing an operator; the reported full-grid runs use the anchor-prepared inputs, not the incomplete strict pressure-only diagnostic.
- October strict overlap 153,528 grid-level locations per field unchanged by anchors; lowest-three-level anchored area 94.88%, 26.17%, 1.41%, no others. Summer monthly average anchored areas: June 95.59/25.15/1.375%, July 95.56/28.08/1.374%, August 95.27/26.85/1.375%; upper 17 levels zero. Remap each month, then equal-year monthly averages, equal-duration July/August average. A pressure-first climatology over all-44-year common above-ground support was a **preprocessing sensitivity, not integrated**: full 163,840 points common, weighted U/V/T RMSE 0.0269–0.0310 m/s, 0.0232–0.0259 m/s, 0.0964–0.0986 K; local maximum T difference 8.24 K. Averaging and coordinate remapping need not commute.
- Prepare explicit native T42L20 NetCDF or `xarray.Dataset`: 64 Gaussian latitudes south-to-north, 128 longitudes east from zero, 20 full sigma and 21 half interfaces, absolute U/V (m/s), T (K), true Ps (Pa). For installed package and wheel users *(post-`0.2.0`, `main`)*, call `openlbm.prepare_basic_state` directly in Python—it converts recognized CF units to SI (matching `openlbm.convert_fields_to_si`), interpolates pressure-level or hybrid-sigma-pressure ERA5/NCEP/CMIP datasets in log-pressure onto `DryLBM` native sigma levels (with optional 2 m T and 10 m U/V near-surface anchors via `use_surface_anchors=True`), and bilinearly regrids horizontally onto the target Gaussian grid:

~~~python
import openlbm

ds = openlbm.prepare_basic_state(
    "era5_pl.nc",
    ps_source="era5_sfc.nc",
    surface_source="era5_sfc.nc",
    use_surface_anchors=True,
    truncation=42,
    nlev=20,
    output_path="basic.nc",
)
with openlbm.DryLBM.from_xarray(ds) as model:
    ...
~~~

Lower-level composable building blocks are also exported from `openlbm` and `openlbm.reanalysis`: `regrid_horizontal_to_gaussian`, `interpolate_pressure_to_sigma`, `interpolate_hybrid_to_sigma`, and `convert_fields_to_si`.

From a source checkout (not packaged in binary wheels), [examples/prepare_reanalysis_basic_state.py](../examples/prepare_reanalysis_basic_state.py) provides an optional CLI wrapper around `openlbm.prepare_basic_state` (including `--demo` to verify the pipeline on a synthetic dataset):

~~~bash
# Self-contained synthetic check from a source checkout (no external downloads required)
python examples/prepare_reanalysis_basic_state.py --demo

# Prepare a T42L20 native-sigma basic.nc via the source-checkout CLI wrapper
python examples/prepare_reanalysis_basic_state.py \
    --input era5_pl.nc --ps-file era5_sfc.nc --surface-file era5_sfc.nc \
    --use-surface-anchors -T 42 -L 20 --verify --output basic.nc
~~~

The OpenLBM writer also accepts already remapped arrays directly through its public interface:

~~~python
from openlbm.io import write_netcdf
write_netcdf(
    "basic.nc", {"u": u_native, "v": v_native, "T": T_native, "ps": ps_native},
    sigma=sigma_full, sigma_half=sigma_interfaces, lat=lat_gaussian, lon=lon_east,
    attrs={
        "vertical_coord_type": "sigma",
        "vertical_scheme": "simmons_burridge",
        "hdiff_momentum_mode": "shifted",
    },
)
~~~

Record source hashes, coordinates, data time statistics, masks and anchor rates, physical constants, complete damping profiles and numerical schemes. A basic-state NetCDF alone does not capture all model settings.

## Reproduction entry point

[examples/reanalysis_transient.py](../examples/reanalysis_transient.py) accepts user-input native NetCDF, generates the idealized October thermal Gaussian (or accepts thermal forcing), records options/hashes, actual-time-step left-endpoint daily means, separate endpoints and true trailing tendency. Record both requested and effective spectral projection: an explicitly raw run rejects inputs whose loaded model retains a projected basic-state provenance flag. Use a genuinely unprojected native input for the raw comparison. It checks amplitude every six hours; hard-stop maxima 100 m/s wind, 50 K temperature or 10% relative Ps anomaly; smaller 50 m/s, 15 K, 5% warnings are not a proof of linear validity below them. An independent GMRES check is optional and can fail. The original scientific runner actually executed the reported experiments. The portable entry point has passed CLI help, pure NumPy forcing/damping checks and exact pinned Ruff, not an additional formal model run. Actual installed package/native version and native library SHA are recorded, and optional expected input/native SHA arguments reject mismatches; the reference source label alone is not a runtime provenance guarantee.

The current portable runner uses the **modern strict dry linear** SB/SHIFTED
operator with either modern IMEX or RK4. `--profile classic` selects only the
historical-alternative damping rates; it never selects AS, `historical_shifted`,
or the optional [historical dry time integrator](legacy-tintgr-dry.md). Inputs
are U/V/T/true Ps and explicitly thermal heating, not interactive humidity,
convection or moist forcing. The actual successful model configuration,
including all six SI constants (radius, omega, gravity, r_gas, cp, p_ref),
spatial scheme/damping metadata and dry pressure convention, is saved in the
new run's final `manifest.json` via `get_physical_config()`. Use a matching
current API/native build; the earlier immutable run reports remain unchanged.
The modern packed surface-pressure perturbation is dimensionless `pi_prime`
(delta ln Ps), and its grid pressure anomaly is the *linear* `Ps_basic * pi_prime`
in Pa. Reported relative pressure anomalies divide by true basic Ps; they are
not the nonlinear physical pressure history of `LegacyTintgrDry`. No historical
dry AS/KE reanalysis reproduction is claimed by this runner.

~~~bash
python examples/reanalysis_transient.py --self-test
python examples/reanalysis_transient.py --basic basic.nc --output october-check --days 1
python examples/reanalysis_transient.py --basic basic.nc --output october-projected --projection projected --profile october --dt 900 --days 30 --steady-check
~~~

## October 2010: stability experiment

Idealized thermal source centered 135E/30N/sigma 0.45447, Gaussian standard deviations 10 degrees, 6 degrees and 0.15, periodic longitude; normalize the discrete native maximum to 4 K/day then convert to K/s. The separate explicit Gaussian formula matched actual forcing to relative L2 1.17e-16. It is not observed heating. SB, SHIFTED order-2 horizontal e-fold 86400 s, 20-day momentum/15-day thermal baseline damping plus squared surface (sigma > 0.7, coefficient 1/day) and top (sigma < 0.06, coefficient 1/(2 days)) terms, no pi damping.

| Basic state and scheme | dt (s) | days | final relative energy-scaled true tendency | final-day endpoint max T anomaly (K) |
|---|---:|---:|---:|---:|
| Raw / IMEX (unguarded original) |1800|30|1.198e9|grossly unphysical|
| Raw / IMEX |1800|10|25.8583|19.997|
| Raw / IMEX |900|10|25.8679|19.664|
| Raw / RK4 |600|10|25.8638|19.555|
| Projected / IMEX |1800|10|1.0030|6.364|
| Projected / IMEX |900|10|0.99094|6.363|
| Projected / IMEX |900|30|0.61855|8.919|

![Controlled October stability diagnostics](images/oct2010_stability.png)

The original raw trajectory is physically invalid, despite numerically finite states: day-30 fixed-pressure supported area only 1.09% at 200 hPa and 3.97% at 850 hPa. dt/2 and independent RK4 did not remove rapid growth. A zero-forcing 0.01 K thermal seed increased the raw day-5-to-day-10 area/sigma-weighted quadratic amplitude proxy 491-fold; projected decayed, while zero initial state/zero forcing stayed exactly zero. Degree >=29 share of squared T coefficients was raw 0.2414 vs projected 0.00611 (not a physical-energy spectrum). This supports a spatial/basic-state representation sensitivity, not a proof of the continuous physical or discrete-operator mechanism.

Projection is not lossless: weighted raw-to-projected RMSE U/V/T/Ps 0.4945 m/s, 0.3230 m/s, 0.973 K, 1968.85 Pa; max local Ps difference 19458 Pa. Projected day-30 **endpoint spatial max** anomalies u/v/T/Ps 38.819 m/s, 18.401 m/s, 8.919 K, 1668 Pa (max relative Ps 1.677%). Pressure area support 100% at 200 hPa and 95.438% at 850 hPa; East Asia endpoint mean height +42.189/-2.409 m. Day 26-to-30 four-field relative L2 0.187–0.224. Independent energy-scaled GMRES tol 1e-9, max 1500, restart 60 failed both raw/projected (actual residual 0.98397/0.98289). **Neither verified steady convergence nor raw/projected equivalence.**

## Fu et al. (2024): reconstruction, not exact reproduction

[Fu et al., Science Advances 10, eadk9250 (2024)](https://doi.org/10.1126/sciadv.adk9250) used T42L20, 30 days, PNWI heating on Jul–Aug (Exp 1) and June (Exp 2), and central India heating on Jul–Aug (Exp 3). Original raw inputs/responses and complete numerical settings were not supplied in reproducible arrays. We use reconstructed 44-year climatologies, not authors’ identical basics.

Obtain the public [CC BY 4.0 Zenodo code/figure archive](https://doi.org/10.5281/zenodo.10822010), and extract only source member Pakistan/figs/figs7.eps (552,237 B, SHA256 50a7404c462fa4722251fdec8434ff65632f67c5c4174814831ebb0c3176d0fb, corresponding to the heating figure). [examples/reconstruct_fu_forcing.py](../examples/reconstruct_fu_forcing.py) requires SciPy, parses text without executing or downloading EPS, recovers visible central 20-level profiles and constrained horizontal nodes (21 PNWI, 22 central India), fits a Gaussian, and provides an alternative retaining identified nodes with unknown tails capped below 1 K/day at level 8. Exp1/2 same candidate, peak PNWI/India ~7.49/5.97 K/day. Unknown tails are assumed; not original author fields. Reference generated NPZ SHA 105747d2622842b195fd26554ce9bf36cbe4ab2600f79372b1a256dbcf3a91fb; different SciPy/NumPy builds may differ in last bits. The published example digitizer was independently executed on the exact existing public EPS: same identified masks, primary PNWI/India relative L2 to reference 6.01e-12 / 4.45e-11; smooth sensitivity 8.84e-11 / 4.31e-10. The digitizer writes its own manifest and hashes.

~~~bash
python examples/reconstruct_fu_forcing.py --eps figs7.eps --output heat-candidates
python examples/reanalysis_transient.py --basic july-august-native.nc --fu-candidates heat-candidates/forcing_candidates.npz --experiment 1 --profile classic --projection raw --dt 600 --days 30 --output fu-exp1 --steady-check
python examples/reanalysis_transient.py --basic june-native.nc --fu-candidates heat-candidates/forcing_candidates.npz --experiment 2 --profile classic --projection raw --dt 600 --days 30 --output fu-exp2 --steady-check
python examples/reanalysis_transient.py --basic july-august-native.nc --fu-candidates heat-candidates/forcing_candidates.npz --experiment 3 --profile classic --projection raw --dt 600 --days 30 --output fu-exp3 --steady-check
~~~

All three shared preregistered historical alternative damping (not published Fu settings): thermal tau days surface-to-top [0.5, 0.5, 0.5, 5, fourteen 30s, 1, 0.5]; momentum rate plus (1+tanh((-8000 ln(sigma)+8000 ln(sigma_top))/7000))/(30*86400); SHIFTED order-2 horizontal e-fold 7197.12 s (0.0833 day), SB, IMEX dt 600 s. Legacy normalization and implicit vertical diffusion differ. Same raw projection choice and 256 MiB preconditioner budget. Each actual five-day preflight passed and continued the same state to 30 days. A uniformly projected family remains a prepared, unexecuted follow-up. No parameters were changed to fit the published patterns.

| Exp | day-30 true relative tendency | day-30 endpoint max u/v (m/s) | endpoint max T (K) | endpoint max relative Ps | GMRES true residual | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.147799 | 2.43/2.10 | 1.719 | 0.0907% | 0.000262974 (not converged) | bounded transient; not steady |
| 2 | 1.403169 | 49.05/19.18 | 31.160 | 0.5617% | 4.075564e-05 (not converged) | amplitude warning; physical interpretation fails |
| 3 | 0.090819 | 3.29/1.95 | 1.026 | 0.0617% | 0.0003513419 (not converged) | bounded transient; not steady |

Whole-window maxima across 120 six-hour checks per experiment (u/v/T/relative Ps): Exp1 2.800/2.380 m/s, 1.831 K, 0.09460%; Exp2 49.052/19.176 m/s, 31.160 K, 0.56174%; Exp3 4.091/2.175 m/s, 1.317 K, 0.06757%. All independent GMRES checks failed tol 1e-9. Exp2 first exceeded the smaller warning at day 26.5 (T≈15.45 K), then endpoint days 27–30, with day 30 T 31.16 K. Numerical finiteness does not make this a physically validated perturbation.

### Published figure-bin comparison

Independent reference from public main EPS member Pakistan/figs/fig7.eps (same CC BY archive, SHA256 73f8b1984b649734198e84ecd9b7880727f5fcf777943912e5e5251d40adb6ae, CRC32 4208284114). No original graphics or raw reference arrays are distributed. Text-only vector color-bin digitization used encoded plate-carree 0–180E/0–60N axes, 1.44 pt/degree, colorbar stripe boundaries/printed ticks, nonzero winding polygon inclusion and five-point ±1e-4 pt dither at native nodes. Retain only consistently explicit painted colors; unpainted central/unknown not zero, saturation one-sided. Hov axes cover 1–22.5 days, samples 2–22, lon 1–180E.

For maps use Gaussian area weights/common finite support; Hov equal day/lon after Gaussian latitude mean. Compute interval hit for x in [lo,hi], sign agreement for definitively signed intervals, RMSE of distance max(lo-x,x-hi,0), and midpoint centered r/RMSE only on finite two-sided intervals. These are conditional image-bin diagnostics, **not full-field r or error against authors’ raw arrays**.

| panel | common/painted/sampleable | finite midpoint n | midpoint r | midpoint RMSE | interval-distance RMSE | bin hit | sign agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 256/256/1386 | 256 | 0.901 | 4.40 | 3.29 | 32.1% | 100.0% |
| B* | 391/391/1386 | 317 | -0.034 | 13.22 | 14.49 | 5.3% | 71.0% |
| C | 289/289/1386 | 289 | 0.798 | 2.81 | 1.68 | 34.7% | 100.0% |
| D | 242/271/1386 | 237 | 0.184 | 5.02 | 4.47 | 19.4% | 64.0% |
| E* | 286/338/1386 | 269 | -0.022 | 8.60 | 9.10 | 6.9% | 47.9% |
| F | 226/272/1386 | 226 | 0.356 | 4.45 | 3.59 | 5.8% | 50.3% |
| G | 99/99/1386 | 92 | 0.014 | 7.59 | 6.54 | 8.2% | 55.8% |
| H* | 197/197/1386 | 188 | 0.128 | 16.86 | 16.15 | 5.4% | 56.2% |
| I | 41/41/1386 | 41 | 0.199 | 8.25 | 7.06 | 6.9% | 56.2% |
| J | 764/764/1323 | 764 | 0.886 | 2.81 | 2.05 | 22.1% | 98.6% |
| K* | 593/593/1323 | 455 | 0.453 | 7.78 | 8.02 | 19.6% | 74.2% |
| L | 431/431/1323 | 431 | 0.835 | 1.89 | 1.13 | 33.2% | 99.2% |

A–C: 200 hPa height; D–F: 850 hPa height; G–I: 200 hPa RWS in 10^-11 s^-2 (paper caption s^-1 is dimensionally inconsistent); J–L: Hov height; height m. Starred June B/E/H are physically suspect day-30 diagnostics, K belongs to this transient but samples earlier days. A r=0.901 conditional on 256/1386 painted nodes is not a whole-map result.

### Region and lag

| Exp | East Asia endpoint Z200/Z850 (m) | PNWI endpoint RWS200 (10^-11 s^-2) | EA Hov day 7/25 (m) | first day >= half positive day 25 mean | pressure support 200/850 |
|---|---:|---:|---:|---:|---:|
| 1 | 5.94/-0.56 | -1.933 | 4.11/8.91 | 8 | 100.0%/95.3% |
| 2 | -4.26/0.18 | -7.618 | -1.05/-7.98 | — | 100.0%/95.3% |
| 3 | 3.07/-0.37 | 0.329 | 0.52/5.97 | 15 | 100.0%/95.3% |

Day-30 endpoint spatial means (not full-day mean): East Asia 26–33N, 105–122E; PNWI 24–33N, 67–79E. Central India figure-bin diagnostics use 18–27N, 74–86E, while mechanism region uses 15–25N, 73–85E; these are distinct predeclared diagnostics. Hov daily means Gaussian latitude-weighted 30–40N then 105–115E mean; half-positive-day25 is a diagnostic indicator, not original paper timing.

- Exp1 upper/Hov conditional r=.901/.886, day 7 +4.11 m, half day 25 value first day 8; PNWI negative RWS and baroclinic sign partially recover features. Far east 130–180E day 25 mean absolute height 2.12 m vs 8.91 m at 105–115E. East Asia lower height -0.56 m opposite upper +5.94 m, so quasi-barotropic eastern anticyclone not verified; lower-level/RWS matches weak.
- Exp2 original June stronger response not corroborated: warning, near-zero/negative upper/lower map r, East Asia day 25 -7.98 m. Preserve as failure, not credible physical attribution.
- Exp3 upper/Hov r=.798/.835; day 7 +0.52 m and half-value day 15, weaker/slower than Exp1 but day 25 +5.97 m, not absent. Lower/RWS matches weak.

### Physical plotting recipe

From archived spectral response and actual basic state, convert sigma perturbation to fixed-pressure anomaly at sigma0=p/Psbar: `I(q-prime_sigma)` minus `(ps-prime/Psbar)*I(d qbar/d ln(sigma))`. Hydrostatic phi-prime on sigma is G times T-prime; fixed-p correction adds Rd times I(Tbar) times ps-prime/Psbar; divide by g for height. Use above-ground adjacent support only. Recompute fixed-p divergence/vorticity, then conservative linear `RWS = -div(eta_bar*vchi_prime + zeta_prime*vchi_bar)`; require complete global support, use spherical derivatives, units s^-2. Use horizontal stationary [Takaya–Nakamura WAF](https://doi.org/10.1175/1520-0469%282001%29058%3C0608%3AAFOAPI%3E2.0.CO%3B2), actual case-specific U/V basic state and radian derivatives, masking singular regimes. Hov WAF of daily mean, not mean of instantaneous quadratic WAF. Plot same height/RWS panels and wind vectors, Hov with interval-limited reference comparisons, terrain mask, warning labels and actual extrema.

**Conclusion:** actual reanalysis-derived transient tests and partial published-pattern reconstruction; no validated exact reproduction or steady solution. Do not tune away failed runs.

## Executed experiment artifact digests

For provenance, these are SHA256 hashes of the immutable numerical run manifests and comparison summary underlying the report. They are identifiers, not downloads or claims that user-supplied data match those inputs.

| Artifact | SHA256 |
|---|---|
| October original raw run | 4a2c9263a17bccf07a5ce877aa481243d5f319c2eee07b42ba62cfd06254ca24 |
| October six controlled trajectories summary | dcc7418e6c129cffb67e99044201539088dce80546802e61afa0773c37d2dfd5 |
| October raw RK4 run | 55ec974916a15117dbb60da8b0be672b3ce96f6350a1b20f2c0c1ad2a6e7f30b |
| October projected run | 6f8d004f49984a2d841c52c51325a50f76c341cadf41731f0659ce36f1c2c1db |
| Fu Exp 1 run | 1f325426404de1964eb8ed4d4c71a644b06de386b13a87fd3e553b6de4871545 |
| Fu Exp 2 run | 8a1b8b2dc2700c2a999bd9a00702d28a68dac53f69d4be57a4f699b9c1eeed0c |
| Fu Exp 3 run | 8530abb9170bd8fda292d9e64600d6dd35e98146baca7a3a64b49577c5aae182 |
| Fu independent vector-bin reference | c08b56c579e9a89b4969e34f074609abe649e06be9ad0a61283d2c153e81b018 |
| Fu final quantitative comparison | cdb4b84d48c8b7daa4fdc655e501f2c1a2f3bc7e143ce89a26b66ff0abb3115a |

## Attribution

Contains modified Copernicus Climate Change Service information 2026. Neither ECMWF nor the European Commission is responsible for this use of Copernicus data. ERA5 [Climate Data Store](https://cds.climate.copernicus.eu/), [Copernicus licence](https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products), [Hersbach et al. (2020)](https://doi.org/10.1002/qj.3803), and [Planette ERA5 archive](https://registry.opendata.aws/planette_era5_reanalysis/). Follow the applicable terms for data you acquire.

Fu, Zheng-Hang; Zhou, Wen; Xie, Shang-Ping; Zhang, Ruhua; Wang, Xudong (2024), Dynamic pathway linking Pakistan flooding to East Asian heatwaves, [article](https://doi.org/10.1126/sciadv.adk9250), and [code/figure archive](https://doi.org/10.5281/zenodo.10822010), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The digitizer and figure-bin diagnostics are independent adaptations, not original software or data. Included October stability image was generated from the stated experiments, not original author artwork.
