# Dry historical full-output qualification (development snapshot)

**Scope and provenance.** Four actual historical dry TINTGR experiments,
each with two independently repeated old-model raw tapes, were compared
against separately executed modern-model output. This supplement records
the independently reviewed private local Python diagnostic candidate source **`e6d380411bc4f3a4faceaf1ab9b5380ee94d4501`**
(tree `47c29851e9e75e7870f87aafd431c50d63b23b46`), using the unchanged
verified Linux native library from source `d8ce9cc38cfb1a710e29c71054a163d5be8cde0d`
([CI run 52116443006](https://github.com/zsy1207/OpenLBM/actions/runs/52116443006),
native SHA-256 `ba66328c0252cc8d99f223a9bcddaecfdfef10834b79265464aae5a30ec0969f`).
The local candidate still identified itself as 0.3.0. This is measured
qualification, **not final published v1.0.0 artifact verification**.

## Diagnostic method

The historical daily API optionally returns all eight dry fields; its default
four-field schema is unchanged. It retains the existing U, V, T and physical surface-pressure perturbation
conventions. The four additional fields are native σ-level perturbations:

- **W (Pa/s)** is old full-level pressure velocity `OMGF` (old hPa/s × 100
  once), negative indicating anomalous ascent, not geometric w in m/s or the
  AS thermodynamic mass-adjoint ω/p matrix. Use the historical partial-layer
  pressure integral, with both fixed-background and perturbation terms.
  Evaluate each accepted physical pressure anomaly's log separately before
  averaging; taking the log of mean Ps changes the diagnostic.
- **Z (m)** is hydrostatic geopotential height perturbation at native σ,
  with zero lower-boundary height and the configured gravity (not total
  height, geopotential in m²/s², or fixed-pressure-interpolated height).
- **ψ and χ (m²/s)** are inverse spherical Laplacians of vorticity and
  divergence, with the global mean mode zero. Each historical accepted
  timestamp includes **both GA current and GB retained filtered previous**
  contributions. W, Z and the four core outputs use current GA only.
  The two-slot normalization does not double elapsed model time.

For example, at 1200 s the old first-day history accepts 71 samples
(85,200 s averaging duration); later days accept 72 (86,400 s).
The potentials have 142 and 144 contributions respectively. Bootstrap
and zero-weight initial samples are excluded. See the explicit [historical
dry formulation](legacy-tintgr-dry.md) and [June 2022 recipe](june2022-dry.md).
An independent evaluator used associated Legendre functions, Gaussian
quadrature, Fourier synthesis and direct hydrostatic/partial-pressure
integrals from the actual pre-update state witness; it did not call the
production diagnostic routines or reconstruct them from averaged U/V/Ps alone.
The evaluator's output agrees with the actual candidate diagnostic arrays
across the four cases to at most 3.79e−12 all-days relative L² and 5.90e−12
normalized maximum error.

## Measured independent same-input diagnostic comparison

The direct actual-candidate versus old reference comparison and the separate
independent state-witness evaluation pass the same frozen gates with concordant
metrics. Reference and comparison are on the same decoded physical input, native
Gaussian grid, full sigma levels, historical clock and dry model settings.
Both old reference tapes match in scientific payload. The table uses **one
weighted global metric per field across all daily means**, with Gaussian
area × layer thickness × actual averaging duration; the range is across
the four fields, not across individual days.

| Case | Additional diagnostic strata passed | Global all-days RMSE W [Pa/s] | Z [m] | ψ [m²/s] | χ [m²/s] | Four-field relative L² range |
|---|---:|---:|---:|---:|---:|---:|
| Archived T21L20 dry control, 30 days | 5,456/5,456 | 1.6923e−10 | 5.5169e−7 | 0.12190 | 0.044951 | 2.481e−8–2.572e−8 |
| Archived T42L20 dry control, 12 days | 2,288/2,288 | 1.0182e−10 | 1.4177e−7 | 0.019289 | 0.010163 | 2.516e−8–2.540e−8 |
| T42L20 archived NCEP summer, PNWI heating, 30 days | 5,456/5,456 | 3.6696e−11 | 4.2480e−8 | 0.0051856 | 0.0021771 | 2.510e−8–2.537e−8 |
| T42L20 ERA5 June 2022, identical PNWI heating, 30 days | 5,456/5,456 | 4.9149e−11 | 4.2950e−8 | 0.0052330 | 0.0023678 | 2.499e−8–2.545e−8 |

**18,656/18,656 additional distinct strata pass.** The minimum of the
16 all-days global anomaly correlations (four fields × four cases) was
0.9999999999999994 for the direct candidate comparison. Maximum absolute error anywhere across these tests:
W 5.794e−9 Pa/s, Z 4.306e−6 m, ψ 1.000 m²/s, χ 0.500 m²/s.
These are measured SI differences, without subtracting the old storage
rounding floor. Old daily UR4 precision explains the observed rounding-scale
residuals; the fields are not claimed bitwise identical.

Acceptance criteria were fixed before opening new differences: absolute
max/RMSE caps W 1e−6/1e−7 Pa/s, Z 1e−3/1e−4 m, ψ/χ 10/1 m²/s;
strong-reference relative L² ≤1e−5, normalized max ≤1e−4 and centered
correlation ≥0.999999, with independently defined weak/collapse rules.
Score each day and the all-days aggregate, every native σ layer plus two
layer-weighted aggregates, global and East Asia (20–45°N, 105–145°E).
This is supplementary to the pre-existing 15,276 core-field and GA/GB terminal
scientific gates, not an extra count of the same strata. The actual core daily
fields and both retained terminal checkpoint slots also remain bitwise equal
to separately executed merged-main new-only results, not to the old model.

## Interpretation and limitations

The old raw archives have daily W/Z/ψ/χ records, but no corresponding old
terminal W/Z/ψ/χ observations. Any such new terminal diagnostics are new-only;
old terminal agreement applies separately to the actual available core
fields. Humidity remains exactly zero on the old dry experiments and is not
a new prognostic/output mode. The PNWI forcing is independently reconstructed
from [Fu et al. (2024)](https://doi.org/10.1126/sciadv.adk9250); NCEP summer is
not a June climatology and ERA5 June 2022 is a single monthly mean, not the
authors' original basic state. The results show negligible differences for
these fixed dry integration experiments, **not** exact paper reproduction,
historical steady AIM equivalence, or general agreement of all trajectories
and all climates. The scientific gates must be repeated on the eventual
exact merged source and actual final release artifacts. Raw model/reference
fields or old restricted software are not supplied here.
