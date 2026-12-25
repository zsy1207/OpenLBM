# Independent nonlinear tangent-linear preflight (non-final)

**Source:** OpenLBM 9ee86543420d9871970b516cf6dc9de69ca64383 (tree c6635dd7f387445cb7a142e4b6ac17e9a94c93cb, after #89), verified library SHA256 62a71bf3b8cff2e72dcde6153eba7effb6aaca2e92ad0f670ddfbd47285548e4, GNU 14.2.0 Release portable build. This was explicitly authorized as a small synthetic preflight before final source freeze; no lab data, legacy executable, observation, or published-case result was used. Not final science acceptance.

## Gates and evidence

- Separate clean, offline cloned source snapshot, source Git tree, exact Python tracked blob checks and native shared library/build-record hashes passed; public V2 constants, basis, axes and effective basic state verification passed.
- Independent reference and adapter SHA256 remained unchanged. Direct native physical L once per direction; no production solver/pin/SHT/G/W used to construct independent nonlinear F. Six directional control types plus sparse harmonic controls. All global mean ζ/D directions were physically zero; uniform pressure perturbation at zero pressure damping was tested as a null.
- The first two attempts failed the *order classifier*, not the four-variable FD comparison. They are preserved, not overwritten:
  - v1 smoke run JSON SHA256 `e8077aa868b54b58c19eaed658a41011b76db664e412c1c9b7fb41a5ffeeaced`: 44/50 full directions pass, 50/50 pair-wise physical error/mass comparisons pass. Six purely linear directions were incorrectly classified as resolved cubic because a nearly zero projected tendency underestimated cancellation.
  - v2 smoke JSON SHA256 `81ad3534cfce4f8922adc94292c79cabe5175d7d136c3133b36bfdfe999aa401`: 48/50 full directions pass, 50/50 original physical gates pass. Two rest mixed divergence last triplets suffered projection cancellation of large linear hydrostatic scalar; total raw FD differences disagreed with a physically tiny cubic leading coefficient by ~e−21 s⁻², still far below the original field tolerance. The independent cubic-bearing terms alone matched the analytic difference with relative RMS 5.43e−11 and Linf 6.88e−11.
- Independently reviewed v3 isolates the only three terms capable of degree 3 (vertical momentum advection, vertical temperature advection, adiabatic conversion), and tests their centered derivative differences against the independent predicted coefficient. The total FD-vs-native gate, EPS, four physical RMS/Linf/relative/absolute limits, common adjacent pair and pressure-mass check are **unchanged**. Total versus predicted and degree≤2 term differences must also obey the sums of the original field budgets. Original v1/v2 archives and corrected policy/hash are recorded. No further tuning.

## Actual v3 results

| Suite | Cases | Directions passed | Wall (s) | Peak child RSS (KiB) |
|---|---:|---:|---:|---:|
| T3L3 smoke (both layer orders and σ schemes represented; rest, stratified, zonal, asymmetric and representable raw) | 5 | 50/50 | 10.110 | 200056 |
| T3/T7 quadrature (zonal and 3D, initial cubic-oversampled and doubled grids) | 8 | 48/48 | 12.238 | 217864 |

All 98 directions meet the full gates at the same adjacent pair ε=0.1,0.05.
Across **both** accepted points for all directions, maximum absolute error and
maximum relative error for active reference fields (not one selected best direction):

| Variable | RMS abs | Linf abs | Max active RMS rel | Max active Linf rel | Units |
|---|---:|---:|---:|---:|---|
| ζ | 2.156e−18 | 9.057e−18 | 4.365e−8 | 4.436e−8 | s⁻² |
| D | 4.368e−18 | 1.792e−17 | 2.773e−8 | 2.216e−8 | s⁻² |
| T | 1.757e−12 | 1.197e−11 | 6.285e−8 | 9.506e−8 | K s⁻¹ |
| π | 1.604e−20 | 2.954e−20 | 9.092e−12 | 5.342e−12 | s⁻¹ |

Near-zero reference magnitudes use the original explicit absolute floor; the
full bound is abs + 1e−7 × reference magnitude, not pure absolute error
alone. Worst observed fraction of combined field budget was 0.881.

Across 150 independently resolved cubic-bearing halving triplets:
observed order 1.999922–2.000104, worst relative analytic difference-vector
RMS 5.678e−4 and Linf 4.040e−4. The reliable total FD-minus-predicted and
noncubic derivative differences consume at most 0.342% of their original
combined error budgets.

Doubling the grid changed the actual native physical derivative by at most
1.111e−12 relative over active field RMS/Linf. The independent FD at fixed
ε=0.00625 changed by at most 9.345e−11 relative. All quadrature gates passed.
Same-convention projected pressure mass tangent difference ≤4.670e−17 Pa/s.
This last comparison is a consequence of the pressure-field agreement,
**not** an independent proof of discrete mass conservation; raw and
projected mass diagnostics and masks are in each full JSON record.

## Reproducibility

- Corrected preflight runner SHA256: `f98fd14926731b5a53ded0d416945d9b429ac30a38069381f9f57e3af3d4e615`.
- v3 smoke run JSON SHA256: `b80ec8c05891d22097df468ab192fe7dac67ada7e5793497175ab8a96164a952`.
- v3 quadrature run JSON SHA256: `3bd075290a400348a956410cd3c37c7d85f60ed42e2e34e0c1eb0bd0aee12701`.
- Original raw run JSON and per-case numerical arrays remain archived unmodified.
  The path-free [machine-readable digest](preflight-9ee.json) was derived from
  all four completed attempts, verifies every per-case NPZ SHA-256 and records
  each direction failure explicitly. It omits absolute paths and unrelated
  runtime details. The digest is not a substitute for the full numerical
  arrays; their original checksums allow later independent auditing.
  A new checkout can reproduce the cases with the runner linked from the
  [validation instructions](../README.md).
- This historical preflight does not include the 84-case core suite. The
  later [actual merged-revision result](results-ee528ad-provisional.md) and
  [final acceptance](acceptance-ee528ad.md) describe the subsequent full
  suite. Steady Krylov convergence, published-case replication and old-LBM
  agreement remain separate questions.

## Packaged runner equivalence

The preflight originally ran v3 SHA-256
`f98fd14926731b5a53ded0d416945d9b429ac30a38069381f9f57e3af3d4e615`.
The subsequently executed, pre-format runner `df153b1da10cd999cd3f5d8304cc4fd6ae5036daa5598a58524cf8c610bad780`
changes only module-location strings, atomic incremental checkpoint writing
and a read-only partial recovery command. All numerical functions, the
independent oracle, adapter, numerical policy and suite definitions are
unchanged. Synthetic fault-recovery and old/new final JSON byte-equivalence
checks passed; this packaging revision is not a new scientific run.
Neither the successful preflight nor the failed v1/v2 classifications is
relabelled as the final test of a later source revision.

The repository-formatted scripts retain their complete ASTs; see the [hash and AST equivalence record](format-equivalence-ee528ad.json).
