# Independent nonlinear tangent-linear validation of ee528ad

**Scientific result:** All specified discrete physical-operator checks passed.
**Acceptance record:** Computation was explicitly authorized on the actual
merged revision while its main-push CI/Lint was pending. The original run
manifests and evidence preserve that status; confirm the matching main-push
checks in a separate acceptance record before final release. This is not
published-case agreement, steady-solver validation, or a proof of every
possible base, coordinate, resolution, or precision.

## Exact provenance

- Reviewed merged OpenLBM commit `ee528ad11335eaf19b0da456279433db85acbee1`, Git tree
  `b3e15e42556a0b938ccfa300678f834ce0b537a3`. Candidate build commit `c9373db628b585d23d25b5ae09b0ac64f882db4c`
  has the identical full tree and an empty source diff. Portable Release
  GNU 13.3.0 WSL Ubuntu 24.04.5 native build passed 15/15 CTest.
- Exact native SHA-256 `e327d6b5a64c1a91be140126b94722486e973663b5dd9dc70f9818e4c136a89c`. Fresh clean independent
  source checkout and runtime source hashes verified; actual system Python
  3.12.3 / NumPy 1.26.4, glibc 2.39, unique GNU OpenMP library SHA-256
  `9764c1d108d206ca681320d9111fbba20797e85e021198354dbc75a256dd1402` observed in all three FD processes.
- Independently reviewed reference `9ee68f59b89b224e254190b3284165db5953d627bdf36a008bb744ed4b57aa71`,
  adapter `7d291fc7b7930445fcac0a023ed35173079f67b5b4dccd139ac67c4b4e066dc6`, runner `df153b1da10cd999cd3f5d8304cc4fd6ae5036daa5598a58524cf8c610bad780`
  SHA-256s. Same v3 numerical functions/policy, with operational incremental
  checkpoints only. Verified original build/log/runtime record hash
  `7930dcdc662a361ff1a2e6368d6a5b0e31cd3427b1746c7deeedc18b57b2342c`.
- Exact PR build 51725219971 (10/10) and lint 51725219985 passed before
  authorization; merged-commit main-push build 51726352177 and lint
  51726352225 were pending at that moment. No fabricated post-merge CI result.

## Results

| Suite | Cases | Directions passed | Wall seconds | Peak child RSS KiB | Resolved C3 triplets |
|---|---:|---:|---:|---:|---:|
| smoke | 5 | 50/50 | 4.641 | 183720 | 58 |
| core | 84 | 504/504 | 56.071 | 919448 | 972 |
| quadrature | 8 | 48/48 | 8.778 | 198368 | 92 |

**97 cases, 602/602 directions**, all at common adjacent epsilon **0.1 and
0.05**. The total of actual suite computation wall times was
69.490 seconds on one logical CPU;
peak child RSS 919448 KiB. All three processes were
restricted to one CPU and a 2 GiB address-space ceiling, and all 97 per-case
NPZ hashes were independently verified by the path-free result summarizer.

Maximum absolute error, and maximum relative error for active references,
across **both** selected epsilon points and all directions/cases:

| Variable | RMS absolute | Linf absolute | Active RMS relative | Active Linf relative | Units |
|---|---:|---:|---:|---:|---|
| ζ | 2.15572e-18 | 9.05657e-18 | 4.45209e-08 | 4.64925e-08 | s^-2 |
| D | 4.36785e-18 | 1.79242e-17 | 2.77329e-08 | 2.21636e-08 | s^-2 |
| T | 1.76337e-12 | 1.19716e-11 | 6.41112e-08 | 9.83357e-08 | K s^-1 |
| π | 1.28185e-20 | 2.33439e-20 | 7.26493e-12 | 4.3516e-12 | s^-1 |

The predeclared bound is absolute floor + 1e-7 times the reference magnitude
(absolute floors ζ/D 1e-18 s^-2, T 1e-12 K/s, π 1e-14 s^-1).
The maximum fraction of the combined bound was
0.90849 (temperature). Near-zero fields
retain absolute checks; no meaningless relative error is asserted. This
table does not claim that every point of the full epsilon sweep passes;
reliable adjacent common points and all remaining order/mass criteria are
the explicit gate.

The independent cubic-bearing term identity resolved
1122 triplets, with observed order
1.999898784–2.000039752.
Maximum relative analytic difference-vector error RMS
0.000413524 and Linf
0.000330496, below the
predeclared 0.1 bound. The independently derived cubic coefficient identifies
structural zero directions; their lack of a cubic slope is not a failure.
Total FD and degree ≤2 remainder use the unchanged original field budgets.

Doubled-grid native relative difference ≤
1.11125e-12;
independent FD at identical fixed epsilon=0.00625 relative difference ≤
4.87864e-11.
Same-convention projected mass tangent difference ≤
5.95227e-17 Pa/s.
This is a consequence of the log-pressure tendency comparison, not an
independent proof of discrete global mass conservation. Raw/unprojected
flux, damping/projection masks and full sweep remain in the original JSON.

## Immutable evidence

Original raw run JSON hashes:
- smoke: `c7a78c55685cd4ff830920e3181f5c509fcb7e238c937b3bcc76326806be2959`
- core: `50de3aad3e5e11afb679b7a87775c2764a736c348f47815965a9c837505b5c16`
- quadrature: `be333cdc7f0da84ba45b22ed69f787be6e1add08cf9db0649a0f27d249429f78`

The [path-free machine digest](results-ee528ad-provisional.json) pins all
97 NPZ SHA-256 values, per-suite metrics, retained source/build provenance/C3
checks and execution receipt digests. Full numerical records (including
failed historical preflight attempts at 9ee865) remain separately archived
unmodified. Do not upload or commit their large raw arrays as source code.
After actual matching main-push CI success record final acceptance
separately, with reference to the same exact file checksums.

Scope: low-degree T3L3 and T7L5 dry hydrostatic equations, both storage
orders/schemes, five physical base paths, damped and undamped cases,
shifted/legacy diffusion controls and oversampling. The validation is
independent nonlinear F evaluated at B±εh and compared with physical
unpinned Lh; production solver, G/W, native SHT outputs and old-mode linear
derivatives are not reused as independent nonlinear calculations.
