# Final acceptance of the independent nonlinear FD suite (ee528ad)

The exact merged source [ee528ad11335eaf19b0da456279433db85acbee1](https://github.com/zsy1207/OpenLBM/tree/ee528ad11335eaf19b0da456279433db85acbee1)
was accepted for the **defined low-degree physical tangent-linear suite**.
The exact matching main-push [build/test workflow](https://github.com/zsy1207/OpenLBM/actions/runs/51726352177)
completed **10/10 jobs successfully**; [lint](https://github.com/zsy1207/OpenLBM/actions/runs/51726352225)
completed **1/1 successfully**. The PR build/test and lint had already passed
before the authorized computation. The source tree, candidate native build,
locked runner and original evidence are unchanged.

[Original numerical report](results-ee528ad-provisional.md) and
[original path-free digest](results-ee528ad-provisional.json) intentionally
retain the then-pending main-push status. This separate [final acceptance
record](acceptance-ee528ad.json) references the same hashes. It does not
overwrite or relabel the raw records or run a different code version.

Independent raw review confirmed **97 cases, 602 directions, 1204 selected
epsilon points, 1122 resolved cubic order checks, 9632 reliable drift
triplets under the original budgets, and 192 quadrature field checks**.
All 97 per-case numerical-array checksums were verified. The maximum
per-field errors, exact source/runtime manifests, full raw-result hashes,
and measured one-CPU runtime/RSS are in the original numerical report
and digest. No tolerance, epsilon, direction mask, or reference equations
were changed after this accepted run.

Acceptance record SHA-256: `5652a8e32ef3adac038c914bec68555c27d6ceff565a2c705927d1b1ac817638`.

Scope is the declared deterministic, bounded independent dry-sigma
nonlinear FD check of physical L. It neither establishes quantitative
agreement with a different old LBM or a published case nor proves general
nonlinear model accuracy or independent discrete mass conservation.
