# Historical reference excluded: non-dry archive

The results previously recorded here used historical initial basic states with
nonzero water vapour, while OpenLBM uses its strict dry atmospheric operator.
Heating-only forcing did not make the historical basic state dry. These are
therefore **not valid dry-versus-dry reference results** and are not part of
current scientific acceptance. The versioned historical record and its
immutable provenance remain in repository history; it is not an active
benchmark or an approved replay ledger.

A replacement requires actual old integrations with exactly zero basic and
initial water, no water forcing, and verified zero-water history and complete
terminal restart evidence, followed by new same-input dry OpenLBM runs. A
separate [measured historical dry TINTGR snapshot](measured-historical-dry-e0355b10.md)
reports two actual new dry comparisons in private cloud compute; that report
never makes the excluded archive an approved replay ledger. See the
[dry-only experiment guide](README.md).
