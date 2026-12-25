# Supplement: three T21 legacy-comparison sensitivities

These independently audited, pre-registered finite-time calculations supplement the [accepted primary report](public-method-ee528ad-certified-results.md). They **do not replace** either primary comparison. No T42 sensitivity or published-paper verification is claimed. All four T21 calculations use the same approved source/tree/native, archived initial basic state and heating, exact Gaussian/sigma levels, damping and historical observation windows. The starts, native timestep or vertical convention are changed alone as specified; no fitting to the historical response was performed.

- Actual source `ee528ad11335eaf19b0da456279433db85acbee1`, tree `b3e15e42556a0b938ccfa300678f834ce0b537a3`, native SHA-256 `e327d6b5a64c1a91be140126b94722486e973663b5dd9dc70f9818e4c136a89c`. [Actual main CI](https://github.com/zsy1207/OpenLBM/actions/runs/51726352177) 10/10 and [Lint](https://github.com/zsy1207/OpenLBM/actions/runs/51726352225) 1/1, with separate [primary acceptance record](actual-main-acceptance-ee528ad.json) SHA-256 `0ab1f36e2156c459f79b231f9287a59b843dfcbccffbb32392847942399f0393`.
- Verified separate source/run-acceptance record SHA-256 `5864371748e91123d8bff3d619ed73d7347454137a403cff15967511729a15f8`. Full independently audited sensitivity metadata SHA-256 `0c9ef46641d11f6efe244d3f0cff65a733ae778d9b99b574c5e010f32fd55999` (private original; no paths/field arrays published). Earlier two-sensitivity record `b8e9256b573dd864446c43b21f661e46eec32f51cc68ec24846e2560b0925d74`; pre-registered startup/time refinement plan `009b4b496c4a119ef00db22327531ebff5a718f0c5b2d3ef5ec10bcae1b60b26`; pre-registered vertical-scheme plan `ccca567a443475be85e90aaf41f81893dfd6a365e99b7fd46ebb49ec56a8045d`.
- Each variant and reference has 4,154 complete metrics rows. This supplement rechecks exact run/CSV/locked-manifest SHA and the selected global rows and arithmetic against the original metadata; field-derived sensitivity differences were independently reviewed in the research workflow. No field NPZs were read to create this appendix.

## Experiment definitions

| Case | Isolated change | Actual native advances | Nominal observation interval | Native elapsed (s) |
|---|---|---:|---:|---:|
| Primary SB (reference) | None: SB, clock matched | 1081 | 2400 s | 10.3153 |
| Zero clock | Start at unadvanced zero (no extra startup step) | 1080 | 2400 s | 9.5198 |
| Half native dt | Two 1200 s substeps per original 2400 s interval, same startup elapsed time | 2162 | 2400 s | 15.6447 |
| LegacyMidpoint | LegacyMidpoint (enum 1), same 2400 s and clock-matched startup | 1081 | 2400 s | 9.3774 |

The daily windows remain 35 samples on day 1 and 36 samples on later days for all variants; duration-weighted analysis uses identical observation timing. The clock-matched primary contains one extra whole 2400 s modern startup step. The half-native-dt variant keeps this elapsed startup and all nominal sample times fixed, not a 1200 s replacement for the historic observation stride. The alternate vertical configuration is not old AS: it uses native `LEGACY_MIDPOINT` on the same full/half sigma levels. Actual hydrostatic alpha/G-over-R readback matches the expected log-depth convention, with maximum absolute error 1.387779e-17; the maximum same-grid difference from SB is 0.1864493, and the top alpha changes from 0.6931472 to 0.8795964. Recorded damping profiles, packed forcing, axes, manifest and daily window checks passed. No old AS equivalence is implied.

## Against historical LBM: global weighted metrics

Area weighting is Gaussian quadrature; the 3D whole-column aggregate additionally weights by actual sigma thickness and all-days by represented duration (not true mass weighting). Bias and RMSE are in each variable’s physical units. Relative L2 is normalized by historical reference RMS; Pearson r is centered and weighted.

### All 30 days

| Mode | Field | Unit | Weighted r | Bias (new−old) | RMSE | Relative L2 |
|---|---|---|---:|---:|---:|---:|
| Primary SB (reference) | u | m s-1 | 0.9735762 | -0.005410032 | 0.4905931 | 0.2575272 |
| Primary SB (reference) | v | m s-1 | 0.9141901 | -0.0005716305 | 0.3461244 | 0.4904551 |
| Primary SB (reference) | T | K | 0.9496725 | 0.009695591 | 0.2801288 | 0.3511125 |
| Primary SB (reference) | ps_Pa | Pa | 0.9842663 | -0.03743688 | 14.11162 | 0.1856586 |
| Zero clock | u | m s-1 | 0.9736194 | -0.005810938 | 0.4894603 | 0.2569326 |
| Zero clock | v | m s-1 | 0.9143591 | -0.0005710361 | 0.3453614 | 0.4893739 |
| Zero clock | T | K | 0.9497501 | 0.009152528 | 0.2794857 | 0.3503065 |
| Zero clock | ps_Pa | Pa | 0.9844192 | -0.03694071 | 14.02083 | 0.1844641 |
| Half native dt | u | m s-1 | 0.9735738 | -0.005609839 | 0.4903988 | 0.2574252 |
| Half native dt | v | m s-1 | 0.9141165 | -0.0005726027 | 0.3459946 | 0.4902712 |
| Half native dt | T | K | 0.9496544 | 0.009692096 | 0.2799957 | 0.3509457 |
| Half native dt | ps_Pa | Pa | 0.9843591 | 0.005764522 | 14.05129 | 0.1848648 |
| LegacyMidpoint | u | m s-1 | 0.9737231 | -0.005480986 | 0.489446 | 0.2569251 |
| LegacyMidpoint | v | m s-1 | 0.9140472 | -0.0005801122 | 0.3461175 | 0.4904453 |
| LegacyMidpoint | T | K | 0.9497791 | 0.009654752 | 0.279589 | 0.3504359 |
| LegacyMidpoint | ps_Pa | Pa | 0.9841263 | -0.03795199 | 14.15118 | 0.1861789 |

### Day 1

| Mode | Field | Unit | Weighted r | Bias (new−old) | RMSE | Relative L2 |
|---|---|---|---:|---:|---:|---:|
| Primary SB (reference) | u | m s-1 | 0.9989584 | 9.654677e-05 | 0.009561446 | 0.05194657 |
| Primary SB (reference) | v | m s-1 | 0.997998 | 1.416192e-06 | 0.0105908 | 0.06600758 |
| Primary SB (reference) | T | K | 0.9946844 | 0.0005249921 | 0.008451955 | 0.1016989 |
| Primary SB (reference) | ps_Pa | Pa | 0.9991652 | -0.0002831789 | 0.5951516 | 0.04111169 |
| Zero clock | u | m s-1 | 0.9993135 | -0.000194499 | 0.009349574 | 0.05079548 |
| Zero clock | v | m s-1 | 0.9983955 | 1.293698e-05 | 0.01187967 | 0.07404054 |
| Zero clock | T | K | 0.9947291 | -0.0005155554 | 0.00853988 | 0.1027569 |
| Zero clock | ps_Pa | Pa | 0.9998834 | -0.0003585665 | 0.6842483 | 0.04726629 |
| Half native dt | u | m s-1 | 0.9989659 | 5.891775e-05 | 0.009508727 | 0.05166015 |
| Half native dt | v | m s-1 | 0.9979943 | 2.60999e-06 | 0.01060117 | 0.06607221 |
| Half native dt | T | K | 0.9946844 | 0.0005240948 | 0.008449555 | 0.10167 |
| Half native dt | ps_Pa | Pa | 0.9991678 | -0.0002465833 | 0.5942959 | 0.04105258 |
| LegacyMidpoint | u | m s-1 | 0.9989056 | 8.908712e-05 | 0.009818495 | 0.05334309 |
| LegacyMidpoint | v | m s-1 | 0.9979129 | 4.372993e-07 | 0.01077042 | 0.06712712 |
| LegacyMidpoint | T | K | 0.9947112 | 0.0005239958 | 0.008426855 | 0.1013969 |
| LegacyMidpoint | ps_Pa | Pa | 0.999162 | -0.0002840974 | 0.5956915 | 0.04114899 |

### Day 30

| Mode | Field | Unit | Weighted r | Bias (new−old) | RMSE | Relative L2 |
|---|---|---|---:|---:|---:|---:|
| Primary SB (reference) | u | m s-1 | 0.9582684 | -0.01442975 | 0.8089479 | 0.3346698 |
| Primary SB (reference) | v | m s-1 | 0.8563179 | -0.002158448 | 0.639147 | 0.7072819 |
| Primary SB (reference) | T | K | 0.9222936 | 0.01464766 | 0.4959703 | 0.4550432 |
| Primary SB (reference) | ps_Pa | Pa | 0.970695 | 0.04210068 | 30.23523 | 0.2963452 |
| Zero clock | u | m s-1 | 0.9583395 | -0.01451432 | 0.8079279 | 0.3342478 |
| Zero clock | v | m s-1 | 0.8566252 | -0.002151516 | 0.6379466 | 0.7059536 |
| Zero clock | T | K | 0.9224583 | 0.01442894 | 0.495095 | 0.4542402 |
| Zero clock | ps_Pa | Pa | 0.970834 | 0.04214412 | 30.11048 | 0.2951225 |
| Half native dt | u | m s-1 | 0.9582577 | -0.01441463 | 0.8087206 | 0.3345758 |
| Half native dt | v | m s-1 | 0.8561327 | -0.002160403 | 0.6391145 | 0.7072459 |
| Half native dt | T | K | 0.9222235 | 0.01464733 | 0.4958428 | 0.4549262 |
| Half native dt | ps_Pa | Pa | 0.9706863 | 0.1175065 | 30.1555 | 0.2955637 |
| LegacyMidpoint | u | m s-1 | 0.958529 | -0.0150335 | 0.8064321 | 0.333629 |
| LegacyMidpoint | v | m s-1 | 0.8561476 | -0.00218098 | 0.6381276 | 0.7061538 |
| LegacyMidpoint | T | K | 0.9223577 | 0.01457594 | 0.4952421 | 0.4543751 |
| LegacyMidpoint | ps_Pa | Pa | 0.9705466 | 0.04033177 | 30.25688 | 0.2965574 |

## Against primary OpenLBM: magnitude of the numerical sensitivities

These differences compare each sensitivity to the primary modern run, so their relative L2 denominator is primary modern weighted RMS, not the historical reference. The last two columns report the change in the *old-normalized* error (sensitivity minus primary); negative is smaller, not proof of model improvement.

| Mode | Field | Unit | All-day pair RMSE | All-day pair relative L2 | Day-30 pair RMSE | Day-30 pair relative L2 | Δ old relative L2 all days | Δ old relative L2 day 30 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Zero clock | u | m s-1 | 0.0053981 | 0.002585241 | 0.001772648 | 0.0006446341 | -0.0005946289 | -0.000421965 |
| Zero clock | v | m s-1 | 0.002442446 | 0.002907374 | 0.001629469 | 0.001346096 | -0.001081228 | -0.001328304 |
| Zero clock | T | K | 0.002100256 | 0.002275955 | 0.001194455 | 0.0008957777 | -0.0008060727 | -0.0008030433 |
| Zero clock | ps_Pa | Pa | 0.317065 | 0.004006106 | 0.1516058 | 0.001298781 | -0.001194443 | -0.001222768 |
| Half native dt | u | m s-1 | 0.002334876 | 0.001118211 | 0.002874767 | 0.001045427 | -0.0001020006 | -9.403459e-05 |
| Half native dt | v | m s-1 | 0.001900716 | 0.002262524 | 0.002302835 | 0.001902361 | -0.000183906 | -3.594508e-05 |
| Half native dt | T | K | 0.001158232 | 0.001255125 | 0.001566545 | 0.001174826 | -0.0001668775 | -0.0001170295 |
| Half native dt | ps_Pa | Pa | 0.2521604 | 0.00318604 | 0.3141914 | 0.002691624 | -0.0007937168 | -0.0007815006 |
| LegacyMidpoint | u | m s-1 | 0.0173775 | 0.008322379 | 0.0230799 | 0.008393147 | -0.000602158 | -0.001040802 |
| LegacyMidpoint | v | m s-1 | 0.009332013 | 0.0111084 | 0.01457836 | 0.01204311 | -9.795201e-06 | -0.001128096 |
| LegacyMidpoint | T | K | 0.007262775 | 0.007870351 | 0.01020528 | 0.007653419 | -0.0006766066 | -0.0006681222 |
| LegacyMidpoint | ps_Pa | Pa | 0.4833959 | 0.006107693 | 0.5019074 | 0.004299755 | 0.0005203845 | 0.0002121704 |

## Interpretation

All three single-variable changes leave the primary historical-comparison errors materially intact. In particular, halving the modern native step while preserving the historical sampling clock produces very small changes; removing the startup step also barely changes the all-window errors. LegacyMidpoint changes the tested vertical hydrostatic discretization more visibly than timestep refinement, but the paired differences remain small relative to the historical mismatch. The alternate vertical scheme’s surface-pressure relative error is slightly larger, while some other fields are slightly smaller. These are not grounds to replace the pre-registered primary run. This local sensitivity evidence suggests that the large T21 mismatch is not explained by those three isolated choices alone; it does not identify a single physical cause. Other non-matched operators, dissipation and historical time filtering may matter; independent nonlinear tendency finite-difference verification addresses a different question. Nonzero trailing tendencies and finite-time windows rule out an exact steady-state claim.

## Immutable results metadata

| Mode | Run record SHA-256 | Complete 4,154-row metric CSV SHA-256 | Locked manifest SHA-256 |
|---|---|---|---|
| Primary SB (reference) | `08c1d70a28b622101e349a58e036e60b8ef4ea7ff34682a8cf1488b13e864152` | `1dd711005b40d020a5f97e279fff850d85da7debc46ba58b68909ec8c1e989da` | `70b7cd74006aaaba8f6ab6e74ba533c2368d26a8ad519cf9789aed971d93642b` |
| Zero clock | `2a8d0bc39ec177e50d8013491bda48bdecbf93cdf5994d0eaab2c0117bf45cbb` | `0eaf7419ad98882b8944390240bbc6025644c84a3dbacae7ef6c7e2d6b983d97` | `70b7cd74006aaaba8f6ab6e74ba533c2368d26a8ad519cf9789aed971d93642b` |
| Half native dt | `0cb55140abe52a6da04dbd189c3ae1b0b2470f05f98f5df1c8641fdf1d537d5a` | `9df45f0e2c4503e654958e169324b87a5387e162804fc5cd9187daabc4992015` | `70b7cd74006aaaba8f6ab6e74ba533c2368d26a8ad519cf9789aed971d93642b` |
| LegacyMidpoint | `ef5cf2580cde0c48209067aa2fad1af6c1c8475cb560ddd70334a9d75de59202` | `0a788b115fe4cbb5a4ebbf0a87a082a20c88440cfa937372cf8d778f945ea40e` | `70b7cd74006aaaba8f6ab6e74ba533c2368d26a8ad519cf9789aed971d93642b` |

The original run files, historical inputs, native output fields and private paths are not included. The primary report and its two data cases remain unchanged.
