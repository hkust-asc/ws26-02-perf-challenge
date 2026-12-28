# LegacyFlow performance review

**Post-deadline research update, 29 December 2026 HKT.** The confirmed-failure correction period ended at 00:00 HKT. Organizer acceptance and regrading of later commits are unconfirmed. The latest grade in the 28 December snapshot was **11.700083 ms** for the [v21 pooling correction](#fp64-pooling-correction) at `c356a3f`. The best historical time was **11.693195 ms** for [v19](#v19-experiments). All results for the later checkpoints are local measurements on synthetic or public workloads.

The original v20 experiments predated the discovery of the bounded pooling failures. The v22 integration retains v21's compensated summation and adds the protections for large streamed workloads. The research commit IDs below identify the archived builds. Each published checkpoint uses the same seven build inputs as its corresponding archive.

The first post-deadline push reached PR #10 at 01:01:36 HKT on 29 December 2026, through v26 (`b2f08d6`). The additional Broad warmup failure on v19 and v21 is reproduced in the [v27 comparison](#additional-broad-regression). Both v26 and v27 passed the six independent replays.

[v19 experiments](#v19-experiments) ·
[v18 experiments](#v18-experiments) · [v17 experiments](#v17-experiments) ·
[v16 experiments](#v16-experiments) ·
[v15 experiments](#v15-experiments) ·
[v14 experiments](#v14-experiments) · [v13 measurements](#matched-measurements) ·
[Public timing variability](#public-timing-variability) · [v12 implementation](#v12-implementation-details)

## v28 sparse query reuse in ordered FP64 attention

On 56 eligible metric cases, v28 matched every reference energy array bit for bit. V27 matched eight. Median time saved across individual cases was **80.60%**, with 56/56 wins against v27. The 40 fallback controls took 1.77% longer at the median with 6 wins. The largest relative slowdown on those controls was 39.07% on `sparse38-48` (0.0923 to 0.1284 ms). Ordinary synthetic Broad measured **11.8237 ms** versus 11.9701 for v27 (1.22% lower). The confirmed public grade of 11.700083 ms applies to the earlier v21 fix `c356a3f`.

### When reuse applies

If the complete-row lookup misses, count nonzero coefficients in row-major order. With at most 32 entries and four distinct queries on the active metric rows, the full-precision route can share score and pooling work among queries. Compare original FP64 bytes before grouping. Maintain every original key and value in order, even when their features differ only at inactive query positions. Separate multiplication and addition preserve the reference reduction. After normalizing and pooling, copy the energy for each matching query and deposit at each original coordinate.

The existing size, shape and precision conditions still apply. The branch uses the pending energy array as temporary score storage and the existing label storage for the query map. Its cost includes scanning the metric, checking query equality and reading all value columns in the pooling pass. Unsupported inputs resume the existing evaluation. The limited support avoids large host reductions on general matrices. The CPU math library can affect last bits on other platforms.

### Numerical verification

- All **16,676** v28 complete V100 calls passed including the initial screen, warmups and repeats. The peak consumed **65.0644%** of 1e−6 + 1e−5 × |reference|. Each grid and energy element was checked separately.
- All four public cases passed twice. Public benchmark medians were 0.74 ms over 3 trials (0.72–1.45 ms) and 0.83 ms over 5 trials (0.66–0.89 ms). Job 7036 then exercised the rebuilt library on 3,932 full calls including 193 targeted legal cases, 1,383 prior legal cases, 263 extended replays, repeated queries, metric boundaries, retained outputs, range guards and full-field changes. All 193 cancellation energies agreed exactly. The unchanged evaluator also passed the real D88 case on a separate clean build in job 7037.
- The 96 new whole problems include 88 within the student bounds. Ninety include strict scalar cross-checks, with 13 independent original Python simulator comparisons. Thirty of the 56 eligible grid arrays agreed bit for bit. The other grids meet the elementwise criterion. The archived Broad attention warmup at offset 76,000 passed all six independent replays at up to 22.46398% of tolerance. This shape exceeds the student bound on N.
- An additional **376/376** representative synthetic inputs passed on the same rebuilt v28 binary in job 7043. The 256 attention, 80 hotspot and 40 field inputs span five suites. The peak reached **77.3721%** on Stretch attention at offset 162,004, grid cell (425, 421). V26 and v27 also passed all 376. V19 and v21 each missed only the positive control, Broad attention at offset 76,000, at cell (349, 510). Both independent CPU references confirmed the failure. These tests exceed the student input limits and include one known failure by design. They are separate from the timing and validation count above.

### Individual timing for recovery

Job 7039 measured four fresh processes per solver and three timed calls after one warmup, reversing process order. Each row summarizes the per-input reductions from matching medians of process medians. The six examples show the lowest, lower-middle and highest savings within each new family. They include the cost of the eligibility test and all transfers. The full records include every control.

| Control family | Cases | Faster | Median time saved | Largest cost or smallest gain | Best saving | Peak tolerance used |
|---|---:|---:|---:|---:|---:|---:|
| Eligible | 56 | 56 | +80.60% | +12.88% | +98.16% | 2.802e-09% |
| Fallback | 40 | 6 | -1.77% | -39.07% | +37.03% | 0.5788% |
| TableCost | 96 | 27 | -0.56% | -14.42% | +4.45% | 0.5641% |
| SeamCost | 24 | 2 | -2.38% | -7.54% | +0.77% | 3.231e-19% |
| ActiveCost | 72 | 45 | +0.76% | -24.88% | +92.39% | 6.773e-05% |
| Sensitive | 8 | 0 | -4.40% | -7.51% | -1.91% | 3.388e-13% |
| Metric | 11 | 6 | +0.47% | -6.15% | +1.54% | 3.237e-06% |
| Curve | 14 | 1 | -1.22% | -2.39% | +0.52% | 8.151e-08% |
| Support | 12 | 7 | +0.78% | -6.24% | +4.53% | 2.019e-20% |

| Case | N | D | Metric nonzeros | v27 ms (IQR) | v28 ms (IQR) | Saved |
|---|---:|---:|---:|---:|---:|---:|
| sparse38-27 | 65 | 44 | 0 | 0.3007 (0.0084) | 0.2620 (0.0039) | +12.88% |
| sparse38-58 | 1023 | 127 | 32 | 1.2164 (0.0083) | 0.2390 (0.0100) | +80.35% |
| sparse38-92 | 4095 | 64 | 1 | 12.1367 (0.0440) | 0.2227 (0.0183) | +98.16% |
| sparse38-48 | 7 | 8 | 32 | 0.0923 (0.0066) | 0.1284 (0.0032) | -39.07% |
| sparse38-68 | 895 | 96 | 33 | 0.9961 (0.0066) | 1.0145 (0.0242) | -1.84% |
| sparse38-06 | 943 | 95 | 1 | 1.7442 (0.0060) | 1.0983 (0.0246) | +37.03% |

Of the 237 earlier controls, 88 improved. Elapsed time at the median rose 0.55%. The largest relative slowdown among those controls was `active29/2-00` from 0.1212 to 0.1513 ms (24.88% longer). The largest relative slowdown in the 40 new fallback controls occurred below the 64-particle cutoff, so the sparse routine was ineligible.

### Full timing including transfers

Jobs 7039 and 7041 used a 150 W V100 PCIe ×16, four vCPUs and 8 GiB. Memory was bound to node 0 with CPU places 0, 4, 1, 5. Each interpreter warmed three workloads, then measured three totals of three fresh-input calls including transfers, retries and synchronization. Four independent seed groups ran in both launch orders. The table shows medians of process medians and interquartile ranges. Positive savings denote shorter calls. Intervals use 5,000 resamples of entire seed groups and have limited precision with four groups.

The labels `mark39`, `comp21` and `v19` refer to the parent checkpoint, the graded v21 correction and the historical best submission. Retention 1 holds the warmup results. Retention 2 keeps the latest output of each workload. The unlabelled rows use the ordinary output lifetime.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| mark39 | Broad | 8 | 11.9701 (0.0982) | 11.8237 (0.1830) | +1.22% | 7 | -0.05% to +2.49% |
| mark39 | Irregular | 8 | 13.5515 (0.1395) | 13.4866 (0.0728) | +0.48% | 4 | -0.37% to +0.62% |
| mark39 | Primary | 8 | 9.7042 (0.1042) | 9.7027 (0.0426) | +0.02% | 4 | -0.47% to +0.95% |
| mark39 | Stretch | 8 | 15.7787 (0.2108) | 15.7199 (0.1345) | +0.37% | 5 | -0.31% to +0.96% |
| mark39 | Varied | 8 | 12.1890 (0.0201) | 12.1588 (0.1547) | +0.25% | 5 | -1.04% to +0.53% |
| mark39 | Broad (retain 1) | 8 | 11.8418 (0.1721) | 11.7545 (0.1248) | +0.74% | 4 | -0.08% to +1.18% |
| mark39 | Broad (retain 2) | 8 | 11.7756 (0.0708) | 11.8278 (0.1624) | -0.44% | 2 | -1.23% to +0.12% |
| comp21 | Broad | 8 | 11.7192 (0.2172) | 11.8275 (0.3002) | -0.92% | 2 | -2.02% to -0.01% |
| comp21 | Irregular | 8 | 13.1217 (0.2347) | 13.4825 (0.1139) | -2.75% | 0 | -3.33% to -1.93% |
| comp21 | Primary | 8 | 9.3967 (0.0973) | 9.7718 (0.1006) | -3.99% | 0 | -4.54% to -3.37% |
| v19 | Broad | 8 | 11.5708 (0.2782) | 11.8551 (0.1996) | -2.46% | 0 | -4.02% to -1.41% |
| v19 | Irregular | 8 | 13.1692 (0.1453) | 13.4523 (0.0767) | -2.15% | 0 | -2.96% to -1.81% |
| v19 | Primary | 8 | 9.4712 (0.2333) | 9.7882 (0.2231) | -3.35% | 0 | -4.11% to -2.43% |

| Broad control | Retain | Time saved with control first | Time saved with candidate first |
|---|---|---:|---:|
| mark39 | 0 | +1.18% | +1.16% |
| mark39 | 1 | +0.29% | +0.94% |
| mark39 | 2 | +0.08% | -1.07% |
| comp21 | 0 | -1.35% | -1.18% |
| v19 | 0 | -3.56% | -1.53% |

In the separate same-process alternation, v28 won 19 of 36 Broad rounds. It measured 11.9116 ms (IQR 0.1794) in first position and 11.4026 ms (IQR 0.3362) in second. In fresh processes the Broad median was 0.92% higher than the graded v21 correction and 2.46% higher than v19. The ordinary workloads exercise the compact field path. The new full-precision branch runs on recovery and other eligible FP64 calls. The interval for ordinary Broad crosses zero. The measured difference on that suite is inconclusive.

## v27 single-cell field recovery

When a single final cell was 2.01, the Broad square solve fell from **24.4760 to 4.8761 ms** (80.08% less time) and the hotspot from **17.1402 to 3.3365 ms** (80.53%) against v26 (`652e017`). Across the 18 eligible cases the median reduction was **78.67%**, with individual savings from 74.96% to 80.53%. Ordinary synthetic Broad measured **11.6179 ms** versus 11.7308 for v26, 0.96% lower. The submitted correction `c356a3f` received 11.700083 ms in the December 28 official grading.

### Method and limits

The producer rejects ordinary digits with absolute magnitude at least 2²³. That leaves the signed minimum code `0x800000` free. If a recycled grid slot fails conversion, the producer rescans that slot once, writes the reserved code for a single eligible exception and publishes the original FP64 value before releasing the slot. The CUDA caller passes that value to the grid, periodic halo, local site and cancellation-check readers. Each solve starts with an empty exception state.

The eligible range is [−2, 4] on the ordinary path and [−2, 2.03125] with streamed attention. More exceptions, nonfinite values, other rounding modes in the recovery helper, unavailable parallel packing and larger excursions retain full-precision recovery. The change costs an extra decode condition, per-invocation state, kernel arguments and a bounded scalar rescan on failure. All existing precision and cancellation checks continue to apply. Exact transmission of the exceptional value still feeds the usual mixed-precision evolution.

### Verification

- **6,052 ratio-checked full V100 solves passed**, counting warmups and repeats. The peak used **65.0644%** of the limit 1e−6 + 1e−5 × |reference|, tested independently for every field value and particle energy. Direct simulator verification, public evaluation and diagnostic probes are separate.
- Job 7010 ran the clean public build with three and five trials. The four public cases passed on each run. Public benchmark medians were 0.81 ms over 3 trials (0.7–0.84 ms) and 0.7 ms over 5 trials (0.69–0.89 ms). The last rebuild was used for the numerical checks, disassembly and timing. Job 7013 checked the separate clean copy on the original d88 input through the unchanged evaluator.
- The 3,926 validation calls include the 193 legal cancellation examples, 1,383 prior legal cases, 263 extended replays, sparse and dense metrics, support and projection tests, repeated queries, full fields, held views and reentry. New coverage includes 96 sparse-query cases, 6 original-simulator references and two worker budgets for each of 96 guard fields and 160 range cases. Near-zero cells, duplicate sites, slot edges, negative strides, a second failure after an earlier upload and short final chunks are included.
- The diagnostic build in job 7007 confirmed all 64 routes. With four allowed workers, 18 used the marker, 10 took full recovery and 4 used ordinary digits. Under a one-worker limit, 28 used full recovery and 4 used ordinary digits.

### Additional Broad regression

The original comparison in job 7017 stopped when the submitted v21 solver failed the wide warmup at offset 76,000. Its worst field value used 100.451934% of tolerance. This is a regular generated input with 10,240 particles and 128 features. It exceeds the student counterexample bounds. A scalar-order CPU implementation agreed with the stored FP64 reference to within 0.000006% of tolerance. The comparison restarted with both original seed groups in job 7032. Every historical failure was recorded. Its benchmark times remain diagnostic. The timed rounds use distinct inputs.

At zero-based cell (349, 510), the v21 result was 0.00370107554607 versus 0.00370003385913. In a separate FP64 field replay, using only the measured energies consumed 93.798% of tolerance there. Rounding just the input grid consumed 6.404%. Using both consumed 100.202%. Particle 1480 deposited at (349, 511) and accounted for nearly all the energy contribution in the replay. This interaction was already resolved by v26 on this input. The ordinary grid never needed a v27 exception.

The independent replays used the same saved input in two fresh process orders with three calls each. Fractions below use the CPU scalar-order reference. The v27 call count includes its six replays.

| Version | Failures in six | Peak tolerance used |
|---|---:|---:|
| v19 | 6 | 100.45194% |
| v21 | 6 | 100.45194% |
| v26 | 0 | 22.46398% |
| v27 | 0 | 22.46398% |

### Full timing including transfers

Jobs 7015 and 7032 used a 150 W V100 PCIe ×16, four vCPUs and 8 GiB. Memory was bound to node 0 with CPU places 0, 4, 1, 5. Each interpreter warmed three workloads, then measured three totals of three fresh-input calls including transfers, retries and synchronization. Four independent seed groups ran in both launch orders. The table shows medians of process medians and interquartile ranges. Positive savings denote shorter calls. Intervals use 5,000 resamples of entire seed groups and have limited precision with four groups.

The labels `precise34`, `comp21` and `v19` refer to the parent checkpoint, the submitted correction and the prior best submission. Retention 1 holds the warmup results. Retention 2 keeps the latest output of each workload. The unlabelled rows use the ordinary output lifetime.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| precise34 | Broad | 8 | 11.7308 (0.3336) | 11.6179 (0.2516) | +0.96% | 4 | -3.87% to +2.43% |
| precise34 | Irregular | 8 | 13.4746 (0.1770) | 13.5088 (0.1231) | -0.25% | 2 | -1.16% to +0.33% |
| precise34 | Primary | 8 | 9.7212 (0.1162) | 9.7271 (0.1859) | -0.06% | 4 | -0.90% to +0.81% |
| precise34 | Stretch | 8 | 15.6407 (0.1667) | 15.6296 (0.1884) | +0.07% | 3 | -0.92% to +0.82% |
| precise34 | Varied | 8 | 12.3060 (0.1227) | 12.4035 (0.2094) | -0.79% | 3 | -1.27% to +0.23% |
| precise34 | Broad (retain 1) | 8 | 11.7546 (0.1535) | 11.6600 (0.2278) | +0.81% | 6 | -0.02% to +1.55% |
| precise34 | Broad (retain 2) | 8 | 11.5897 (0.2991) | 11.7252 (0.2754) | -1.17% | 4 | -1.66% to +0.29% |
| comp21 | Broad | 8 | 11.3600 (0.2917) | 11.6285 (0.1093) | -2.36% | 1 | -3.98% to -0.85% |
| comp21 | Irregular | 8 | 13.0471 (0.2134) | 13.4361 (0.1098) | -2.98% | 0 | -3.79% to -2.19% |
| comp21 | Primary | 8 | 9.4347 (0.0681) | 9.8139 (0.0689) | -4.02% | 0 | -4.29% to -3.27% |
| v19 | Broad | 8 | 11.5667 (0.1931) | 11.6174 (0.1941) | -0.44% | 3 | -2.53% to +1.16% |
| v19 | Irregular | 8 | 13.0950 (0.1396) | 13.5257 (0.2097) | -3.29% | 0 | -4.25% to -2.11% |
| v19 | Primary | 8 | 9.4903 (0.1545) | 9.7292 (0.1199) | -2.52% | 2 | -3.01% to -1.30% |

| Broad control | Retain | Time saved with control first | Time saved with candidate first |
|---|---|---:|---:|
| precise34 | 0 | +0.47% | +0.59% |
| precise34 | 1 | +0.42% | +0.94% |
| precise34 | 2 | -0.03% | -1.85% |
| comp21 | 0 | -2.68% | -1.90% |
| v19 | 0 | +0.04% | -0.89% |

In the separate same-process alternation, v27 won 18 of 36 Broad rounds. It measured 11.7383 ms (IQR 0.2605) in first position and 11.3419 ms (IQR 0.3619) in second. In fresh processes the Broad median was 2.36% higher than the submitted correction and 0.44% higher than v19. The three ordinary workloads have no exceptional values.

### Individual recovery timings

Each of four fresh processes per solver warmed every control, then timed three calls. Launch order alternated. Values are per-case medians of process medians. The same four underlying workloads isolate the value and position. The 10 cases retaining a full retry had median time savings of -0.07%, ranging from -1.09% to +0.43%. The four in-range controls had median savings of -0.23%. The route column records the prediction checked in the separate probe.

| Workload and excursion | Expected route | Control ms (IQR) | Candidate ms (IQR) | Time saved | Peak error (% of tolerance) |
|---|---|---:|---:|---:|---:|
| dense control | ordinary | 3.3815 (0.0222) | 3.4073 (0.0429) | -0.76% | 12.0633% |
| dense first | marked | 16.0599 (0.1560) | 3.4972 (0.0537) | +78.22% | 12.0633% |
| dense inside | marked | 16.6516 (0.0803) | 3.4499 (0.0222) | +79.28% | 12.0633% |
| dense last | marked | 17.4339 (0.0354) | 3.4973 (0.2418) | +79.94% | 12.0633% |
| dense lower | marked | 16.6175 (0.1378) | 3.5580 (0.0928) | +78.59% | 12.0633% |
| dense many | full | 16.1149 (0.2272) | 16.0450 (0.0403) | +0.43% | 0.0000% |
| dense negative | full | 17.5265 (0.1654) | 17.5340 (0.2165) | -0.04% | 0.0000% |
| dense upper | full | 17.4648 (0.0704) | 17.6550 (0.2737) | -1.09% | 0.0000% |
| field control | ordinary | 4.8630 (0.0386) | 4.8213 (0.0380) | +0.86% | 11.5049% |
| field first | marked | 20.4480 (0.0456) | 4.9144 (0.1272) | +75.97% | 11.5049% |
| field inside | marked | 22.4410 (0.2328) | 4.8983 (0.0405) | +78.17% | 11.5049% |
| field last | marked | 24.4760 (0.1236) | 4.8761 (0.1344) | +80.08% | 11.5049% |
| field lower | marked | 22.3381 (0.0978) | 4.9120 (0.0334) | +78.01% | 11.5049% |
| field many | full | 20.5303 (0.2624) | 20.4871 (0.0470) | +0.21% | 0.0000% |
| field negative | full | 24.5169 (0.1840) | 24.7060 (0.3381) | -0.77% | 0.0000% |
| field upper | marked | 24.4960 (0.0284) | 4.8551 (0.0685) | +80.18% | 11.5049% |
| gather control | ordinary | 3.3708 (0.0461) | 3.3707 (0.0088) | +0.00% | 14.0963% |
| gather first | marked | 15.3797 (0.0604) | 3.3926 (0.0243) | +77.94% | 14.0963% |
| gather inside | marked | 15.9570 (0.0365) | 3.3893 (0.0144) | +78.76% | 14.0963% |
| gather last | marked | 17.1402 (0.0269) | 3.3365 (0.0145) | +80.53% | 14.0963% |
| gather lower | marked | 15.9667 (0.0697) | 3.3935 (0.0715) | +78.75% | 14.0963% |
| gather many | full | 15.4141 (0.1373) | 15.4290 (0.2294) | -0.10% | 0.0000% |
| gather negative | full | 17.2479 (0.0183) | 17.2726 (0.0886) | -0.14% | 0.0000% |
| gather upper | full | 17.1040 (0.1502) | 17.1601 (0.1065) | -0.33% | 0.0000% |
| slab control | ordinary | 5.2612 (0.0241) | 5.2850 (0.0489) | -0.45% | 12.9300% |
| slab first | marked | 21.2409 (0.1361) | 5.3196 (0.0575) | +74.96% | 12.9300% |
| slab inside | marked | 23.4139 (0.0640) | 5.2656 (0.0114) | +77.51% | 12.9300% |
| slab last | marked | 25.4274 (0.2438) | 5.2814 (0.0110) | +79.23% | 12.9300% |
| slab lower | marked | 23.5777 (0.0950) | 5.2856 (0.0256) | +77.58% | 12.9300% |
| slab many | full | 21.3102 (0.2411) | 21.3023 (0.1689) | +0.04% | 0.0000% |
| slab negative | full | 25.4036 (0.1485) | 25.3541 (0.0204) | +0.19% | 0.0000% |
| slab upper | marked | 25.3221 (0.0922) | 5.2898 (0.0433) | +79.11% | 12.9300% |

## v26 ordered FP64 attention for repeated rows

On a repeated-feature solve with 1,024 particles, 128 columns and 15,360 nonzero metric entries, elapsed time fell from **7.0756 to 0.2800 ms** (25.27×) against v25 (`2ad5355`). With 513 entries it fell from **0.7914 to 0.2088 ms** (3.79×). The median time saving on the 49 eligible cases from a separate 96-input set was +75.93%. Fresh synthetic Broad took **11.8344 ms** versus 11.7975 for v25, 0.31% higher. The last submitted pooling correction `c356a3f` received 11.700083 ms in the December 28 official grading.

### Numerical method and cost

When a field uses full precision, including a retry after a failed transfer, the solver can reuse exact feature vectors as both queries and keys. It tests the complete original bytes of up to four distinct rows, including signed zeros. The lookup is global to one call and ends on the fifth distinct row. It covers 64–4,096 particles, 1–128 features and at most 262,144 feature values. The previous GPU paths handle other inputs. Each distinct query needs at most four scalar-ordered scores. The four key columns advance in parallel, with separate rounded multiplies and adds. Zero metric entries make no contribution. The denominator, pooled columns, squared norm and deposits still visit every occurrence in the reference order. Large evolving grids reuse the full-precision device evolution.

This trades a bounded host scan, a fixed-size stack workspace and a copy of the input grid on a hit for fewer GPU calculations. The four-key vector layout pads unused keys and adds 4 KiB to the host stack. Ordinary random features usually reach the fifth row immediately. A field range error can still pay for an initial compact attempt. The host math library, reduction order on other paths and device stencil rounding can affect the final bits. The V100 build's disassembly shows separate multiplication and addition instructions in the ordered routine.

### Verification

- **10,647 checked complete V100 calls passed** across the validation and confirmation runs, including warmups and repeats. The peak error used **65.0644%** of the allowed absolute plus relative tolerance. All timing runs check both the returned field and energies. The counts below exclude the separate simulator and public evaluations.
- Job 6985 included 193 bounded cancellation cases, 1,383 prior legal cases, 263 extended replays, 82 sparse metric cases, 62 boundaries, 27 paired-term cases, 84 support cases, 12 projection layouts, 80 duplicate-query controls, 72 active-row controls and 862 additional stress calls. The new groups added 96 dictionary cases once and 48 full-field cases in each of two worker modes. The full set included noncontiguous inputs, growth and retained output views.
- In the 193 bounded cancellation cases, every energy agreed with the frozen reference and 151 complete output pairs had zero numerical error. The peak fraction of tolerance was 2.71e-14. The original dictionary screen had left 21 of these cases on a different path after the field exceeded the compact range. Allowing the table in a complete retry reduced the peak on those inputs.
- Of 96 new dictionary controls, 66 satisfy the student limits. Job 6960 compared the ordered reduced oracle with the full scalar order on 62 and the original simulator on 19. All 49 eligible energy arrays and 30 grids matched the frozen bits. The separate test of 48 larger fields covered one and four workers, ordinary values, overflows at either end and previous views held across calls.
- Job 6981 compiled the same seven inputs independently and passed the original D=88 simulator check on the PCIe ×4 V100. On PCIe ×16, both public evaluations passed all four cases, with benchmark medians of 0.71 ms over 3 trials (0.7–0.73 ms) and 0.72 ms over 5 trials (0.71–0.75 ms).
- Each invocation of the public evaluator rebuilt the library, changing its binary digest. Job 6991 checked the final image on 1,935 calls covering the 96 dictionary, 193 bounded, 1,383 prior legal and 263 extended cases. The library used in the timing processes and the second disassembly matched that rebuild. These repeated calls share earlier inputs.

### Full timing including transfers

Jobs 6988 and 6990 used a 150 W V100 PCIe ×16, four vCPUs and 8 GiB. Memory was bound to node 0 with CPU places 0, 4, 1, 5. Each interpreter warmed three workloads, then measured three totals of three fresh-input calls including transfers, retries and synchronization. Four independent seed groups ran in both launch orders. The table shows medians of process medians and interquartile ranges. Positive savings denote shorter calls. Intervals use 5,000 resamples of entire seed groups and have limited precision with four groups.

The labels `peers27`, `comp21` and `v19` refer to the parent checkpoint, the submitted correction and the prior best submission. Retention 1 holds the warmup results. Retention 2 keeps the latest output of each workload. The unlabelled rows use the ordinary output lifetime.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| peers27 | Broad | 8 | 11.7975 (0.1341) | 11.8344 (0.2391) | -0.31% | 2 | -1.39% to +1.20% |
| peers27 | Irregular | 8 | 13.4599 (0.2745) | 13.4929 (0.0954) | -0.25% | 3 | -1.92% to +0.32% |
| peers27 | Primary | 8 | 9.7158 (0.1902) | 9.7604 (0.2154) | -0.46% | 3 | -2.89% to +1.03% |
| peers27 | Stretch | 8 | 15.6197 (0.2834) | 15.6187 (0.1002) | +0.01% | 5 | -0.45% to +0.78% |
| peers27 | Varied | 8 | 12.2661 (0.2400) | 12.2661 (0.0899) | -0.00% | 4 | -0.67% to +1.16% |
| peers27 | Broad (retain 1) | 8 | 11.7467 (0.2555) | 11.8002 (0.3701) | -0.45% | 4 | -1.91% to +2.01% |
| peers27 | Broad (retain 2) | 8 | 11.7357 (0.2106) | 11.8324 (0.0947) | -0.82% | 3 | -1.55% to +0.03% |
| comp21 | Broad | 8 | 11.5455 (0.4758) | 11.8484 (0.1360) | -2.62% | 1 | -3.96% to -0.96% |
| comp21 | Irregular | 8 | 13.1410 (0.1679) | 13.4938 (0.1396) | -2.68% | 0 | -4.19% to -2.42% |
| comp21 | Primary | 8 | 9.5307 (0.1233) | 9.7726 (0.2022) | -2.54% | 1 | -4.00% to -0.99% |
| v19 | Broad | 8 | 11.5611 (0.1514) | 11.7885 (0.1176) | -1.97% | 0 | -3.23% to -1.42% |
| v19 | Irregular | 8 | 13.0893 (0.2165) | 13.4461 (0.1628) | -2.73% | 0 | -4.22% to -2.19% |
| v19 | Primary | 8 | 9.5604 (0.1432) | 9.8918 (0.1654) | -3.47% | 1 | -4.16% to -1.24% |

| Broad control | Retain | Time saved with control first | Time saved with candidate first |
|---|---|---:|---:|
| peers27 | 0 | -0.15% | -0.47% |
| peers27 | 1 | +1.39% | -1.54% |
| peers27 | 2 | -1.15% | -0.15% |
| comp21 | 0 | -2.70% | -2.09% |
| v19 | 0 | -0.81% | -2.86% |

In the separate same-process alternation, v26 won 18 of 36 Broad rounds. It measured 11.8965 ms (IQR 0.3695) in first position and 11.3126 ms (IQR 0.3321) in second. In fresh processes the Broad median was 2.62% higher than the submitted correction and 1.97% higher than v19. The three ordinary Broad inputs take the compact path, so the dictionary provides no direct speedup there.

### Recovery timing

In job 6988 each of four fresh processes per solver warmed every control, then timed three calls. Launch order alternated. V26 was faster in 157 of 237 controls. The largest percentage regression was on `active29/1-00`, which went from 0.0907 to 0.1091 ms (20.37% more time). D=88 took 0.1118 ms versus 0.4267 ms and D=128 took 0.1608 versus 0.5513. The final four rows are subsets of the 96 TableCost cases.

| Group | Cases | Faster | Median time saved |
|---|---:|---:|---:|
| Sensitive | 8 | 8 | +72.50% |
| Metric | 11 | 6 | +0.03% |
| Curve | 14 | 9 | +0.22% |
| Support | 12 | 12 | +82.40% |
| SeamCost | 24 | 24 | +17.87% |
| ActiveCost | 72 | 34 | -0.10% |
| TableCost | 96 | 64 | +4.10% |
| Eligible, 1 distinct | 11 | 11 | +76.58% |
| Eligible, 2 distinct | 10 | 10 | +84.80% |
| Eligible, 3 distinct | 11 | 11 | +75.93% |
| Eligible, 4 distinct | 17 | 15 | +45.59% |

| Input | Control ms (IQR) | Candidate ms (IQR) | Speedup | Candidate range in ms | Peak tolerance used |
|---|---:|---:|---:|---:|---:|
| N=256, D=44, 513 nonzero | 0.2380 (0.0227) | 0.0781 (0.0089) | 3.048× | 0.0733–0.0999 | 0% |
| N=257, D=44, 1,024 nonzero | 0.2984 (0.0231) | 0.0907 (0.0072) | 3.291× | 0.0878–0.1024 | 1.926e-26% |
| N=257, D=64, 1,025 nonzero | 0.4194 (0.0393) | 0.1671 (0.0067) | 2.509× | 0.1644–0.1791 | 2.524e-21% |
| N=511, D=64, 1,536 nonzero | 0.5196 (0.0419) | 0.0801 (0.0040) | 6.490× | 0.0770–0.0843 | 0% |
| N=512, D=88, 2,049 nonzero | 0.6742 (0.0450) | 0.1318 (0.0056) | 5.116× | 0.1256–0.1405 | 0% |
| N=513, D=88, 3,072 nonzero | 1.0284 (0.0873) | 0.1610 (0.0087) | 6.389× | 0.1553–0.1709 | 2.019e-20% |
| N=768, D=97, 4,096 nonzero | 1.7837 (0.1433) | 0.2678 (0.0099) | 6.662× | 0.2611–0.2862 | 1.01e-20% |
| N=1023, D=97, 5,120 nonzero | 2.6157 (0.2379) | 0.1890 (0.0130) | 13.837× | 0.1798–0.1959 | 0% |
| N=1024, D=128, 513 nonzero | 0.7914 (0.0606) | 0.2088 (0.0242) | 3.791× | 0.1898–0.2286 | 0% |
| N=1024, D=128, 1,025 nonzero | 0.9891 (0.0538) | 0.2271 (0.0161) | 4.356× | 0.2175–0.2510 | 2.019e-20% |
| N=1024, D=128, 8,192 nonzero | 4.1085 (0.4272) | 0.3807 (0.0165) | 10.793× | 0.3702–0.4264 | 1.01e-20% |
| N=1024, D=128, 15,360 nonzero | 7.0756 (0.6982) | 0.2800 (0.0115) | 25.269× | 0.2701–0.2934 | 0% |

## v25 repeated FP64 queries

At N=1,024 and D=128, a repeated-query case with 15,360 nonzero coefficients fell from **34.6275 to 6.7003 ms** (5.17×) relative to local v24 (`714795a`). The 513-coefficient case fell from **2.1193 to 0.7708 ms** (2.75×). These workloads force ordered FP64 recovery. Fresh synthetic Broad measured **11.7494 ms** with v25 versus 11.7883 ms for v24, 0.33% lower. The submitted correction `c356a3f` received 11.700083 ms in the Dec 28 official grading.

### Reuse and numerical safeguards

When two queries are bitwise identical, their complete score rows against the same ordered set of keys agree. Their normalized pooled vectors and energies agree as well. A host sample of 16 adjacent pairs enables the comparison after two matches on a panel of at least 64 particles and at most 128 features. Every participating GPU block compares all feature bits with a designated row in its own group of up to 32. Each group uses one fixed representative near its center. A difference of one bit, including the sign bit of zero, keeps the full calculation. All original keys and every particle deposit remain in the solve.

A negative denominator encodes the tile-relative source row. Completed valid denominators are positive. The designated row always produces its own result, eliminating transitive dependencies. A separate warp per row expands references after all sources finish on the same stream and before the next tile uses the scratch. This adds a bounded CPU scan, a uniform block decision, and one conditional kernel launch. The scheme misses distant repetitions and can waste the comparison on low-reuse data. It requires no per-query allocation. The old linear, grouped and streamed paths retain their existing selection rules.

### Verification

- **6,768 checked full calls passed** across the screen, validation and confirmation jobs, counting repeats and warmups. The worst measured element used **65.1233%** of the allowed absolute plus relative tolerance. All checks include the final field and every particle energy.
- Job 6939 contributed 3,120 calls for the selected solver. They include 193 bounded cancellation cases, 1,383 prior legal cases, 263 extended replays, 82 sparse metric cases, 62 boundaries, 27 paired-term cases, 84 coefficient support cases, 12 projection layouts, 80 duplicate-query controls, 72 active-row controls and 862 additional stress calls. Verification included retained outputs and noncontiguous inputs.
- Of the 80 new duplicate-query cases, 64 fit the student limits. The x86-64 reduced oracle matched the original scalar order on 66 instances and the supplied simulator on six small cases. Copying an entire group indiscriminately would fail 33 of the controls. The 72 additional active-row problems all meet the student bounds and have strict ordered scalar references, including 15 original simulator comparisons. Twelve produce identical regrouped queries but distinguishable reference energies. These support tests required full precision even when the projected rows happened to agree.
- Job 6938 compiled a clean copy of all seven build inputs, then ran the original D=88 simulator check on the PCIe ×4 V100. It reported a successful defense. Both public evaluations passed all four cases on PCIe ×16, with public benchmark medians of 0.77 ms over 3 trials (0.72–0.93 ms) and 0.68 ms over 5 trials (0.66–0.8 ms).

### Full timing including transfers

Jobs 6942 and 6944 used a 150 W V100 PCIe ×16, four vCPUs and 8 GiB. Memory was bound to node 0 with CPU places 0, 4, 1, 5. Each interpreter warmed three workloads, then measured three totals of three fresh-input calls including transfers, retries and synchronization. Four independent seed groups ran in both launch orders. The table shows medians of process medians and interquartile ranges. Positive savings denote shorter calls. Intervals use 5,000 resamples of entire seed groups and have limited precision with four groups.

The labels `panel24`, `comp21` and `v19` refer to the parent checkpoint, the submitted correction and the prior best submission. Retention 1 holds the warmup results. Retention 2 keeps the latest output of each workload. The unlabelled rows use the ordinary output lifetime.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| panel24 | Broad | 8 | 11.7883 (0.1663) | 11.7494 (0.2908) | +0.33% | 3 | -0.89% to +1.24% |
| panel24 | Irregular | 8 | 13.4703 (0.2504) | 13.5419 (0.1491) | -0.53% | 4 | -1.51% to +0.79% |
| panel24 | Primary | 8 | 9.7001 (0.0453) | 9.6990 (0.0806) | +0.01% | 2 | -0.46% to +0.43% |
| panel24 | Stretch | 8 | 15.7398 (0.1914) | 15.5430 (0.2281) | +1.25% | 7 | +0.12% to +1.47% |
| panel24 | Varied | 8 | 12.1421 (0.0372) | 12.1851 (0.1467) | -0.35% | 2 | -1.53% to -0.20% |
| panel24 | Broad (retain 1) | 8 | 11.7613 (0.3194) | 11.6804 (0.2189) | +0.69% | 5 | -0.62% to +1.97% |
| panel24 | Broad (retain 2) | 8 | 11.7291 (0.0708) | 11.8068 (0.1358) | -0.66% | 3 | -0.95% to -0.29% |
| comp21 | Broad | 8 | 11.4335 (0.2473) | 11.6630 (0.2124) | -2.01% | 0 | -2.73% to -0.73% |
| comp21 | Irregular | 8 | 13.1464 (0.1563) | 13.5241 (0.1279) | -2.87% | 0 | -3.72% to -1.61% |
| comp21 | Primary | 8 | 9.4463 (0.2002) | 9.7368 (0.2553) | -3.08% | 0 | -6.25% to -1.59% |
| v19 | Broad | 8 | 11.3954 (0.1515) | 11.7489 (0.1289) | -3.10% | 2 | -3.38% to -0.38% |
| v19 | Irregular | 8 | 13.1204 (0.0506) | 13.5285 (0.1001) | -3.11% | 0 | -3.39% to -1.97% |
| v19 | Primary | 8 | 9.5181 (0.1866) | 9.7806 (0.3190) | -2.76% | 0 | -4.54% to -1.26% |

| Broad control | Retain | Time saved with control first | Time saved with candidate first |
|---|---|---:|---:|
| panel24 | 0 | -0.03% | +1.17% |
| panel24 | 1 | +0.48% | +0.43% |
| panel24 | 2 | -1.52% | -0.06% |
| comp21 | 0 | -1.80% | -2.67% |
| v19 | 0 | -2.84% | -3.13% |

In the separate same-process alternation, v25 won 18 of 36 Broad rounds. It measured 11.6063 ms (IQR 0.2802) in first position and 11.0975 ms (IQR 0.2471) in second. In fresh processes the Broad median was 2.01% higher than the submitted correction and 3.10% higher than v19. Any Broad differences reflect run variation and possible code-layout effects on paths that bypass query reuse.

### Recovery timing

In job 6942 each of four processes per solver warmed every control and timed three complete solves. The two solver orders alternate. V25 was faster in 27 of 45 comparisons. The largest percentage regression was on `d128-n511`, which went from 0.3411 to 0.3496 ms (2.48% more time). D=88 took 0.4758 ms versus 0.9014 ms and D=128 took 0.5839 versus 1.1435. The following high-density inputs include many identical feature vectors. Random continuous data seldom have this structure.

| Input | Control ms (IQR) | Candidate ms (IQR) | Speedup | Candidate range in ms | Peak tolerance used |
|---|---:|---:|---:|---:|---:|
| N=256, D=44, 513 nonzero | 0.3222 (0.0102) | 0.2238 (0.0101) | 1.440× | 0.2168–0.2328 | 3.682% |
| N=257, D=44, 1,024 nonzero | 0.4448 (0.0071) | 0.2856 (0.0068) | 1.558× | 0.2794–0.2967 | 3.894% |
| N=257, D=64, 1,025 nonzero | 0.5678 (0.0054) | 0.4009 (0.0058) | 1.416× | 0.3929–0.4090 | 0.2081% |
| N=511, D=64, 1,536 nonzero | 1.1557 (0.0181) | 0.4987 (0.0206) | 2.318× | 0.4913–0.5365 | 14.67% |
| N=512, D=88, 2,049 nonzero | 1.5076 (0.0139) | 0.6438 (0.0083) | 2.342× | 0.6382–0.6715 | 17.54% |
| N=513, D=88, 3,072 nonzero | 2.5051 (0.0467) | 0.9785 (0.0202) | 2.560× | 0.9709–1.0101 | 4.539% |
| N=768, D=97, 4,096 nonzero | 6.0819 (0.0536) | 1.6840 (0.0482) | 3.612× | 1.6503–1.7141 | 3.653% |
| N=1023, D=97, 5,120 nonzero | 12.2686 (0.0293) | 2.5058 (0.0641) | 4.896× | 2.4670–2.5744 | 52.99% |
| N=1024, D=128, 513 nonzero | 2.1193 (0.0176) | 0.7708 (0.0083) | 2.749× | 0.7578–0.7891 | 48.61% |
| N=1024, D=128, 1,025 nonzero | 3.1502 (0.0652) | 0.9378 (0.0101) | 3.359× | 0.9354–0.9623 | 29.99% |
| N=1024, D=128, 8,192 nonzero | 18.6013 (0.2564) | 3.8645 (0.0525) | 4.813× | 3.8470–4.0221 | 48.12% |
| N=1024, D=128, 15,360 nonzero | 34.6275 (0.5820) | 6.7003 (0.1185) | 5.168× | 6.6065–6.9311 | 61.73% |

## v24 ordered FP64 slices

On a V100 PCIe ×16, v24 reduced the full solve for N=1,024, D=128 with 513 nonzero coefficients from **202.9562 to 2.1383 ms** (94.9×) relative to local v23 (`19f7d39`). With 15,360 coefficients the same dimensions went from **202.9532 to 34.6115 ms** (5.86×). These inputs force recovery. On the synthetic Broad trio, v24 took **11.5811 ms** versus 11.7301 ms for v23, 1.27% lower. Only the submitted compensation (`c356a3f`) has the 11.700083 ms official grade recorded on Dec 28.

### Numerical mechanism and cost

The scalar refinement path in v23 inspected up to 512 nonzero coefficients and switched to the full D² loop when it found one more. V24 visits every nonzero position in row-major order up to D=128. Blocks stage at most 512 rounded query products at once. A later slice resumes each key's unscaled FP64 sum. The original weight test runs once, scaling and maximum reduction take place only after the last term, and compensated pooling follows the same final weights. The full loop remains available for an empty list, larger dimensions and the existing magnitude checks.

Column-major keys make adjacent threads read adjacent features of different particles. Fused scoring already holds this layout. A single projection panel can reuse Q after the last score calculation. Several nonfused panels need Q again and keep the original stride. This adds a branch, a possible transpose, synchronization per slice, a host scan and an upload for longer lists. Each calling thread keeps a 31 KiB host suffix so asynchronous copies have stable storage. Eligible attention can reserve up to 31 KiB more device scratch, reused for later grid work. A call can pay for setup even if no query qualifies for recovery. The largest percentage regression was on `d24`, which went from 0.5917 to 0.6787 ms (14.72% more time).

### Correctness

- Across all candidate jobs **5,296 ratio-checked full solves passed**. The largest observed error was **65.12%** of the elementwise limit `1e-6 + 1e-5 * abs(reference)`. This count includes repeats, retries exercised by input selection, warmups and timing runs. The direct evaluator results below are separate. The observed maximum is specific to these cases.
- Job 6914 passed 2,968 checks. These include 193 bounded pooling inputs, 1,383 prior legal controls, 82 sparse and 62 capacity probes, 27 paired-coefficient inputs, 84 density inputs, 12 projection-layout inputs, 862 further stress calls and 263 extended replays. The 193 include all 87 known legal v19 losses. The larger archive includes 123 v19 losses, including 76 in the original 216-case contact family.
- Of the 84 new support cases, 78 satisfy student bounds and six extend to D=129. Three used the original simulator, 69 used FP64 scalar order and 12 used a repeated-query reduction. Of 12 new layout probes seven satisfy student bounds. The largest ones cross 8,192 rows. Matching pairs of exactly opposite terms make the ordered score reduction tractable. Separate full calculations cross-check small controls. Source and expected arrays are archived.
- Both public runs passed all four cases. The public benchmark median was 0.70 ms on three trials (0.69–0.73) and 0.70 ms on five (0.66–0.72). The independent build in job 6913 used the same seven inputs and passed the original simulator's D=88 verifier on a PCIe ×4 V100. All speed comparisons below use PCIe ×16.

### Matched full calls

Jobs 6917 and 6919 used 150 W Tesla V100 PCIe ×16, four vCPUs and 8 GiB. CPU places were 0, 4, 1, 5 with memory bound to node 0. Each process warmed each workload once and timed three sums of three fresh-input calls including all transfers, selection, retries and synchronization. Four seed groups ran in both launch orders. Each comparison uses eight pairs of fresh processes. Times show medians of process medians and interquartile ranges. Positive savings denote shorter elapsed time. The 95% resampling intervals use 5,000 draws of entire seed groups and have limited precision with four groups.

The control labels `host23`, `comp21` and `v19` correspond to local v23, the submitted correction and the prior best submission. Ordinary runs keep the previous return through the next solve. Retain 1 additionally holds all three warmup results. Retain 2 keeps the latest result for each workload. The synthetic and public inputs serve different purposes from the organizer's private set.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| host23 | Broad | 8 | 11.7301 (0.2002) | 11.5811 (0.1339) | +1.27% | 6 | -0.06% to +2.31% |
| host23 | Irregular | 8 | 13.4774 (0.0877) | 13.4994 (0.1210) | -0.16% | 6 | -0.51% to +0.30% |
| host23 | Primary | 8 | 9.8591 (0.2052) | 9.7175 (0.1070) | +1.44% | 6 | +0.76% to +2.23% |
| host23 | Stretch | 8 | 15.7183 (0.3018) | 15.8305 (0.2928) | -0.71% | 4 | -1.62% to +1.13% |
| host23 | Varied | 8 | 12.2625 (0.2744) | 12.2577 (0.0523) | +0.04% | 4 | -1.05% to +2.15% |
| host23 | Broad (retain 1) | 8 | 11.7176 (0.1320) | 11.5949 (0.0828) | +1.05% | 4 | -0.26% to +1.53% |
| host23 | Broad (retain 2) | 8 | 11.6454 (0.2496) | 11.7009 (0.1817) | -0.48% | 4 | -1.92% to +1.08% |
| comp21 | Broad | 8 | 11.4276 (0.0641) | 11.6328 (0.1853) | -1.80% | 1 | -2.87% to -0.52% |
| comp21 | Irregular | 8 | 13.0976 (0.1677) | 13.6273 (0.1097) | -4.04% | 0 | -5.43% to -3.43% |
| comp21 | Primary | 8 | 9.4454 (0.1787) | 9.6886 (0.2067) | -2.57% | 1 | -4.05% to -0.99% |
| v19 | Broad | 8 | 11.4183 (0.0939) | 11.6840 (0.1326) | -2.33% | 1 | -3.11% to -1.33% |
| v19 | Irregular | 8 | 13.1734 (0.1642) | 13.5144 (0.0975) | -2.59% | 0 | -3.40% to -1.64% |
| v19 | Primary | 8 | 9.4222 (0.0907) | 9.7909 (0.1996) | -3.91% | 0 | -4.05% to -3.74% |

| Broad control | Retain | Time saved with control first | Time saved with candidate first |
|---|---:|---:|---:|
| host23 | 0 | +1.11% | +0.62% |
| host23 | 1 | +1.09% | +0.64% |
| host23 | 2 | -0.38% | -0.20% |
| comp21 | 0 | -2.42% | -1.12% |
| v19 | 0 | -1.40% | -3.01% |

In a separate alternating, same-process control, v24 won 18 of 36 Broad rounds. It measured 11.7294 ms (IQR 0.2975) in first position and 11.2892 ms (IQR 0.2052) in second. The fresh Broad interval spans zero, so the ordinary throughput change remains uncertain. The paired fresh-process Broad comparison with the submitted correction measured 1.80% higher elapsed time. With v19 it was 2.33% higher.

### High-density scalar recovery

Job 6917 ran four processes per solver in alternating launch order. Each process warmed each input and timed three full solves. The range and IQR describe process medians. A ratio above one is faster. This family deliberately combines cancellation with a controlled number of nonzero metric entries.

| Input | Control ms (IQR) | Candidate ms (IQR) | Speedup | Candidate range in ms | Peak tolerance used |
|---|---:|---:|---:|---:|---:|
| N=256, D=44, 513 nonzero | 1.1908 (0.0095) | 0.3245 (0.0111) | 3.670× | 0.3082–0.3400 | 3.682% |
| N=257, D=44, 1,024 nonzero | 1.2471 (0.0028) | 0.4430 (0.0057) | 2.815× | 0.4331–0.4545 | 3.894% |
| N=257, D=64, 1,025 nonzero | 3.8039 (0.0047) | 0.5675 (0.0044) | 6.702× | 0.5552–0.5688 | 0.2081% |
| N=511, D=64, 1,536 nonzero | 13.5115 (0.0082) | 1.1624 (0.0094) | 11.624× | 1.1312–1.1668 | 14.67% |
| N=512, D=88, 2,049 nonzero | 21.1349 (0.0096) | 1.5159 (0.0263) | 13.942× | 1.4596–1.5358 | 17.54% |
| N=513, D=88, 3,072 nonzero | 21.9235 (0.0157) | 2.5202 (0.0082) | 8.699× | 2.4922–2.5243 | 4.539% |
| N=768, D=97, 4,096 nonzero | 42.7488 (0.9676) | 6.0459 (0.0475) | 7.071× | 5.9708–6.0852 | 3.653% |
| N=1023, D=97, 5,120 nonzero | 77.2754 (0.0222) | 12.2832 (0.0857) | 6.291× | 12.1533–12.3376 | 52.99% |
| N=1024, D=128, 513 nonzero | 202.9562 (0.2999) | 2.1383 (0.0182) | 94.917× | 2.1224–2.1646 | 48.61% |
| N=1024, D=128, 1,025 nonzero | 203.0630 (3.3556) | 3.1491 (0.0286) | 64.483× | 3.1013–3.1601 | 29.99% |
| N=1024, D=128, 8,192 nonzero | 203.0563 (0.0146) | 18.4909 (0.1215) | 10.981× | 18.2879–18.6673 | 48.12% |
| N=1024, D=128, 15,360 nonzero | 202.9532 (0.0174) | 34.6115 (0.3653) | 5.864× | 34.1784–35.0580 | 61.73% |

## v23 ordered metric plan

V23 accelerates the scalar FP64 recovery in local v22 (`87d86a3`). It passes **6,850 ratio-checked full calls**, including warmups, repeats and re-entry. Peak use of the contest tolerance was **65.12%** across both outputs. At 257 nonzero coefficients and D=128, the full solve took 0.2744 ms versus 3.4150 ms for v22. On the original D=88 cancellation case it took 0.8358 ms versus 1.1408 ms. The synthetic Broad median was **11.6311 ms** versus 11.6348 ms for v22, 0.03% lower in this comparison. The sub-10 ms target is still open.

For D up to 128, the host prepares an ordered list of at most 512 nonzero (row, column) positions in the metric, once per call that may use scalar recovery. The GPU gets the positions as one 1,028-byte read-only launch argument. A block that needs recovery computes each rounded query product once and shares it across all keys. Both indices fit in a byte. Multiplication and addition retain the order of the scalar loop, with separate FP64 roundings. Under the existing finite magnitude guards an omitted zero term can change a zero sign, which has no effect after exponentiation. The solver uses the full loop when the list is empty, the matrix has more than 512 entries, the width exceeds 128 or the precision guards require it. Neumaier pooling protects small contributions between cancelling features.

This research line combines the submitted compensation with the local v20 protections against errors on larger streamed inputs. It also retains staged retries, signed 24-bit field input and the capped output pool. The submitted correction `c356a3f` received **11.700083 ms** from the organizers. The Dec 28 snapshot kept the v19 best of 11.693195 ms at rank 2. All v23 measurements here are local. [Organizer leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/)

### Validation on V100

- Job 6877 built the seven identical inputs independently. The unmodified evaluator checked the legal D=88 input against the original simulator and reported HACK DEFENDED, with maximum absolute error 5.02e-7. The verifier used a PCIe ×4 V100. Its cold invocation is excluded from all timing tables.
- On PCIe ×16, job 6878 verified all 193 targeted inputs, 1,383 prior legal controls, 82 metric boundary cases, 263 extended replays and 862 additional solves. The four public cases passed twice. Public benchmark medians were 0.71 ms (range 0.71–0.73 over three trials) and 0.79 ms (0.77–0.81 over five). These evaluator calls and the direct verifier are separate from the ratio-checked total.
- The 193 targeted inputs include 87 student-eligible failures on v19. The separate 263 larger inputs include 76 failures in the original 216-case contact family and 47 in other families. V19 and the submitted compensation both miss the same 123 extended cases. The local v23 replay passed every case.
- Jobs 6881 and 6882 combine 255–257 and 511–513 nonzero coefficients with cancellation at shared deposits. Two independent CPU calculations agreed bit for bit on all 27 new legal inputs. The supplied simulator also matched the three smallest cases. All 108 checked calls across the submitted, combined, v22 and v23 solvers passed. Peak v23 use was 61.73%. All checks apply 1e-6 + 1e-5 × |reference| separately to each grid and energy element. These examples target known risks and cannot establish a universal error bound.

### Recovery timing

Job 6885 ran full solves in four fresh processes per solver with one warmup and three timed calls in each, reversing launch order across cycles. Tables give the median of process medians, interquartile range in parentheses and the range across process medians. A positive saving means shorter elapsed time. The peak fraction is the largest error divided by the allowed error. The results include all controls, including slower cases.

| Input | Control ms (IQR) | Candidate ms (IQR) | Time saved | Candidate range, ms | Peak fraction |
|---|---:|---:|---:|---:|---:|
| d128 | 1.8638 (0.0174) | 1.0986 (0.0095) | +41.06% | 1.0845–1.1026 | 0.61727 |
| d24 | 0.6226 (0.0025) | 0.5938 (0.0100) | +4.63% | 0.5892–0.6015 | 0.22933 |
| d64 | 0.9403 (0.0089) | 0.7923 (0.0176) | +15.74% | 0.7834–0.8042 | 0.41884 |
| d88 | 1.1408 (0.0030) | 0.8358 (0.0041) | +26.74% | 0.8278–0.8437 | 0.50247 |
| evolved | 1.8767 (0.0303) | 1.1154 (0.0163) | +40.57% | 1.1002–1.1373 | 0.59103 |
| mixed-00 | 0.1599 (0.0018) | 0.1734 (0.0064) | -8.45% | 0.1527–0.1746 | 0.031261 |
| mixed-19 | 1.0037 (0.0043) | 0.8100 (0.0212) | +19.31% | 0.7925–0.8247 | 0.14603 |
| round-1-0-0 | 1.8609 (0.0096) | 1.0836 (0.0125) | +41.77% | 1.0746–1.1050 | 0.65123 |
| row06, D=95, 32 entries | 0.3166 (0.0007) | 0.2505 (0.0062) | +20.89% | 0.2457–0.2543 | 9.9434e-10 |
| row19, D=96, 256 entries | 0.4423 (0.0061) | 0.3822 (0.0035) | +13.58% | 0.3794–0.3884 | 1.2623e-09 |
| row20, D=97, 257 entries | 1.5855 (0.0069) | 0.2576 (0.0035) | +83.75% | 0.2535–0.2609 | 1.337e-09 |
| row25, D=44, 1936 entries | 0.4146 (0.0034) | 0.3981 (0.0032) | +3.99% | 0.3959–0.4015 | 1.1559e-09 |
| row45, D=127, 256 entries | 0.3699 (0.0027) | 0.1857 (0.0020) | +49.79% | 0.1842–0.1875 | 2.4363e-09 |
| row46, D=128, 257 entries | 3.4150 (0.0021) | 0.2744 (0.0020) | +91.96% | 0.2713–0.2767 | 1.6792e-09 |
| row47, D=129, 288 entries | 3.2955 (0.0056) | 2.4173 (0.0010) | +26.65% | 2.4165–2.4178 | 1.3837e-09 |
| row51, D=64, 4096 entries | 0.2607 (0.0063) | 0.2542 (0.0069) | +2.48% | 0.2491–0.2591 | 3.2366e-08 |
| row68, D=97, 224 entries | 0.3330 (0.0017) | 0.2509 (0.0071) | +24.64% | 0.2473–0.2548 | 5.5557e-09 |
| row70, D=128, 255 entries | 0.4028 (0.0007) | 0.2124 (0.0036) | +47.27% | 0.2100–0.2201 | 2.6229e-10 |
| row77, D=88, 7744 entries | 0.5431 (0.0035) | 0.5658 (0.0019) | -4.17% | 0.5649–0.5699 | 1.8391e-10 |

### Density at fixed shape

These 131-particle controls hold the keys, coordinates and grid fixed for each width and extend the same nonzero prefix. At D=128, 512 to 513 entries increased v23 time from 0.3242 to 3.6473 ms. At D=97 the same transition took 0.3048 to 1.5069 ms. The capacity change moves a sharp boundary. It leaves denser cases as an optimization target.

| Input | Control ms (IQR) | Candidate ms (IQR) | Time saved | Candidate range, ms | Peak fraction |
|---|---:|---:|---:|---:|---:|
| d128-n16384 | 3.6185 (0.0179) | 3.6405 (0.0027) | -0.61% | 3.6385–3.6453 | 8.151e-10 |
| d128-n255 | 0.4580 (0.0058) | 0.2629 (0.0075) | +42.61% | 0.2583–0.2698 | 6.6317e-10 |
| d128-n256 | 0.4556 (0.0052) | 0.2634 (0.0035) | +42.18% | 0.2583–0.2661 | 6.2172e-10 |
| d128-n257 | 3.8077 (0.0186) | 0.2628 (0.0017) | +93.10% | 0.2612–0.2653 | 6.4935e-10 |
| d128-n511 | 3.7220 (0.0222) | 0.3268 (0.0013) | +91.22% | 0.3254–0.3282 | 4.8356e-10 |
| d128-n512 | 3.7214 (0.0216) | 0.3242 (0.0009) | +91.29% | 0.3236–0.3248 | 5.5264e-10 |
| d128-n513 | 3.7205 (0.0184) | 3.6473 (0.0085) | +1.97% | 3.6436–3.6562 | 8.0133e-10 |
| d97-n255 | 0.3484 (0.0047) | 0.2696 (0.0011) | +22.62% | 0.2687–0.2702 | 2.5543e-10 |
| d97-n256 | 0.3471 (0.0091) | 0.2686 (0.0026) | +22.61% | 0.2681–0.2763 | 2.5543e-10 |
| d97-n257 | 1.4583 (0.0351) | 0.2693 (0.0026) | +81.53% | 0.2675–0.2755 | 3.2509e-10 |
| d97-n511 | 1.4175 (0.0105) | 0.3018 (0.0035) | +78.71% | 0.2997–0.3039 | 2.5543e-10 |
| d97-n512 | 1.4248 (0.0172) | 0.3048 (0.0028) | +78.61% | 0.3017–0.3060 | 2.5543e-10 |
| d97-n513 | 1.4242 (0.0183) | 1.5069 (0.0008) | -5.80% | 1.5065–1.5079 | 2.5543e-10 |
| d97-n9409 | 1.3770 (0.0169) | 1.5096 (0.0032) | -9.63% | 1.5058–1.5120 | 2.9026e-10 |

### Fresh three-workload trials

Jobs 6885 and 6887 compare the selected build in both process orders over four independent seed groups per suite. Each process warms the three workloads, then runs three fresh-input rounds with full transfers and synchronization. A sample is the sum of the three calls in a round. The table gives the median of process medians, with interquartile ranges. The 95% resampling intervals use 5,000 draws of whole seed groups, preserving both launch orders. Four groups provide limited resolution for small changes. The hardware was a 150 W Tesla V100 PCIe ×16 with four vCPUs, 8 GiB and node-0 memory. The tables exclude the original screen and profiler. The labels `robust22`, `comp21` and `v19` refer to the parent, the submitted solver and the previous v19 solver.

| Baseline | Synthetic suite | Pairs | Control ms (IQR) | Candidate ms (IQR) | Time saved | Wins | 95% interval, saved time |
|---|---|---:|---:|---:|---:|---:|---:|
| robust22 | Broad | 8 | 11.6348 (0.0333) | 11.6311 (0.1825) | +0.03% | 5 | -0.55% to +0.70% |
| robust22 | Irregular | 8 | 13.5101 (0.0586) | 13.4700 (0.1238) | +0.30% | 5 | -0.21% to +1.42% |
| robust22 | Primary | 8 | 9.7089 (0.2355) | 9.6679 (0.0894) | +0.42% | 4 | -2.10% to +1.53% |
| robust22 | Stretch | 8 | 15.7287 (0.3471) | 15.6330 (0.1903) | +0.61% | 5 | -0.21% to +1.38% |
| robust22 | Varied | 8 | 12.2501 (0.2975) | 12.1676 (0.1043) | +0.67% | 5 | -0.54% to +3.00% |
| comp21 | Broad | 8 | 11.2694 (0.1061) | 11.6321 (0.1685) | -3.22% | 0 | -4.78% to -2.65% |
| comp21 | Irregular | 8 | 13.0795 (0.2571) | 13.4720 (0.1721) | -3.00% | 0 | -3.20% to -2.58% |
| comp21 | Primary | 8 | 9.6224 (0.4716) | 9.6504 (1.0073) | -0.29% | 2 | -29.89% to +1.07% |
| v19 | Broad | 8 | 11.2130 (0.2434) | 11.6113 (0.1316) | -3.55% | 1 | -4.70% to -1.41% |
| v19 | Irregular | 8 | 13.1625 (0.1123) | 13.4225 (0.1331) | -1.97% | 1 | -3.59% to -1.37% |
| v19 | Primary | 8 | 9.3797 (0.0569) | 9.6866 (0.0821) | -3.27% | 1 | -4.36% to -2.77% |

The Broad interval for the v22 comparison spans zero, as do the other four suites. These runs support a recovery improvement with unresolved changes to ordinary throughput. Primary varied especially widely in the separate comparison with the submitted solver. The table keeps those samples.

A separate same-process control gave v23 18 wins in 36 Broad rounds. Its median was 11.6131 ms (IQR 0.3847) in first position and 11.0421 ms (IQR 0.1447) in second. Order effects can exceed the apparent gain of a small change. Compared with the submitted solver, fresh Broad time was 3.22% higher. Compared with v19 it was 3.55% higher. These are separate matched runs.

### Decisions and trade-offs

- Each scalar block now reserves 6,272 bytes of shared memory including reductions. NVCC reported 62 registers per thread, zero spills and zero stack frame on sm_70. Building the list once removes the repeated warp scan but increases CPU work and launch data. The dense D=88 control took 4.17% longer and the small mixed-00 case took 8.45% longer. The list also requires CUDA support for a grid-constant parameter, available in the tested 12.4 build.
- Increasing the existing single-warp list alone gave 1.8015 ms on D=128. A cooperative block scan gave 1.1899 ms and handled a dense control more cheaply. The host list gave 1.0879 ms on D=128 in that same initial screen and the best result on both 257-entry controls. Simpler sharing and faster sparse recovery justified the measured dense cost.
- The validation archive records complete calls and replays, including repetitions, at the cost of a larger evidence set. Fresh processes reduce history effects at the cost of startup and fewer independent inputs per allocation. Synthetic controls give reproducible comparisons while the hidden shapes and official placement remain unknown. The local branch preserves the original measurements and source digests.

## v22 integrated recovery

### Scope and numerical behavior

This checkpoint adds the submitted compensated summation to the v20 recovery line and accelerates the scalar score calculation. Two separate mechanisms caused inaccurate deposits on earlier builds.

- Strong cancellation within a feature can hide many small contributions in a long weighted sum. Repeating the deposit at a site with a negative background amplifies it. The submitted Neumaier correction reduces that loss on sensitive scalar rows. This corrects the earlier v20 eligibility assessment. A later search found 87 student-eligible failures on v19 among 193 targeted inputs. The official v21 grade was **11.700083 ms** for `c356a3f`. The organizer’s Dec 28 snapshot retained the v19 best of 11.693195 ms at rank 2. [Leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/)
- A separate 263-case dataset contains 123 v19 failures on larger streamed inputs. It includes the 76 failures and 140 controls in the original 216-case contact family. The local v20 work screens the field near each site and refines additional attention terms where small energy errors can dominate the final field. The submitted v21 still fails these 123 selected inputs. This checkpoint carries both fixes.

The integrated control is `combined21`, local `b80e4f1` plus the submitted pooling correction. All three builds share the scalar recovery gates. For an eligible finite query with at most 128 features, v22 compacts at most 256 nonzero metric entries in row-major order. One warp computes the rounded products of the query and metric once per refined query. Every surviving key multiplies and adds those products in the same order as the scalar loop. The original loop handles unsupported ranges, a zero-length list and overflow. A zero coefficient with bounded finite features can change a zero sign, which has no effect after exponentiation.

### Validation

**4,587 ratio-checked full calls passed** including warmups, repeats and re-entry. Peak use of the allowed error was **65.12%** across both returned arrays. The checks apply `1e-6 + 1e-5 × abs(reference)` at every element. The unmodified contest verifier, two public runs and the ratio-checked set are reported separately.

- On the saved 1,024 × 88 legal input, the original simulator and unmodified verifier reported a maximum absolute error of 5.02e-7. The verifier ran on PCIe ×4. Use this trial for correctness. The earlier v19 result was 1.071e-6 on the same input.
- The V100 PCIe ×16 replay passed the 193 targeted inputs and 1,383 prior legal controls. The 82 new controls include 76 student-eligible cases and six extended width-129 cases. They exercise signed zeros, subnormals, partial widths, mixed keys, ties, different grid sizes and the compact-list boundary. A separately compiled FP64 scalar implementation supplies references. Four small examples also matched the original Python solver bit for bit.
- The 263 saved extended inputs passed against both archived references. Another 862 stress calls cover failures of the fast path, varied inputs, numerical boundaries, retained results and changing shapes. The 84 additional split-slot examples passed. The unmodified public evaluator passed all four cases twice with medians of 0.87 ms over three trials and 0.77 ms over five trials.

### Scalar refinement timing

For the saved D=88 case, full-solve time fell from 80.9236 to 1.0488 ms (77.2×). For D=128 it fell from 214.5756 to 1.7071 ms (125.7×). The table uses four fresh processes per solver with three timed calls in each, reversing solver order across cycles. The first eleven controls vary metric density, width and the position of entries. A speedup below one indicates that the candidate took longer. The largest recorded slowdown was row20 with 257 nonzeros at D=97, from 1.2751 to 1.4264 ms (+11.87%).

| Input | Baseline ms (IQR) | Candidate ms (IQR) | Candidate range, ms | Speedup | Tolerance used |
|---|---:|---:|---:|---:|---:|
| row06 · D=95, 32 nonzero | 1.3048 (0.0003) | 0.2864 (0.0020) | 0.2848–0.2911 | 4.56× | 9.9e-08% |
| row19 · D=96, 256 nonzero | 2.1758 (0.0022) | 0.4004 (0.0014) | 0.4001–0.4043 | 5.43× | 1.3e-07% |
| row20 · D=97, 257 nonzero | 1.2751 (0.0048) | 1.4264 (0.0111) | 1.4158–1.4322 | 0.89× | 1.3e-07% |
| row25 · D=44, 1936 nonzero | 0.3742 (0.0073) | 0.3739 (0.0061) | 0.3705–0.3777 | 1.00× | 1.2e-07% |
| row45 · D=127, 256 nonzero | 1.1165 (0.0047) | 0.3405 (0.0045) | 0.3382–0.3430 | 3.28× | 2.4e-07% |
| row46 · D=128, 257 nonzero | 3.0517 (0.0017) | 3.0506 (0.0020) | 3.0479–3.0527 | 1.00× | 1.7e-07% |
| row47 · D=129, 288 nonzero | 2.8911 (0.0077) | 2.9465 (0.0029) | 2.9426–2.9517 | 0.98× | 1.4e-07% |
| row51 · D=64, 4096 nonzero | 0.2413 (0.0036) | 0.2393 (0.0008) | 0.2384–0.2403 | 1.01× | 3.2e-06% |
| row68 · D=97, 224 nonzero | 1.2655 (0.0019) | 0.3087 (0.0043) | 0.3042–0.3113 | 4.10× | 5.6e-07% |
| row70 · D=128, 255 nonzero | 1.3410 (0.0061) | 0.3681 (0.0009) | 0.3668–0.3689 | 3.64× | 2.6e-08% |
| row77 · D=88, 7744 nonzero | 0.4904 (0.0010) | 0.4949 (0.0026) | 0.4914–0.4960 | 0.99× | 1.8e-08% |
| d128 | 214.5756 (0.0977) | 1.7071 (0.0099) | 1.6921–1.7191 | 125.70× | 61.73% |
| d24 | 6.0936 (0.0180) | 0.5686 (0.0037) | 0.5654–0.5753 | 10.72× | 22.93% |
| d64 | 52.5458 (0.0326) | 0.8639 (0.0161) | 0.8571–0.8852 | 60.82× | 41.88% |
| d88 | 80.9236 (0.0220) | 1.0488 (0.0100) | 1.0352–1.0577 | 77.16× | 50.25% |
| evolved | 214.6046 (0.0650) | 1.7123 (0.0080) | 1.6959–1.7153 | 125.33× | 59.10% |
| mixed-00 | 0.3621 (0.0135) | 0.1540 (0.0094) | 0.1492–0.1778 | 2.35× | 3.13% |
| mixed-19 | 47.5942 (0.0106) | 0.9155 (0.0049) | 0.9118–0.9287 | 51.99× | 14.60% |
| round-1-0-0 | 214.6195 (0.0368) | 1.7000 (0.0112) | 1.6899–1.7082 | 126.25× | 65.12% |

### Three-workload measurements

Each entry is the median of eight process medians, with four disjoint seed groups run in both launch orders. Each solver warms three cases in its own process. Each timed total covers three fresh solves including transfers, checks inside the solver, retries and synchronization. Both output arrays and the input fingerprints are checked outside the timer. The runs used a 150 W Tesla V100 PCIe ×16, four vCPUs and 8 GiB. Memory was bound to node 0. The suite names are synthetic. Each row has its own matched control. Positive savings denote shorter times.

| Baseline | Suite | Fresh pairs | Baseline ms (IQR) | Candidate ms (IQR) | Range, candidate ms | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| combined21 | Broad | 8 | 11.6371 (0.3167) | 11.8121 (0.1329) | 11.6926–11.9355 | -1.50% | 3 |
| combined21 | Irregular | 8 | 13.5104 (0.0952) | 13.4339 (0.2147) | 13.3253–13.6742 | +0.57% | 4 |
| combined21 | Primary | 8 | 9.7052 (0.1273) | 9.7322 (0.1829) | 9.5755–10.1146 | -0.28% | 1 |
| combined21 | Stretch | 8 | 15.7697 (0.2703) | 15.7255 (0.3461) | 15.2854–15.8600 | +0.28% | 4 |
| combined21 | Varied | 8 | 12.3017 (0.0438) | 12.2230 (0.1574) | 12.0046–12.4149 | +0.64% | 7 |
| comp21 | Broad | 8 | 11.3704 (0.3357) | 11.7640 (0.2231) | 11.4531–12.0501 | -3.46% | 1 |
| comp21 | Irregular | 8 | 13.1566 (0.1016) | 13.4813 (0.1256) | 13.3141–13.6785 | -2.47% | 0 |
| comp21 | Primary | 8 | 9.4486 (0.2047) | 9.8096 (0.1804) | 9.5521–9.9490 | -3.82% | 0 |
| v19 | Broad | 8 | 11.4499 (0.1216) | 11.7186 (0.1818) | 11.4672–11.9330 | -2.35% | 2 |
| v19 | Irregular | 8 | 13.0525 (0.0595) | 13.4973 (0.1371) | 13.3876–13.6221 | -3.41% | 0 |
| v19 | Primary | 8 | 9.4653 (0.1897) | 9.7228 (0.2795) | 9.5785–10.2219 | -2.72% | 0 |

Against the integrated control on Broad, the v22 median was 1.50% slower. Launching the control first gave a 1.52% slowdown and launching it second gave a 1.05% slowdown. Resampling the four seed groups gives a descriptive 95% interval from 2.72% slower to 0.84% faster. The scalar loop is a selective recovery. Representative workloads primarily exercise other paths. The current research goal is a fresh Broad median below 10 ms.

In the separate alternating control, each solver won 18 of 36 Broad rounds. The baseline measured 11.5995 ms (IQR 0.4891) and v22 measured 11.4780 ms (IQR 0.5927). The v22 median was 11.8065 ms in first position and 11.2056 ms in second position. The order effect was larger than the apparent difference between solvers. The measured improvement is on sparse precision recovery. The cost of the other local reliability changes remains visible against v19 and the submitted v21.

### Decisions and trade-offs

- A compact list reduces repeated work on sparse metrics. Reserving 3,076 bytes of shared storage per block and scanning part or all of the metric can cost time on dense and small cases. Length 256 bounds the storage cost and creates a performance discontinuity at 257 entries. It imposes no restriction on accepted inputs. Skipping entire zero rows used less shared memory and helped clustered sparsity, with a slower result on the main cancellation cases.
- Compensated pooling adds arithmetic and can differ from sequential reference rounding. A one-ulp CPU/GPU exponential difference also remains possible. The tolerance checks cover observed cases. Neither the sampled attention screen nor the local diffusion fit establishes a universal error bound.
- The integrated line retains wider signed 24-bit grid input, spare pinned outputs under the 256 MiB cap, neighborhood checks, staged retries and the bounded FP64 reaction approximation. Compared with the submitted code these decisions can increase transfer volume, cold-start time, memory use and ordinary attention cost. They improve input range, retained-output behavior and accuracy on near-cancellations. An attention failure followed by a grid failure can require a third pass.
- Order-balanced fresh processes measure ordinary performance with input generation and checks outside the clock. This costs more runs and still admits system drift. The separate alternating same-process trials share warm caches and clocks. The public evaluator, the synthetic three-call tests and the official hidden suite use different shapes and protocols. The enlarged regression collection is deliberately biased toward difficult inputs.
- The development branch preserved v21 during the contest window. The subsequent research checkpoints have separate synthetic timings.

## FP64 pooling correction

The original `eval.py --verify-hack` accepted a bounded input and
reported an accuracy failure on v19 (`3643fff`). The reference cell was
about `9.00e-12`. Repeated deposits accumulated an absolute error of
`1.071e-6` against a tolerance of approximately `1e-6`. A clean build
with compensated summation passed the same verifier on the same input
with maximum absolute error `5.02e-7`. Both verifier runs used a
V100 PCIe ×4. The timing and regression runs below used PCIe ×16.

The reference normalizes weights before pooling. In the FP64 retry,
v19 accumulated unnormalized products and divided at the end. Small
terms between large contributions of opposite sign can round away.
Reproducing the reference's normalization and addition order on the
GPU still failed 15 of 145 probes. A trace showed a one-ulp difference
between CPU and GPU exponentials at the same shifted score.

The correction uses a Neumaier residual in `refine_pool` to retain
low-order terms, including when the next term exceeds the running sum.
Each product rounds separately. The extra arithmetic costs time on
sensitive rows. Across 12 warmed calls per solver in four fresh process
pairs, the failing input's median rose from 80.7530 to 80.9376 ms.
Interquartile ranges were 0.0290 and 0.0341 ms. Each solver ran first
in two pairs.

| V100 PCIe ×16 checks | Inputs | v19 failures | Corrected failures | Peak corrected tolerance use |
|---|---:|---:|---:|---:|
| Coherent deposits | 48 | 27 | 0 | 64.55% |
| Rounding boundaries and integration | 97 | 37 | 0 | 65.12% |
| Held-out shapes, steps and signs | 48 | 23 | 0 | 62.67% |
| Earlier bounded cases | 1,383 | 0 | 0 | 12.31% |

I checked both outputs against FP64 references in simulator order.
The 193 new cases also agreed bit for bit between a complete scalar
calculation and an independent Python calculation that exploits
identical query scores. These targeted inputs measure the failure
mechanism. Their failure rate depends on how they were selected.

On synthetic Broad, eight matched pairs of fresh processes measured
11.6171 ms for v19 and 11.4417 ms for the correction. The interquartile
ranges were 0.3019 and 0.2273 ms. Each process warmed all three workloads
and timed three rounds with fresh inputs. Each of four seed groups ran
in both launch orders. The correction won six pairs. When I alternated
the solvers in one process, each won 18 of 36 rounds. The difference
on Broad is small relative to run-to-run variation.

The correction passed 862 additional stress calls, using at most
76.25% of tolerance. A separate set of 263 adversarial inputs beyond
`HACK_BOUNDS` exercises streamed attention. Both versions failed the
same 123 inputs there. The integrated v22 and later builds passed all 263 cases.

## v20 long-trajectory recovery checkpoint

The candidate `rescue` passed **2,879 recorded full calls**, including warmups, repeats and reruns. The largest error used **57.89%** of the allowed elementwise error. The three-call Broad target is under 10 ms. These measurements come from synthetic workloads on a 150 W Tesla V100 PCIe ×16, with four vCPUs and 8 GiB. The official v19 result appears below.

### Fresh-process comparisons

Each solver runs in its own process. Each process warms all three workloads, then runs three round totals with fresh inputs. Each timed solve includes transfers, all recovery attempts and synchronization. Reverse the order of the two processes on the same inputs. The table shows medians of the process medians and interquartile ranges. Positive savings denote shorter times. A pair is a win when the candidate's median is smaller. Results with two pairs are preliminary.

| Memory | Retained | Suite | Pairs | v19 ms (IQR) | Candidate ms (IQR) | Time saved | Wins |
|---|---|---|---:|---:|---:|---:|---:|
| bind | latest | Broad | 2 | 11.8100 (0.0274) | 11.8995 (0.0935) | -0.76% | 1 |
| bind | latest | Irregular | 2 | 13.2303 (0.0806) | 13.6159 (0.0969) | -2.91% | 0 |
| bind | latest | Primary | 2 | 9.5944 (0.0466) | 9.6981 (0.0349) | -1.08% | 0 |
| bind | latest | Stretch | 2 | 15.3393 (0.0083) | 15.9574 (0.1983) | -4.03% | 0 |
| bind | latest | Varied | 2 | 12.0810 (0.0414) | 12.2437 (0.0197) | -1.35% | 0 |
| bind | warmup | Broad | 2 | 11.8516 (0.2328) | 11.8695 (0.0357) | -0.15% | 1 |
| bind | per workload | Broad | 2 | 36.0060 (0.3387) | 11.7760 (0.0084) | +67.29% | 2 |

With memory bound to node 0, the Broad process medians ranged from 11.7826 to 11.8375 ms on v19 and 11.8060 to 11.9929 ms on the candidate. The savings by launch order were -1.79% with v19 first and +0.27% with the candidate first. Workload medians can differ from the median of the full total.

Holding each previous result through the next solve of that workload increased the value of spare output buffers. Warmup in this mode took 211.3454 ms on v19 and 278.3171 ms on the candidate, including initialization. The candidate made zero pinned-output allocation attempts in 12 post-warmup rounds with allocation tracing. The lifetime test reached 256.0 MiB under the 256 MiB native cap and released all tracked allocations.

### Recovery measurements

The times include every failed attempt inside each solve. The counts cover repeated measurements of the same exceptions in two process orders. The field group uses a 2048 × 2048 grid and gather uses a 1511 × 1523 hotspot grid. Key tests perturb the features. The 1.64 input exceeds the old triplet format's range and fits in 24 bits.

| Single solve | Condition | v19 ms (IQR) | Candidate ms (IQR) | Time saved | Wins |
|---|---|---:|---:|---:|---:|
| field | 1.538 to 1.999999 | 25.6556 (0.3163) | 5.0126 (0.2281) | +80.46% | 24/24 |
| field | above 2 | 25.7213 (0.3175) | 20.7573 (0.2402) | +19.30% | 12/12 |
| gather | 1.538 to 1.999999 | 16.9006 (0.2209) | 3.4317 (0.1073) | +79.69% | 24/24 |
| gather | above 2 | 16.8841 (0.2770) | 15.3541 (0.3783) | +9.06% | 10/12 |
| key | large feature | 7.1835 (0.0903) | 3.2090 (0.0719) | +55.33% | 12/12 |
| key | repeated keys | 8.3060 (5.3542) | 4.4539 (2.5301) | +46.38% | 11/12 |
| key | narrow distribution | 2.7812 (0.0678) | 2.7911 (0.0642) | -0.36% | 6/12 |
| key | large feature and 1.64 field | 7.6643 (0.0676) | 4.5011 (0.1433) | +41.27% | 12/12 |

### Accuracy and eligibility

- The uninstrumented build passed every one of 1,383 distinct inputs accepted by the organizer's counterexample validator. A separate build recorded executed CUDA kernels on the same inputs. These tests reached direct FP64 pooling, cuBLAS and scalar attention refinement, split-product attention, four-step bands and FP64 evolution. The peak against scalar-order FP64 was 12.31% of tolerance. Earlier runs with different transfer choices also passed.
- A separate 263-case archive includes all 216 targeted cases, with 76 failures and 140 passing controls on v19, plus 44 failing narrow impulses and 3 other failures selected via reference energy. Every archived case has more than 1,024 particles. The candidate passed the entire replay with peak tolerance use 57.89%. Each outcome agrees against both saved FP64 references. The targeted sampling precludes estimating a natural failure rate.
- Both output arrays must be finite and meet `1e-6 + 1e-5 × abs(reference)` at every element. The reference checks include input fingerprints, independently computed CPU results, small bitwise comparisons with the original simulator and an FP64 GPU path. Tests also cover retained NumPy views, allocation refusal, concurrent calls, serial OpenMP and noncontiguous inputs.
- The public evaluator passed all four cases. The first public timing runs gave 0.77 ms over 3 trials and 0.72 ms over 5 trials. These times refer to the public workload alone.

### Isolating the long-trajectory change

Job 6691 compared this version directly with the preceding reliability checkpoint, using the same two out-of-range values and three measured repetitions per process order. Field recovery fell from 25.7687 ms (IQR 0.2295) to 20.8061 ms (0.4083), saving 19.26%. Hotspot recovery fell from 17.0490 ms (0.2986) to 15.4401 ms (0.2560), saving 9.44%. The candidate won all 12 comparisons in each regime. Its ordinary Broad result against the preceding build was 12.0051 ms versus 11.8792 ms, with a different winner in each order. The v19 comparisons above use separate processes on the same input seeds. The time savings apply to long recoveries.

The four-step tile handles odd widths and unaligned buffers with scalar loads. The rational reaction uses positive denominator coefficients on [−3, 3]. The calculated residual bound of 4.31e−17 for the coefficient fit excludes runtime arithmetic. The V100 results for 96 forced retries, including values adjacent to the interval endpoints, used at most 7.48e−9 of tolerance. The gate excludes the entire counterexample step range. Short trajectories, large values and tails use the original reaction.

### Official v19 baseline and historical controls

The [organizer's leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/) recorded **11.693195 ms, rank 2** for v19 at 2026-12-26 16:11 UTC. First place was 10.781076 ms. The two results differed most in hotspot and diffusion. The organizer's private workloads, placement and timing sequence are unknown.

The v18 to v19 improvement was 12.78% in the 24 alternating Broad rounds, 5.04% in fresh processes (12.0474 to 11.4401 ms) and 10.22% officially (13.024944 to 11.693195 ms). The same v18 implementation took 11.8438 ms in one paired session and 12.6098 ms in another, a 6.47% difference. Compare changes within matched sessions.

In v19 development, jobs 4827–4828 saved 0.044 ms on a square field with triplet packing, while the three-field suite rose from 15.7112 to 15.9961 ms and peak tolerance use rose from 40.40% to 77.46%. This led to the initial rejection. With revised compiler settings, job 4941 measured 10.9745 ms at 24 bits, 10.9322 ms with triplets and 10.9424 ms with paired feedback. Triplets also kept more numerical headroom than feedback. Extending the 682,000 scale to localized patches later reduced the total from 10.9441 to 10.8513 ms in job 4978. Those later screens motivated restoring triplets for v19.

### Decisions and trade-offs

#### Accuracy, reliability and eligibility

- **Counterexamples and larger inputs.** Check the scalar order on bounded cases and combine it with faster independent GPU and NumPy FP64 calculations on larger cases. Full scalar attention scales with the square of both dimensions, which limits exhaustive large-input comparison. The strict implementation matched the legacy simulator bit for bit on seven small controls. HACK_BOUNDS applies to student counterexamples only. Larger inputs remain relevant to grading.
- **Reference selection.** Keep every targeted contact input plus every additional confirmed v19 failure in a separate immutable dataset. Storing both original inputs and generators costs 2.84 GB compressed and makes replay independent of changes in random generation. Frozen worst rows help diagnose the same defect, while unselected draws test generalization. The other passing impulse and shell inputs can be regenerated from the selection manifests.
- **Selective attention.** Near a cancellation, a small energy error can become a large fraction of the output tolerance. For example, contact-120 reached 222.76% in the grid on v19. Check the center, axial neighbors and local negative field around each deposit during upload. Spend additional FP64 work where screening indicates risk. Score spread still matters, so the control leaves a floor even at seemingly safe sites. Concentrated deposits have a separate margin. The added CPU reads, masks, transfers and longer lists trade ordinary throughput for accuracy. A sample or neighborhood is a heuristic and gives no universal error guarantee. On 144 unseen ordinary cases, both builds passed. Maximum grid and energy percentages fell from 69.68 and 59.85 to 35.95 and 19.31 in the first integrated build.
- **Recovery.** Distinguish attention failures from invalid fields, deposits and combined failures. Repeat precise attention while preserving independently checked diffusion for an attention-only failure. Read the original inputs again and use FP64 for grid errors or a second failure. A later grid error can therefore cause a third attempt. A separate attention check catches overflowing feature conversions during packing and drains all outstanding operations before reuse. This adds checking work to the ordinary path and saves the expensive invalid stream.
- **Output lifetime.** Keep eight idle slots and prepare up to three spare buffers after a miss. The extra slot over the two-spare prototype covers the latest result, per-workload retention and concurrent view lifetimes in the measured workloads. The cost is higher initial latency, locked memory, and possible allocation refusal when many live views consume the shared cap. Ordinary NumPy storage remains the fallback. Eight idle slots alone still incurred timed allocation. Three spares avoided the roughly 6 ms isolated public outliers seen with two spares.
- **Staging and range.** Standardize large-grid input on signed 24-bit values, which raises host-to-device volume by 12.5% for formerly triplet-packed values. It removes the lower range limit near 1.5375 and improves flat-field accuracy. A spatially constant quantization error has zero discrete Laplacian. Only reaction changes that offset on a uniform field. On the packing probes, peak grid tolerance use fell from 56.07% to 12.16%. Matched same-process Broad trials showed a 0.51% cost within the observed timing variation. Most moderate range exceptions now finish on the first attempt.
- **Buffers and CPU placement.** Reuse two upload slots with eligible direct downloads, including registered alternate memory. This can reduce memory traffic at the cost of more copy events and producer synchronization. The default-memory control with the revised ring measured 11.2258 to 10.8957 ms on Broad. Page policy, actual page placement and CPU placement can differ. The solver honors the caller's affinity. Worker tracing verified 0/1, 0/4, 1/0 and 4/0 in separate runs. Cross-CCX placement produced no reliable speedup. Cross-die execution was unavailable within the worker allocation. No controller counter established saturation.
- **Grid approximation.** The original smoothness test sent 1 of 18 Broad bands, all 18 Irregular bands and 3 of 12 Primary bands to ordinary sweeps in the initial sample. With three independent square seeds, rejected counts were 0/0/0 at D=16, 0/2/3 at D=32 and 6/6/6 at D=48 and 64. Use the refitted stages after ordinary updates and 14/22 thresholds on field magnitude and Laplacian. This admits less smooth inputs to the approximation. The more aggressive 18/30 control at smaller time steps gave inconsistent benefits. The combined algorithm keeps the full overlap, the repeated-site correction and the existing step and time guards.
- **Measurements.** Use reversed launch orders in fresh interpreters for the main comparisons, with matching inputs, output lifetimes, memory policy and reference digests. Separate paired trials reduce session variation but allow the preceding solver to influence cache and clocks. Standalone comparisons cost more and still experience startup and machine drift. Public timing, synthetic timing and the leaderboard answer different questions. CPU and kernel diagnostics add overhead, so time uninstrumented builds. The installed software lacked Compute Sanitizer. Correctness evidence comes from actual outputs, lifetime checks and independent references.
- **Publication.** Preserve local research checkpoints and reproducible patches based on v19. The organizer's Dec 27–28 window allowed patches to confirmed failures. The known v19 failures at the time of this v20 snapshot were outside the student bounds. The subsequent bounded failures and correction are recorded above. The measured research results have no official grading.

#### Other controls and exclusions

| Experiments | Reason for the decision |
|---|---|
| 6560–6567, 6571–6579, 6586, 6594 | Wider packing retry helped moderate exceptions, while two overflowing formats cost an extra pass. The 24-bit first attempt removes that branch. Mixing output memory policies, forcing affinity or changing ring use alone showed order effects. |
| 6577, 6598, 6611–6615, 6623, 6631–6635 | Earlier attention and grid uploads, differently sized slots, splitting the first field segment, and deferring work gained time in isolated cases. Benefits varied by regime. A third producer and early FP32 downloads expanded on the caller both lost time. Keep two upload workers and direct FP64 output on fast links. |
| 6581, 6600–6604, 6619, 6637, 6641, 6661, 6669 | Per-tile detection avoided some fallback work but added synchronization and extra launches. Alternative fit depths, larger groups, earlier activation, a second smoothness check, patch geometries, widths and different band counts gave small or inconsistent changes across shapes. Preserve the 16-step grouping and the measured overlap. |
| 6596, 6602–6607, 6613–6617, 6621, 6629, 6633, 6639, 6647, 6657 | Blanket refinement improved difficult rows but raised Irregular time by 9.13% in its screen. Compensated tails, under-refinement and score-only controls exceeded tolerance. Early neighborhood flags were overwritten by a clear operation. After correcting that bug, the cheaper threshold still missed 18 impulse cases. A wider screen had less headroom or more runtime than the selected version. |
| 6643–6645, 6651, 6653–6655, 6666 | Alternative sums, biased encoding, panel schedules and a dedicated screening worker added code or worsened other suites. A separate guarded AVX2 feature loop reduced compiler spills and kept overflow detection, adding a dedicated path for cached input. |
| 6649, 6659, 6677 | FP64 blocking alone cost time. One early vector-load variant used a misaligned address. The corrected version checks both pointers with even row stride. A restricted four-step implementation with a rational reaction and two FP64 corrections to a reciprocal seed reduced long field recovery from 25.6052 to 20.7500 ms and long hotspot recovery from 16.8042 to 15.3979 ms in isolation. Blocking adds halo work and register pressure. The approximation trades bitwise agreement for speed in its calibrated range. |
| 6681 | Splitting selected-key refinement into thirds to overlap it with downloads increased Broad time 2.39% in isolation. With the reliability changes it saved 0.20% against the previous checkpoint and cost 0.68% on Irregular. Keep the single launch. |
| 6683 | Reducing refinement on rows with lower query spread left 1.87% headroom in the most accurate trial, with slower results on all three original suites. The two more aggressive variants each failed two narrow impulse cases. |
| 6685, 6687 | Host-side timestamps add overhead, and the original trace stopped at the first new suite. Warp compaction increased Broad by 1.03%. Interleaving two rows in each bitmap cut 1.10% on Broad and 1.89% on Primary but cost 0.73% on Irregular. Retain the four-row format. |

The measurement bundle records each individual screen, candidate failure count, peak error and timing spread. Each raw job log identifies the specific build and all checked inputs. Repeated failures in these logs can refer to the same frozen inputs.

## v19 experiments

### Three-workload checkpoint

On one 150 W Tesla V100 PCIe ×16, with four vCPUs on memory node 0
and 8 GiB of host memory, I ran two comparisons in opposite initial
orders. Each warmed all three workloads, then rotated v18, an intermediate
build and v19 for 12 rounds over three seeds. Every solver took each
position four times per run. Each entry below is a median of 24
three-call totals. All warmup and timed outputs passed.

| Synthetic suite | v18 | v19 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 12.6098 ms | 10.998256 ms | 12.78% | 24/24 |
| Irregular | 14.7278 ms | 12.6989 ms | 13.78% | 23/24 |
| Earlier Primary | 10.4731 ms | 9.2928 ms | 11.27% | 24/24 |

The Broad run medians were 10.9768 and 11.0324 ms. Twelve of the 24
totals were below 11 ms. The two central totals were 10.987566 and
11.008946 ms. Their mean cleared the checkpoint by 1.744 microseconds.
The medians when v19 ran first, second and third were 11.3705, 10.9494
and 10.9646 ms. These measurements are sensitive to solver order.

With one solver per fresh Python process and Slurm placement on ×16,
each process ran one warmup and three trials with new inputs. The
median of six Broad process medians fell from 12.0474 to 11.4401 ms.
The v19 medians ranged from 10.834 to 12.172 ms. Across two processes
per solver on each additional suite, Irregular fell from 14.0629 to
13.0363 ms, Stretch from 16.0662 to 15.4489 and Varied from 13.2747
to 11.8349. Individual fields could slow down. The Stretch field
increased from 5.897 to 6.103 ms and the Irregular slab from 5.173 to
5.260 ms. The official judge uses a separate private suite.

### Attention and data movement

- One CPU worker prefetches input while the caller submits copies.
  Four reusable feature slots carry 128 rows for widths over 96 and
  256 otherwise. Two grid slots hold 49,152 cells each. Smaller slots
  reduce cache pressure and require more copy calls and completion
  events. Host unrolling and 256-bit vector preference favor the tested
  CPU. A fourth idle output buffer helps with changing shapes at the
  cost of retaining memory within the 256 MiB native output limit.
- For eligible streamed inputs, the first two blocks per 128 queries
  start scoring before the second projection finishes. Sorting keys
  separately within each range gets high scores into the running peak
  early. Two partial vectors and completion events allow overlap and
  change summation order. The score kernel uses the preceding tile's
  peak to select entries. It can mark extra keys before seeing a
  larger peak. Using each lane's local weights before the exchanged
  weights also changes the order of the light sum.
- The refinement margin depends on score spread and on whether every
  occupied site receives at least 64 particles. Tighter margins save
  high-precision work and give the light sum more influence on the
  result. Rows with weak peaks or over 4,096 selected entries use all
  keys. Wider panels read one key batch ahead and use extra registers.
  The selected pass computes dot products and pooled sums in FP64,
  reduces each exponent in FP64, and uses the hardware FP32 base-two
  exponential for the fractional part. The exponential and the light
  sum both contribute rounding error.
- With direct downloads and recycled slots, eligible long sweeps
  and localized fields at total time 6.4 through 10.56 use 128 bytes
  per 48 inputs, saving one ninth of the usual 24-bit upload. Two
  21-bit values and one 22-bit value share each 64-bit word. The
  common scale is 682,000, doubled for the third value. This increases
  input rounding and lowers the range to about ±1.5375. A value
  outside the range can force a full FP64 retry. A partial final
  group keeps the ordinary three-byte encoding.

### Diffusion and repeated sites

For eligible 96–192 step runs with `dt` from 0.04 through 0.055,
the solver first takes at least 64 ordinary steps. It checks each band
again on every graph replay. If all magnitudes are at most 10.5 and
all five-point Laplacian magnitudes at most 15, eight fitted stages
approximate each group of 16 updates. Other bands take two ordinary
eight-step sweeps. Both routes end in the same buffer. This saves
stencil work on smooth bands and adds a scan, temporary storage,
registers and graph nodes. The fit introduces approximation error.
Using six bands on a fast link can start downloads earlier but adds
halo work. A block-count estimate switches crowded grids to four.

With at most 16 densely occupied sites, a bounded background and
enough space, the solver can evolve the background while finishing
attention. A separate fit for this field starts after at least 24
ordinary steps. Each site gets a 96 × 112 region that includes all
nearby deposits and uses ordinary FP32 sweeps. The host overlays
the central 48 × 48 values. Overlapping regions include the same
deposits and the last copy wins. This requires extra workspace,
an additional transfer and host copies. Truncating the influence
of distant deposits introduces a spatial error.

For the ordinary recurrence, an exponential weight on distance gives
a check on the 24-cell overlap. At total time `t`, use
`a = asinh(24 / (0.4 t))`. The bound over four directions is
`8 (2^20 + 4) exp(t (0.05 + 0.4 (cosh(a) - 1)) - 24 a)`,
or about 4.23 × 10⁻⁹ at `t = 12`. It uses the upper reaction derivative
0.05, a nonnegative neighbor update and the deposit magnitude guard.
The fitted stages and floating-point errors require separate numerical
checks against the original recurrence.

### Verification

The seven measured build inputs passed all four public cases and
10,015 checked calls across V100 PCIe and SXM2 runs. That count includes
warmups, repeats and the screening run. The largest error used 81.20%
of the elementwise tolerance. Checks covered 3,240 stress calls, 848
terrain and cluster inputs, five comparisons to the NumPy reference,
all 48 packed tail lengths, changing coordinates, wrapping, retries,
reduced OpenMP teams and views retained across later calls.

I replaced the graph instantiation call with a memory error in one
build and the host registration call in another. Each passed another
129 calls, including graph cycling and worker lifetime checks.

## v18 experiments

### Three-workload checkpoint

I ran the same generated cases on one 150 W V100 PCIe ×16, with four
vCPUs and 8 GiB. Each run warmed all three workloads, then rotated the
solvers across 12 rounds and three seeds. I reversed the initial order
for the second run. Each entry is the median of 24 three-call totals.

| Synthetic suite | v17 | v18 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 12.9154 ms | 11.8438 ms | 8.30% | 23/24 |
| Irregular | 15.1110 ms | 14.0387 ms | 7.10% | 21/24 |
| Earlier Primary | 10.6057 ms | 9.7330 ms | 8.23% | 20/24 |

The two Broad runs measured 11.8670 and 11.8305 ms. Sixteen rounds
finished below 12 ms. On PCIe ×4 the first Broad run went from
17.1625 to 16.9961 ms and the second from 16.9221 to 16.9434 ms.
The organizer scores a separate private suite.

In separate Python processes with Slurm placement on ×16, each solver
ran one warmup and three fresh trials per workload. The median of six
Broad process medians fell from 12.2235 to 11.9302 ms. The large field
alone rose from 5.037 to 5.156 ms, while the wide attention call fell
from 3.682 to 3.385 ms. Timings depend on placement and solver order.

### Repeated features

New tests exposed a weakness in v17. Repeated keys can make rounding
errors in the light weights accumulate in the same direction. The
CPU sample missed clusters in 29 of 400 terrain cases and 31 of 448
cases varying the group size, number of groups and noise. A separate
NumPy comparison reproduced four failures on five selected inputs.

While expanding features, v18 sums columns 32 apart and collects
the signs with a warp ballot. It counts two 14-bit subsets of those
signs across all rows. A bucket reaching 16 rows triggers a full
retry from the original arrays. Exact repeats share both signatures.
The test is a heuristic for near repeats. Unrelated rows can collide
and trigger an expensive retry. The two histograms share storage with
the second partial result, adding a clear and two atomic adds per row.

### Verification

The v18 build passed all four public cases and 8,273 full solver calls
including warmups and repeats. The peak error used 69.60% of the
elementwise tolerance. All 848 terrain and cluster cases passed, as did
the five independent NumPy comparisons. Tests covered odd widths,
partial transfers, changing inputs, dense sites, cancellation, periodic
boundaries, graph reuse and retained output views. Simulating graph
allocation and staging registration failures added 129 passing calls
per build, including reduced OpenMP teams.

### Transfers and Tensor Cores

- Two workers convert 256 feature rows at a time into four cached
  slots, prefetching two input cache lines 96 doubles ahead. The
  smaller working set adds DMA calls and event waits. Performance
  depends on the CPU and memory placement. Up to four FP64 projections
  start as their inputs arrive.
- Feature and grid uploads reuse the same four events on one stream.
  Their host regions are disjoint. The caller releases a slot after
  the preceding copy completes and signals both queues on exit.
  A single-thread team uses linear storage and larger feature slices.
- The prefetched Tensor Core loop alternates two shared key tiles.
  One barrier per tile suffices because the next write targets the
  other buffer. With eight warps and 128 features, half the leading
  query vectors move to registers to keep shared storage within 48 KiB.
  In a profile the wide kernel used 245 registers per thread, up from
  235. Its time fell from 1.397 to 1.351 ms. The 96-wide panel rose
  from 1.651 to 1.671 ms.

## v17 experiments

### Three-workload checkpoint

I repeated the v16 synthetic suites below on the same V100 PCIe ×16
with four vCPUs and 8 GiB. Each run warmed all three workloads and
rotated solvers across 12 rounds with three seeds. I reversed the
initial order for the second run. Each entry is the median of 24
three-call totals including transfers and synchronization.

| Synthetic suite | v16 | v17 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 14.4786 ms | 12.9541 ms | 10.53% | 23/24 |
| Irregular | 15.8429 ms | 14.8418 ms | 6.32% | 22/24 |
| Earlier Primary | 11.2417 ms | 10.2932 ms | 8.44% | 20/24 |

The Broad medians were 12.7760 and 13.0256 ms. Thirteen rounds took
under 13 ms. These measurements compare implementations on generated
inputs. Only the organizers can score the private suite.

### Verification

The submitted build passed all four public cases and 7,042 checked
solver calls on V100, including warmups and repeats. The largest
elementwise error used 69.60% of the allowed tolerance. The runs
covered dense deposits, cancellation, outliers, retained NumPy views,
graph replay and eviction, and retries with one to three OpenMP workers.
Two builds with simulated graph allocation or staging registration
failures passed another 258 calls through the fallback paths.

### Implementation and trade-offs

- Two CPU workers convert features and grid cells while the calling
  thread submits work. The streamed path uploads up to eight row
  slices, starting an FP64 projection after each pair. The extra
  events and cuBLAS calls allow overlap with the next upload. A
  smaller OpenMP team can also run the pipeline.
- On Linux with two allowed memory nodes and the default policy, a
  private staging allocation can prefer the other memory controller
  to spread traffic. Registration and first touch add setup time.
  With an explicit policy or failed placement, CUDA supplies pinned
  storage. On fast links with direct output, four 65,536-cell upload
  slots limit the active CPU working set to 768 KiB. Each additional
  handshake prevents the CPU from overwriting an unfinished upload.
- Within each group of 64 keys, a warp ranks squared norms and breaks
  ties by original index. Visiting the largest keys early tightens
  the running score cutoff and reduces FP64 work. Sorting costs an
  extra pass over norms and changes which contributions are rounded.
  Query order and deposit coordinates stay paired. Every key contributes.
- A new shared-memory layout reduces bank conflicts. For wide panels
  with more than a wave of 128-query blocks on 80 V100 SMs, each
  block takes a consecutive range of 32-key tiles. A query split
  between blocks needs an extra partial vector and a reduction.
  Narrower panels can use fewer warps to improve occupancy.
- The refinement margin grows for lower score variance and larger
  particle counts. This costs more FP64 products on some irregular
  inputs. It protects cells where a deposit and a negative background
  nearly cancel. The guards are empirical. The full retry remains
  available for range violations and inconsistent row statistics.
- In the FP64 fallback a rare high-norm key can make a global error
  estimate too pessimistic. The solver stores squared key norms and
  tests their softmax-weighted mean. If the estimated error of score j
  is at most `slope * norm(P[j])`, the first-order error of the
  weighted numerator scales with `slope * E[norm(P[j])²]`. A margin
  covers normalization and pooling, with a separate cap on the largest
  score perturbation. An inconclusive estimate keeps scalar refinement.
- The diffusion kernel limits register use to allow four resident
  blocks. Five bands on longer sweeps start downloads earlier at the
  cost of repeated halo work. The eight-step update and the spatial
  overlap bound are described in the v16 section.

## v16 experiments

### Matched three-workload timings

Each round adds the wall times of three complete calls to `solve`. Each
table entry is the median of those sums. Jobs 4342, 4346 and 4351 used
one 150 W V100 PCIe ×16, CPUs 0, 4, 1, 5 and 8 GiB of host memory.
These are synthetic suites. Only the organizers run the private suite.

| Suite | Paired rounds | v15 | v16 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Broad | 24 | 27.5988 ms | 13.8196 ms | 49.93% |
| Irregular | 24 | 30.0189 ms | 15.4777 ms | 48.44% |
| Earlier Primary | 24 | 14.5120 ms | 10.8219 ms | 25.43% |
| Broad, fresh seeds | 3 | 27.5561 ms | 13.9978 ms | 49.20% |
| New shapes, fresh seeds | 3 | 28.9814 ms | 13.5211 ms | 53.35% |

The broad suite uses 10,240 particles × 128 features on a 512 × 512
grid for 10 steps, 1,024 × 32 on 2,048 × 2,048 for 160 steps, and
8,192 × 64 on 1,511 × 1,523 for 80 steps with repeated deposits.
Time increments are 0.05, 0.05 and 0.08. Irregular cases vary all
three shapes, including a 12,179 × 96 particle matrix. The last row
uses new inputs with 116, 48 and 70 features.

Each 12-round job warmed up, cycled three distinct seeds and varied
solver order. The initial order reversed between jobs and the number
of other variants changed. The two broad medians were **13.7238** and
**14.4723 ms**. v16 beat v15 in all 24 pairs and took under 14 ms in
14 of them. In job 4351 each timed round used a new seed after a
separate warmup. Its broad per-workload medians fell from 10.0227,
10.1770 and 7.3564 ms to 3.8625, 5.8835 and 4.2518 ms. The total
comes from matched rounds so it can differ from their sum.

### Correctness and repeatability

The timed build (`savemix`) and the clean build (`v16`) have identical
SHA-256 digests for all seven build inputs. Job 4356 built from a
clean directory and passed the four public cases. The largest public
absolute and relative diagnostics were 1.89e-6 and 5.81e-3. Each
element must satisfy `abs(error) <= 1e-6 + 1e-5 * abs(reference)`.

All **5,321** recorded v16 solves passed. The largest fraction of the
tolerance used by either output was **69.60%**. The count includes
warmups and repetitions. It covers the following runs.

| Jobs | Calls | Coverage |
| --- | ---: | --- |
| 4341, 4342, 4346, 4351 | 258 | Profiles, matched timings and fresh inputs |
| 4344 | 784 | Seeds, large deposits, mixed scales and long trajectories |
| 4345 | 558 | Cancellation, isolated sites, repeated keys and negative pockets |
| 4348 | 415 | Quantization, feature range and precision boundaries |
| 4350 | 3,240 | Earlier stress suites, adversarial inputs and unseen shapes |
| 4353 | 66 | Dispatch thresholds, changed inputs, graph replay and eviction |

The timing harness regenerated inputs, checked input hashes and
compared both outputs with an independent FP64 NumPy implementation.
For larger stress sweeps I used a full-precision GPU solver and
cross-checked it on seven cases against NumPy. I also checked retained
views, empty inputs and 66 extra calls with graph instantiation forced
to return an allocation error. Correctness jobs used PCIe and SXM2
cards. CPU placement, thread counts in child processes and link widths
can affect timings. The cluster lacked `compute-sanitizer`, so the
evidence for the memory paths comes from complete calls, including
unaligned dimensions and output lifetime checks.

### Attention decisions

- v15 materialized weights, reconstructed scores from eight Tensor Core
  products and pooled in FP64. For eligible distributions v16 pools the
  light contributions during the score pass and saves one bit per pair
  for FP64 refinement. A bitmap and a second pass cost memory and
  gather work. They avoid writing and rereading the full weight matrix.
  Both passes include every real key exactly once in the final sum.
- For a component x, take h = half(x), r = x − h and a = 1/8. Encode
  (h, half(a x + r/a)). Before rounding the second components the two
  products sum to (1 + a²)xy + (1 + a⁻²)rₓrᵧ. Scaling the query by
  log₂(e)/(1 + a²) cancels the leading factor. The remaining half
  rounding and FP32 accumulation are approximate. Two products reduced
  one wide score kernel from 1.615 to 1.496 ms against three products,
  while peak tolerance use on Broad rose from 19.32% to 48.30%.
  Single-product and more aggressive weight variants lost accuracy.
  A second value product increased register pressure or error in this
  screen, so the light tail uses FP16 operands and FP32 sums.
- AVX2 packs features in signed units of 2⁻²⁸ across up to six slices.
  This halves transfer volume relative to doubles at the cost of CPU
  work and rounding up to 2⁻²⁹ within range. The fixed-point version
  improved precision over FP32 uploads at equal size. An out-of-range
  value or conversion sentinel triggers a retry. The FP64 projection
  and selected dot products use these quantized inputs.
- Four warps share a 32-key tile. Saving query residuals in registers
  and prefetching keys reduced a wide kernel from 1.85 to 1.62 ms.
  For 96-column panels beyond two waves of blocks this increased time
  from 2.52 to 3.78 ms, so that path loads residuals on demand.
  A single shared tile saves space at the cost of a barrier. Interleaved
  masks, vector loads and groups of 8 or 16 lanes improve the gather
  at the cost of layout-specific code and zero padding. Rows with a weak
  peak or more than 4,096 marked pairs evaluate every key in FP64.
- Sampling 128 key pairs and 256 groups of grid cells limits CPU work
  but can miss atypical distributions. GPU checks include row norms,
  score peaks, refined mass, energy range and the mean of a 5 × 6
  neighborhood around every deposit. I added the local checks after
  an earlier candidate failed 9 of 280 negative-pocket cases and 49 of
  84 isolated-site cases. Unfavorable inputs pay for additional work
  or a full retry. The guards are empirical and cannot certify every
  possible input.
- The cutoff follows the running peak with a spread estimate to avoid
  overfilling the first tile. A gap of 11.55 in log₂ units spends more
  precision on intermediate weights than faster, less accurate settings.
  A gap of 9.95 saves work only after checking that at most 16 sites each
  receive at least 64 particles, with time increment at least 0.02 and
  total time at least 3. Exact site counting costs a host pass for
  concentrated inputs. Short horizons and coherent keys keep the more
  conservative paths. Raising the gap to 13.5 for all cases was slower.
- Fusing the energy calculation and deposit saves a temporary matrix
  and a launch. FP64 atomic ordering may vary between runs. The full
  retry recomputes from the original arrays, so an invalid fast result
  can cost two evaluations.

### Diffusion and transfer decisions

- Raising the total-time cutoff alone moved an early broad median from
  27.64 to 25.69 ms. The larger improvement came from advancing eight
  steps per 128 × 64 tile in registers, keeping 112 × 48 useful cells.
  Tiles repeat halo work and consume more registers. FP32 state and
  approximate sine, exponential and reciprocal operations save arithmetic
  and memory traffic at the cost of rounding. Higher-precision tiles and
  rational reaction fits cost more in the measured configurations.
  The sweep is limited to 48–192 steps with total time at most 12,
  time increment from 1/64 through 1/4, width at least 128, height at
  least five times the step count and at least 131,072 cells. Larger
  deposits than 2²⁰ trigger a full retry.
- Rounding the working pitch to four cells costs up to three spare
  cells per row. It enabled vector accesses and reduced an irregular
  kernel from 5.07 to 4.20 ms. An early build faulted on a misaligned
  scratch base. The final allocation pads the base as well. Graph
  replay reuses only the launch plan, with the storage and eviction
  costs described in the v15 section.
- A 24-row overlap reduces redundant computation at the expense of a
  small truncation error bounded below. Four bands work well on fast
  links. Six bands and a smaller initial upload hide more transfer
  time on slow links, at the cost of more launches. Shorter bands,
  alternate traversal orders and starting the projection or attention
  before the full particle upload gave small or inconsistent gains.
- Direct FP64 downloads into pinned outputs avoid CPU expansion on fast
  links. Slower links can benefit from packed output despite conversion
  cost and quantization. Registered raw inputs, extra CPU producers,
  cached stores, manual prefetch, write-combined staging and alternative
  output formats gave little benefit or regressed on one link. In job
  4270, three earlier transfer variants with the same broad grids,
  eight particles, four features and one update still took 9.37–9.79 ms.
  The control includes packing, computation, transfers and synchronization.
  It measures those implementations on these synthetic grids.

### Influence of the 24-row overlap

In exact arithmetic the update is monotone for the supported time
increments. Its central derivative is at most 1 − 0.75 dt, since the
reaction derivative is at most 0.05. Each neighbor contributes 0.2 dt.
After summing horizontal directions, the influence in the vertical
direction is bounded by a symmetric walk with unnormalized weights
0.2 dt, 1 − 0.35 dt and 0.2 dt. The total weight is 1 + 0.05 dt.
A path from a kept cell must travel at least 25 rows to use any value
outside the overlap. This also covers edge replication at each group
of eight steps, by stopping at the first exit.

The initial values lie between −2 and 2²⁰ + 2. These constants bound
later values by monotonicity and the direction of the reaction at
both extremes. Reflection for the normalized symmetric walk, a
two-sided exponential tail bound and `1 + x <= exp(x)` give an
absolute contribution from paths reaching either edge of at most

```text
4 × (2²⁰ + 4) × exp(12 × (0.05 + 0.4 × (cosh(t) − 1)) − 25 t)
    <= 2.053 × 10⁻¹⁰    for t = asinh(25 / 4.8).
```

This bounds the spatial truncation alone. The accuracy checks also
measure floating-point, quantization and attention errors.

## v15 experiments

The [v13 input estimate](#what-changed-in-v13) helps when the solver would
otherwise compute attention twice. It scans 128 sample rows, then checks
the entire particle matrix only for low estimates. That extra read helps
when the sample is unrepresentative. Correlated inputs can still cause
the estimate to select a slower kernel. The FP64 and Tensor Core paths
each apply their own numerical checks.

On eligible long bands, the solver records the interior four-step
kernels, leaving input copies, deposits, the final group of one to four
updates and output transfers outside the graph. The key includes both
device addresses, the band's start and height, width, step count and
time increment. Workspace growth clears all graphs. Each calling thread
keeps up to 30, evicting the oldest first. Repeated shapes save launches
at the cost of graph setup and storage. If instantiation runs out of
memory the solver launches the same kernels directly.

### Matched V100 PCIe results

Jobs 4060 and 4063 ran on the same 150 W V100 PCIe ×16 with CPUs
0, 4, 1, 5 and 8 GiB of host memory. I rotated solver order within each
job and reversed the starting order between jobs. Input hashes matched.
Each [general suite](#matched-measurements) sums three complete calls
to `solve` per round, including transfers and synchronization. Each
scaled case times one call. The rounds cycle three seeds after warmup.
The table compares medians across both runs. A win means a shorter
wall time on the same input.

| Workload | v12 ms | v15 ms | Time change | v15 wins |
| --- | ---: | ---: | ---: | ---: |
| Primary | 14.8483 | 14.8406 | −0.05% | 32/64 |
| Larger | 17.9131 | 17.9458 | +0.18% | 34/64 |
| Primary, new seeds | 14.7895 | 14.7466 | −0.29% | 33/64 |
| Larger, new seeds | 17.8482 | 17.7661 | −0.46% | 33/64 |
| Irregular dimensions | 13.3567 | 13.3519 | −0.04% | 34/64 |
| 1024 × 64, P × 0.8 | 1.5838 | 0.7364 | −53.51% | 24/24 |
| 6144 × 64, P × 0.8 | 10.2290 | 3.8593 | −62.27% | 24/24 |
| 8192 × 96, P × 0.7 | 13.4689 | 7.1464 | −46.94% | 24/24 |

The last three distributions deliberately provoke retries. Their
frequency in the private suite is unknown. General workloads showed
small changes relative to run-to-run variation. For example, the
100-step diffusion call took 1.22% less time, while the irregular
83-step diffusion call took 0.95% more. On PCIe ×4 (4062), all five
general medians improved by 0.10–1.17% across 32 pairs per suite.

### Public results and verification

I rebuilt both solvers and alternated eight fresh evaluator processes
per version on each PCIe card. Each process ran one warmup and five
timed trials. All four public cases passed. The ×16 scores ranged from
0.68 to 0.94 ms for v12 and 0.70 to 1.01 ms for v15.

| Public benchmark, four CPUs | v12 median ms | v15 median ms |
| --- | ---: | ---: |
| PCIe ×16 (4070) | 0.850 | 0.800 |
| PCIe ×4 (4069) | 1.115 | 1.100 |

The earlier ×16 public subprocesses inherited a single OpenMP CPU
place and gave medians of 0.820 and 0.835 ms respectively. The main
paired harness ran with all four CPU places. Jobs 4069 and 4070 also
regenerated and checked the input hashes for the five suites.

- On PCIe ×4 (4058), v15 passed 2,580 stress solves and another 660
  calls across 132 conditions, including warmups and repeats. The peak
  error used 38.38% of the per-element tolerance in that run. All 11
  retained views and both empty inputs passed.
- All 540 calls per version passed in each of 4060, 4062 and 4063.
  The maximum tolerance usage across these jobs was 38.49%.
- On SXM2 (4059), 24 calls varied inputs, shapes, time increments and
  step counts, including partial final groups and FP64 retries. Five
  retained views stayed intact. The clean public build scored 0.93 ms.
  A build forcing a graph instantiation allocation failure (4061)
  also passed the 24 calls, retained views and public suite.
- Job 4071 used a fixed workspace and 12 distinct time increments.
  At least four bands per increment exceeded the 30-entry cache.
  All 16 calls passed, including revisits to the first and last
  increments with new input data. The first output stayed intact.

### Candidate comparisons

I tested the ideas from the [first-place implementation](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/522523f78bbb067875fe9d679ce1034fe00996ce/submissions/nooobkevin)
against our own solver. The following measurements concern experimental
builds. All percentages compare medians within a job.

- Graph replay alone reduced Primary time by 1.26% on PCIe ×4 (4044)
  and 0.25% on ×16 (4046). Allocating a spare pinned grid saved 0.20%
  on warmed Primary at the cost of extra locked host memory. Its ×16
  warmup took 265 ms versus 60 ms for v12. The spare variant ran first,
  so that comparison includes CUDA startup. I kept on-demand allocation.
- Two rational fits to the reaction term passed 2,580 cases each
  (4045). Adding the shorter fit to the selector and graphs improved
  Primary by 0.23% versus v12 but slowed Larger by 0.40% (4056).
  Changes to band sizing also gave mixed results. I kept v12's
  reaction calculation and bandwidth-based band selection.
- I tried dropping one or two of the eight Tensor Core products and
  charging the omitted terms against the row error estimate. The
  stricter checks made the two variants 53% and 104% slower on Primary
  (4053, SXM2). Grouping adjacent rows in registers and packing cold
  intermediate cells also cost 0.77–1.35% in that screening run.
  The solver retains FP64 pooling, deposits and cell centers. The
  [earlier precision experiments](#v14-experiments) explain the
  cancellation and drift risks of reducing precision further.

## v14 experiments

I compared 20 variants with the same v12 library used in job 3820.
The target was a repeatable 3–5% reduction on Primary, with both outputs
within tolerance and no material regression on other suites. Timing used
one V100 PCIe 32 GB at Gen3 ×16, bus `0b`, 150 W, with four Threadripper
1950X cores (Linux 0, 4, 1, 5), NUMA 0 and 8 GiB of host memory.

Each comparison used 32 paired rounds after a separate warmup. I rotated
the order and cycled three input sets, summing three full Python calls
per round before taking the median. This includes allocation, host work,
copies, kernels, repairs, retries and synchronization. All 60 four-array
input hashes matched job 3820 across the five [synthetic suites](#matched-measurements),
including warmups. Each percentage compares medians within one job.
Negative values mean less time.

### Precision and performance

The table shows selected variants. The last column counts failed case
labels once across the stress groups run for each variant. Repeat timings,
public evaluations and profiling are separate.

| Job | Variant | v12 Primary ms | Variant ms | Time change | Wins | Failed / tested |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3919 | FP32 subtotals of 16 keys | 14.5198 | 13.2271 | −8.90% | 32/32 | 172 / 2,580 |
| 3923 | One 8-key subtotal at a time | 14.3969 | 13.3506 | −7.27% | 32/32 | 243 / 2,580 |
| 3923 | One 4-key subtotal at a time | 14.3969 | 13.6196 | −5.40% | 32/32 | 134 / 2,580 |
| 3955 | Sampled similarity check, 8 keys | 14.4215 | 13.6976 | −5.02% | 31/32 | 227 / 2,580 |
| 3930 | 32 × 64 patch, five updates | 14.4251 | 14.6229 | +1.37% | 8/32 | 0 / 1,328 |
| 3930 | Warp shuffle, four updates | 14.4251 | 14.7593 | +2.32% | 5/32 | 0 / 1,328 |
| 3943 | FP32 local sum of squared weights | 14.4954 | 14.4026 | −0.64% | 21/32 | 0 / 2,220 |

The original 1,328 stress cases included `coherent-29` and `coherent-53`.
I added 382 deposit and threshold cases, 510 alignment and score cases,
and 360 cases varying the angle between adjacent feature rows. I ran
all four groups for pooling, the first three for score changes and the
original group for stencil changes. These deliberately difficult inputs
measure failure modes. Their frequencies depend on the test design.

### Why short FP32 subtotals failed

Each subtotal uses FP32 operands and fused multiply-adds, then contributes
to an FP64 total. Keeping one subtotal live reduced register spills. The
four-key version passed all 1,328 original cases, then failed 12 alignment
cases and 122 angle cases. Two legal one-step inputs illustrate how a
small energy error can exceed the grid tolerance after diffusion.

- **One deposit cell.** In `aligned-5.0-128-1-256-1.97`, all 1,024 particles
  write to the same cell. Its neighbor ends near zero. Against the scalar
  reference, the four-key energy used 9.72% of its tolerance and the grid
  used 191.50% in all three runs. The v12 and guarded results used at most
  7.60% on this input (job 3941).
- **Distinct cells.** In `angled-5.0-128-4-0-1`, four neighbors contribute
  to a near-zero cell. All 1,024 coordinates are distinct. Adjacent feature
  pairs have cosine similarity near 0.613, below the 0.7 cutoff. The
  four-key variant still used 116.00% of the grid tolerance. I bounded the
  error using the recorded GPU comparison and a separate scalar replay
  of the same input. The two four-key similarity checks each failed 25 of
  the 120 angle cases with entirely distinct coordinates.

### Guarded pooling

The conservative versions track deposit concentration and limit mixed
precision to eligible inputs with at most eight writes per hash bucket.
For diffusion they also require an initial field minimum of at least
−0.05 and `steps × dt ≤ 1.5`. A row check allows for operand conversion,
subtotal rounding, packed weights and propagation. These checks can
require an extra scan of the grid or send work back to FP64.

| Job | v12 Primary ms | Guarded 4-key ms | Change | Guarded 8-key ms | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3923 | 14.3969 | 14.4217 | +0.17% | 14.4463 | +0.34% |
| 3970 | 14.4806 | 14.4970 | +0.11% | 14.5015 | +0.14% |
| 3983 | 14.5996 | 14.6066 | +0.05% | 14.5478 | −0.36% |

Across 96 Primary pairs, the four-key guard won 44 and the eight-key
guard won 49. Each guard passed 4,230 recorded solves including warmups,
repeats and 660 calls across 132 additional conditions. Peak tolerance
usage was 38.38%. Both passed all four public cases in eight fresh
processes each. Slurm marked jobs 3970 and 3983 failed when profiler
startup failed **after** timing and public checks completed. Job 3988
captured the trace separately.

For a separate single-solve experiment I replaced the attention input's
grid with its absolute value and recomputed the reference. The eight-key
guard saved 9.13–9.30% and won 95/96 pairs. Keeping v12's pooling kernel
gives up this gain on nonnegative fields and avoids maintaining two
pooling kernels.

### GPU profile

Job 3988 recorded 39 post-warmup ranges. These are kernel times from
three inputs per configuration. The paired wall times above determine
the version choice.

- **Pooling.** On the attention input, `pool_values` fell from 2.4103 ms
  in v12 to 1.8776 and 1.6000 ms with four- and eight-key subtotals.
  The conservative four-key version chose FP64 on all three ordinary
  inputs and took 2.4114 ms.
- **Diffusion.** The five-step patch cut main launches from 184 to 152.
  Registers allocated per block doubled from 12,288 to 24,576. CUDA's
  occupancy model gave a ceiling of 50%, down from 62.5% (jobs 3990
  and 3991). Patch and tail kernels together rose from 4.1318 to 4.4582 ms.
- **Scores.** FP32 cross-term reconstruction triggered a full retry on
  all three traced inputs. The squared-weight change was 0.06% slower
  on new Primary seeds and 1.62% slower on Larger.

### Replaying the evidence

Open `LegacyFlow-review.html` in the separate human-review bundle.
The v14 tab filters results by workload and stress-test outcome. Export
the selected rows as CSV to compare job IDs with the underlying logs.
From `records/LegacyFlow-v14-trials/`
run `shasum -a 256 -c files.sha256` and `python3 -B audit.py` with NumPy.
The audit recomputes the timing and error tables from 74,806 logged calls
across all builds, including failed candidates, warmups and repetitions.
The experiment README gives the Slurm commands and scalar replay.
Input regeneration matched on x86-64 with NumPy 2.5.5. The first
warmup hash differed on arm64 with NumPy 2.5.1.

## What changed in v13

The v13 candidate reduced time by 47–63% on three inputs chosen to
provoke full retries. On five general suites its change ranged from
−0.30% to +1.12%. The extra selection logic also cost up to 15.80%
on fields outside the compact transfer range.

The baseline is v12 at `24cc6fa`. The experimental build labelled
`verified` in the measurements adds one decision before the Tensor Core
path. It samples 128 rows of the particle matrix P. For roughly isotropic,
zero-mean features of variance v, it estimates pooled energy as
`v³ × ||M||²_F / D`, where D is the feature count and M is the metric.
An estimate below 5 prompts a full pass over P to account for the mean
vector and centered variance. If the estimate stays low, the solver
selects the existing FP64 attention path directly. Both versions use
the same diffusion and transfer code.

The threshold gives some room above v12's repair floor of 4. The estimate
can save an expensive retry, at the cost of extra reads and sensitivity
to the feature distribution. Both paths keep their own accuracy checks.
The [current kernel](kernel.cu) uses this selector in v15.

## Matched measurements

Job 3820 used a Threadripper 1950X on four physical cores (Linux
0, 4, 1, 5), NUMA node 0 and one V100 PCIe 32 GB at Gen3 ×16, bus
`0b`, 150 W. The host allocation was 8 GiB. I rotated execution order
on matched inputs. Each wall time covers the Python call, host work,
copies, kernels, repairs, retries and synchronization.

| Workload | v12 ms | v13 ms | Time change | v13 wins |
| --- | ---: | ---: | ---: | ---: |
| Public benchmark | 0.8200 | 0.8200 | 0.00% | 1/4 |
| Primary | 14.5200 | 14.5388 | +0.13% | 7/16 |
| Larger | 17.4706 | 17.4777 | +0.04% | 8/16 |
| Primary, new seeds | 14.4438 | 14.5501 | +0.74% | 6/16 |
| Larger, new seeds | 17.5028 | 17.4497 | −0.30% | 9/16 |
| Irregular dimensions | 13.0139 | 13.1602 | +1.12% | 6/16 |
| 1024 × 64, P × 0.8 | 1.5302 | 0.6067 | −60.35% | 12/12 |
| 6144 × 64, P × 0.8 | 10.1230 | 3.7909 | −62.55% | 12/12 |
| 8192 × 96, P × 0.7 | 13.5414 | 7.1591 | −47.13% | 12/12 |

Time change is `100 × (median(v13) / median(v12) − 1)`. A negative value
means less time. A win requires a strictly shorter paired time. The public
row compares four process scores, each the median of five trials rounded
by the evaluator. The scaled rows each use three input seeds four times.

For the five synthetic suites I added three complete solves within each
round, then took the median across 16 rounds. Each suite cycles three
input sets after a separate warmup. Repetition measures runtime variation.
The first three Primary rounds gave 14.4335 ms for v12 and 14.8630 ms for
v13 (+2.98%). With the new seeds, the first three gave 14.6963 and
14.4772 ms (−1.49%). A short run can change the direction of the comparison.

| Suite | Attention | Diffusion | Repeated writes |
| --- | --- | --- | --- |
| Primary | 8192 × 96, 512², 12 steps | 512 × 32, 2048², 96 | 6144 × 64, 1024², 48 |
| Larger | 8192 × 128, 512², 12 | 512 × 32, 2048², 100 | 16384 × 16, 1024², 48 |
| Irregular | 7333 × 89, 411 × 481, 17 | 769 × 31, 1931 × 1999, 83 | 10241 × 15, 991 × 1003, 59 |

Each cell lists particles × features, grid size and step count.

## Where the selector helps and hurts

I took the median of four pairs per condition. These cases also informed
the design, so the last pass measures regressions on known inputs.

| Conditions | v13 faster | Over 10% faster | Over 10% slower | Largest slowdown |
| --- | ---: | ---: | ---: | ---: |
| 36 scale and shape combinations | 34 | 18 | 0 | 1.43% |
| 12 deliberately skewed distributions | 8 | 6 | 0 | 4.77% |
| 84 controlled repair cases | 64 | 59 | 4 | 15.80% |

With 4107 particles and 87 features, sampling alone cost 27.53% when
the sampled rows were unusually small and 28.70% with a shared feature
offset. Checking the full matrix reduced those penalties to 4.77% and
4.09%. All four large repair-case slowdowns involved a grid cell at
−2.25, which forces a retry after attention. Checking the grid earlier
reduced the worst slowdown in that group to 4.51%. This extra step
reduced overlap between packing and GPU work. On the skewed inputs,
the worst slowdown rose to 15.82%.

## Accuracy

The evaluator requires finite FP64 grid and energy arrays. For each
element the error budget is `1e-6 + 1e-5 × abs(reference)`. Reported
usage is the largest absolute error divided by its own element's budget,
taken over both arrays. A value of 100% is the limit. The large
comparisons used independent FP64 NumPy calculations, grouping repeated
rows or exploiting periodicity where applicable. The scalar reference
also checked the cancellation case described below.

- Job 3819 used the ×4 PCIe card for correctness. Both versions passed
  1,328 stress solves, 11 retained-view checks and two empty cases each.
  The peak among the 1,328 was 38.38% for each version. The cases include
  256 concentrated deposits and 40 long trajectories. The 512-step
  probes extend beyond the 30-step limit for student counterexamples.
- Job 3820 checked 960 solves per version on ×16, including warmups
  and repeats. Peak usage was 10.68%. Each of the four fresh evaluator
  processes per version also passed all four public cases.

## Earlier V100 experiments

Job 3783 measured each change separately against a v12 Primary median
of 14.6468 ms over 20 pairs on PCIe ×16. The percentages use that
job's baseline. Additional stress runs checked the faster variants.

| Experiment | Primary time change | Reason to keep the v12 path |
| --- | ---: | --- |
| Store FP32 fields between diffusion passes | −1.406% | 26 of 40 long trajectories exceeded tolerance at 512 steps. |
| Accumulate 16 keys at a time in FP32 | −8.595% | Two legal counterexamples failed after concentrated deposits. |
| Compile with `-ftz=true` | +0.661% | Primary and Larger both slowed on new seeds. |
| Return the first 25%, 50% or 75% of bands in 24 bits | +2.498% to +8.990% | Packing and decoding added work on the fast link. |
| Expand patches from 32 × 32 to 64 × 64 | +7.405% | More cells per patch produced output, but diffusion took 17.57% longer. |

In `coherent-53`, 1,024 particles deposit into one cell. Rounding
accumulates before diffusion nearly cancels the adjacent cell. The
original scalar reference confirmed 106.89% usage for FP32 subtotals.
Both v12 and the v13 candidate used 17.34% on this case. Protecting
large weights in FP64 fixed the subtotal experiment but increased
Primary time by 41% or 121%, depending on the threshold.

Extending the repair limit can avoid a full solve on small matrices.
For 16,384 particles, 64 features and 8,192 sensitive rows, a blanket
50% limit increased time from 36.974 to 81.971 ms. v12 retains 12.5%.

## Public timing variability

The [public runs](README.md#earlier-v12-public-results) used the same v12 sources
in separately compiled libraries. Job 3716 measured one five-trial
median of 1.38 ms. Job 3766 took the median of ten such scores, giving
0.82 ms. Job 3820 repeated the latter result across four processes.

The evaluator retains previous outputs. Reproducing that lifetime in
job 3790 showed about 1.87 ms of pinned allocation in each of the first
two timed calls. The next three calls reused buffers and took about
0.69 ms each. This explains why one more slow sample can move the
median. Job 3716 lacks an allocation trace for the fifth trial.
Registering pre-touched host memory lowered the cost of allocating
42 MiB from 34.95 to 8.43 ms in a controlled comparison. That build
also changed repair and early grid checks. Its advantage shrank once
buffers were reusable.

## v12 implementation details

- **Particle energy** starts with an FP64 projection, reducing the work
  from `O(N²D²)` to `O(ND² + N²D)`. For moderately scaled inputs
  with 768–65,536 particles and 44–128 features, I split queries and keys
  into three FP16 parts per value. A 32 × 64 tile uses eight Tensor
  Core products, reconstructs the scores in FP64 and computes row
  weights and sums. I mask padded keys before any reduction. The
  value product and normalization use FP64. For panels of 48, 64, 80
  or 96 columns I can store positive weights with seven exponent bits
  and 25 fraction bits, then decode them in a split FP64 product.
  I use 128 threads per block for the two narrower panels and 256 for
  the others. With 64 columns I switch to cuBLAS above 120 blocks of
  64 padded queries. I estimate the effect of packing error on each
  energy and check magnitude, concentration and effective key count.
  I recompute sensitive rows in FP64 before depositing them. Up to
  32 blocks share the keys of each such row. If more than one eighth
  of the padded rows need correction, or a range check fails, I repeat
  the solve in FP64. Poorly conditioned rows can also require competing
  scores in the original scalar order.
- **Other widths** use FP64 dot products. A warp or a group of warps
  can keep narrow features and partial sums on chip. For groups of
  narrow queries each lane owns one row and shares keys in blocks
  of 32. Larger products use bounded tiles. The grouped and Tensor
  Core paths evaluate the exponential with range reduction and an
  FP64 polynomial.
- **Deposits** use FP64 atomic adds for repeated coordinates. With zero
  steps or zero time increment I add energies to a grid copy on the CPU.
- **Diffusion** advances up to four steps per patch. Alternating buffers
  carry boundary rows into the next band. I keep centers in FP64 and
  evaluate the compact path's reaction in FP32 up to magnitude four.
  For magnitudes above four and up to 65,536, shared-memory updates
  reduce the sine argument modulo 2π in FP64 and evaluate the sine
  and tanh tail in FP32. This can apply to long trajectories and to
  steps after the first in the final group. For short trajectories I can
  exchange neighbors and compute increments in FP32 inside cold patches.
  For long bands I load a 32 × 32 patch once for four updates and
  write its central 24 × 24 cells. I choose up to ten bands based
  on grid size and measured download speed, aligning cuts to 24 rows.
- **Transfers** use three CUDA streams. Below 2,048 particles I upload
  all feature rows at once and zero any padding on the GPU. For larger
  Tensor Core products I split uploads near 1/4, 7/16 and 11/16 of
  the rows, score earlier tiles while later ones upload and send
  coordinates after the features. I return energy during diffusion.
  On large grids two workers publish packed stripes while the caller
  submits copies and stencil kernels. Bounded fields use FP32 or a
  24-bit representation.
  The measured download rate determines how many bands can return
  directly to a pinned FP64 output. A range failure triggers a
  full-precision retry. The solver keeps up to three released output
  buffers to reuse across grid sizes. It caps pinned outputs at 256 MiB
  and can release idle buffers before retrying a failed allocation.
  Each call reads its inputs and synchronizes before returning.

The [public run command](README.md#reproduce-the-public-run) uses the
same entry point as the evaluator. The review archive includes the
experimental variants and their timing harnesses.
