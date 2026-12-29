# Evaluation report

20 paired final seeds: 3000 to 3019. The unit of analysis is the run: one seed under one condition. Cells show the mean over seeds, its 95% percentile bootstrap interval and the number of seeds. An asterisk after an interval, here or in a paired difference, means that it shows no variation between seeds, which is not certainty. The same holds for differences that are identical in all seeds. n/a means the metric is not defined.

## 1. Primary claim

**Supported.** The claim: online, graph memory repeats fewer glossy slips than base without losing matte success or time. All three conditions must hold for graph minus base.

| Metric | Difference | Rule | Met |
|---|---|---|---|
| repeated_slips | -37.150 [-37.950, -36.250] (20) | upper limit below 0 | yes |
| success_matte | 0.000 [0.000, 0.000]* (20) | lower limit at least -0.05 | yes |
| steps_matte | 0.000 [0.000, 0.000]* (20) | upper limit at most 5.0 | yes |

## 2. Online results

| Metric | online/base | online/finish_rule | online/vector | online/flat | online/graph |
|---|---|---|---|---|---|
| success_rate | 0.500 [0.500, 0.500]* (20) | 1.000 [1.000, 1.000]* (20) | 0.990 [0.986, 0.994] (20) | 0.990 [0.986, 0.994] (20) | 0.990 [0.986, 0.994] (20) |
| success_matte | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_glossy | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) |
| success_block_1 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_2 | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) |
| success_block_3 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_4 | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) |
| repeated_slips | 37.900 [37.050, 38.650] (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) |
| repeated_slips_block_4 | 18.900 [18.550, 19.250] (20) | 0.000 [0.000, 0.000]* (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) |
| glossy_failures | 40.000 [40.000, 40.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) |
| attempts_to_recovery | 20.000 [20.000, 20.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) |
| recovery_censored_blocks | 2.000 [2.000, 2.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| return_mean | 0.464 [0.463, 0.465] (20) | 0.987 [0.987, 0.987] (20) | 0.977 [0.973, 0.980] (20) | 0.977 [0.973, 0.980] (20) | 0.977 [0.973, 0.980] (20) |
| return_matte | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) |
| return_glossy | -0.064 [-0.066, -0.062] (20) | 0.982 [0.982, 0.982] (20) | 0.961 [0.953, 0.969] (20) | 0.961 [0.953, 0.969] (20) | 0.961 [0.953, 0.969] (20) |
| steps_matte | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) |
| override_rate | n/a | n/a | 0.490 [0.486, 0.494] (20) | 0.490 [0.486, 0.494] (20) | 0.490 [0.486, 0.494] (20) |
| correct_override_rate | n/a | n/a | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| harmful_override_rate | n/a | n/a | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| false_veto_rate | n/a | n/a | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| abstention_rate | n/a | n/a | 0.0094 [0.0063, 0.013] (20) | 0.010 [0.0063, 0.014] (20) | 0.010 [0.0063, 0.014] (20) |
| retrieval_precision | n/a | n/a | 0.615 [0.613, 0.616] (20) | 1.000 [1.000, 1.000]* (20) | 0.615 [0.613, 0.616] (20) |
| failure_recall | n/a | n/a | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_recall | n/a | n/a | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| evidence_count | n/a | n/a | 16.000 [16.000, 16.000]* (20) | 9.837 [9.814, 9.861] (20) | 16.000 [16.000, 16.000]* (20) |
| evidence_weight | n/a | n/a | 5.011 [4.957, 5.069] (20) | 4.932 [4.880, 4.987] (20) | 4.932 [4.880, 4.987] (20) |
| filled_weight | n/a | n/a | 0.000 [0.000, 0.000]* (20) | 0.274 [0.271, 0.278] (20) | 0.274 [0.271, 0.278] (20) |
| rerank_p50_ms | 0.255 [0.249, 0.261] (20) | 0.259 [0.252, 0.265] (20) | 1.984 [1.963, 2.005] (20) | 2.127 [2.103, 2.151] (20) | 7.178 [7.100, 7.265] (20) |
| rerank_p95_ms | 0.297 [0.285, 0.312] (20) | 0.293 [0.281, 0.307] (20) | 2.127 [2.092, 2.164] (20) | 2.373 [2.329, 2.415] (20) | 8.927 [8.770, 9.157] (20) |
| write_p50_ms | 3.791 [3.703, 3.876] (20) | 4.244 [4.124, 4.367] (20) | 4.687 [4.574, 4.797] (20) | 4.527 [4.408, 4.647] (20) | 6.636 [6.492, 6.777] (20) |
| write_p95_ms | 4.675 [4.424, 4.963] (20) | 5.204 [5.002, 5.434] (20) | 5.579 [5.447, 5.724] (20) | 5.517 [5.338, 5.708] (20) | 7.615 [7.395, 7.867] (20) |
| storage_bytes | 2,883,539 [2,877,854, 2,889,367] (20) | 3,388,446 [3,382,199, 3,395,011] (20) | 5,354,796 [5,347,544, 5,362,119] (20) | 4,732,409 [4,725,221, 4,739,615] (20) | 8,244,729 [8,232,004, 8,259,254] (20) |
| audit_completeness | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |

The ablations are in section 7. Paired differences from base:

| Metric | online/finish_rule minus online/base | online/vector minus online/base | online/flat minus online/base | online/graph minus online/base |
|---|---|---|---|---|
| success_rate | higher by 0.500, interval [0.500, 0.500]* | higher by 0.490, interval [0.486, 0.494] | higher by 0.490, interval [0.486, 0.494] | higher by 0.490, interval [0.486, 0.494] |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | higher by 1.000, interval [1.000, 1.000]* | higher by 0.980, interval [0.973, 0.988] | higher by 0.980, interval [0.973, 0.988] | higher by 0.980, interval [0.973, 0.988] |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | higher by 1.000, interval [1.000, 1.000]* | higher by 0.967, interval [0.955, 0.980] | higher by 0.967, interval [0.955, 0.980] | higher by 0.967, interval [0.955, 0.980] |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | higher by 1.000, interval [1.000, 1.000]* | higher by 0.993, interval [0.985, 1.000] | higher by 0.993, interval [0.985, 1.000] | higher by 0.993, interval [0.985, 1.000] |
| repeated_slips | lower by 37.900, interval [-38.650, -37.050] | lower by 37.150, interval [-37.950, -36.250] | lower by 37.150, interval [-37.950, -36.250] | lower by 37.150, interval [-37.950, -36.250] |
| repeated_slips_block_4 | lower by 18.900, interval [-19.250, -18.550] | lower by 18.800, interval [-19.200, -18.350] | lower by 18.800, interval [-19.200, -18.350] | lower by 18.800, interval [-19.200, -18.350] |
| glossy_failures | lower by 40.000, interval [-40.000, -40.000]* | lower by 39.200, interval [-39.500, -38.900] | lower by 39.200, interval [-39.500, -38.900] | lower by 39.200, interval [-39.500, -38.900] |
| attempts_to_recovery | lower by 20.000, interval [-20.000, -20.000]* | lower by 19.900, interval [-19.975, -19.800] | lower by 19.900, interval [-19.975, -19.800] | lower by 19.900, interval [-19.975, -19.800] |
| recovery_censored_blocks | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* |
| return_mean | higher by 0.523, interval [0.522, 0.524] | higher by 0.513, interval [0.509, 0.516] | higher by 0.513, interval [0.509, 0.516] | higher by 0.513, interval [0.509, 0.516] |
| return_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | higher by 1.046, interval [1.045, 1.048] | higher by 1.025, interval [1.018, 1.033] | higher by 1.025, interval [1.018, 1.033] | higher by 1.025, interval [1.018, 1.033] |
| steps_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| correct_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| harmful_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| false_veto_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| abstention_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| retrieval_precision | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| failure_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| success_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_count | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| filled_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| rerank_p50_ms | higher by 0.0041, interval [0.0020, 0.0063] | higher by 1.729, interval [1.714, 1.745] | higher by 1.872, interval [1.853, 1.892] | higher by 6.924, interval [6.851, 7.005] |
| rerank_p95_ms | no difference detected | higher by 1.829, interval [1.803, 1.860] | higher by 2.075, interval [2.040, 2.110] | higher by 8.630, interval [8.483, 8.846] |
| write_p50_ms | higher by 0.453, interval [0.382, 0.521] | higher by 0.896, interval [0.840, 0.948] | higher by 0.735, interval [0.659, 0.810] | higher by 2.844, interval [2.772, 2.918] |
| write_p95_ms | higher by 0.529, interval [0.266, 0.723] | higher by 0.905, interval [0.664, 1.098] | higher by 0.842, interval [0.554, 1.084] | higher by 2.941, interval [2.660, 3.144] |
| storage_bytes | higher by 504,907, interval [503,034, 506,782] | higher by 2,471,257, interval [2,466,960, 2,475,366] | higher by 1,848,870, interval [1,844,411, 1,852,995] | higher by 5,361,190, interval [5,350,274, 5,372,637] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

Paired differences from finish_rule:

| Metric | online/vector minus online/finish_rule | online/flat minus online/finish_rule | online/graph minus online/finish_rule |
|---|---|---|---|
| success_rate | lower by 0.0100, interval [-0.014, -0.0062] | lower by 0.0100, interval [-0.014, -0.0062] | lower by 0.0100, interval [-0.014, -0.0062] |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | lower by 0.020, interval [-0.028, -0.013] | lower by 0.020, interval [-0.028, -0.013] | lower by 0.020, interval [-0.028, -0.013] |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | lower by 0.033, interval [-0.045, -0.020] | lower by 0.033, interval [-0.045, -0.020] | lower by 0.033, interval [-0.045, -0.020] |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | no difference detected | no difference detected | no difference detected |
| repeated_slips | higher by 0.750, interval [0.500, 1.000] | higher by 0.750, interval [0.500, 1.000] | higher by 0.750, interval [0.500, 1.000] |
| repeated_slips_block_4 | no difference detected | no difference detected | no difference detected |
| glossy_failures | higher by 0.800, interval [0.500, 1.100] | higher by 0.800, interval [0.500, 1.100] | higher by 0.800, interval [0.500, 1.100] |
| attempts_to_recovery | higher by 0.100, interval [0.025, 0.200] | higher by 0.100, interval [0.025, 0.200] | higher by 0.100, interval [0.025, 0.200] |
| recovery_censored_blocks | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_mean | lower by 0.010, interval [-0.014, -0.0066] | lower by 0.010, interval [-0.014, -0.0066] | lower by 0.010, interval [-0.014, -0.0066] |
| return_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | lower by 0.021, interval [-0.029, -0.013] | lower by 0.021, interval [-0.029, -0.013] | lower by 0.021, interval [-0.029, -0.013] |
| steps_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | not defined in any seed | not defined in any seed | not defined in any seed |
| correct_override_rate | not defined in any seed | not defined in any seed | not defined in any seed |
| harmful_override_rate | not defined in any seed | not defined in any seed | not defined in any seed |
| false_veto_rate | not defined in any seed | not defined in any seed | not defined in any seed |
| abstention_rate | not defined in any seed | not defined in any seed | not defined in any seed |
| retrieval_precision | not defined in any seed | not defined in any seed | not defined in any seed |
| failure_recall | not defined in any seed | not defined in any seed | not defined in any seed |
| success_recall | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_count | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_weight | not defined in any seed | not defined in any seed | not defined in any seed |
| filled_weight | not defined in any seed | not defined in any seed | not defined in any seed |
| rerank_p50_ms | higher by 1.725, interval [1.710, 1.740] | higher by 1.868, interval [1.849, 1.888] | higher by 6.920, interval [6.847, 7.001] |
| rerank_p95_ms | higher by 1.834, interval [1.808, 1.860] | higher by 2.080, interval [2.045, 2.113] | higher by 8.635, interval [8.485, 8.855] |
| write_p50_ms | higher by 0.443, interval [0.400, 0.482] | higher by 0.283, interval [0.219, 0.337] | higher by 2.392, interval [2.336, 2.450] |
| write_p95_ms | higher by 0.376, interval [0.242, 0.498] | higher by 0.313, interval [0.183, 0.463] | higher by 2.411, interval [2.250, 2.559] |
| storage_bytes | higher by 1,966,350, interval [1,962,559, 1,969,933] | higher by 1,343,963, interval [1,339,682, 1,347,890] | higher by 4,856,283, interval [4,845,179, 4,867,571] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

## 3. Frozen results

All three variants read the same store of calibration records from other seeds. They are compared with the online base and finish_rule runs of the same seeds, which use no memory.

| Metric | frozen/vector | frozen/flat | frozen/graph |
|---|---|---|---|
| success_rate | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_matte | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_glossy | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_1 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_2 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_3 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_4 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| repeated_slips | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| repeated_slips_block_4 | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| glossy_failures | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| attempts_to_recovery | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| recovery_censored_blocks | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| return_mean | 0.987 [0.987, 0.987] (20) | 0.987 [0.987, 0.987] (20) | 0.987 [0.987, 0.987] (20) |
| return_matte | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) |
| return_glossy | 0.982 [0.982, 0.982] (20) | 0.982 [0.982, 0.982] (20) | 0.982 [0.982, 0.982] (20) |
| steps_matte | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) |
| override_rate | 0.500 [0.500, 0.500]* (20) | 0.500 [0.500, 0.500]* (20) | 0.500 [0.500, 0.500]* (20) |
| correct_override_rate | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| harmful_override_rate | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| false_veto_rate | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| abstention_rate | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| retrieval_precision | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| failure_recall | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_recall | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| evidence_count | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) |
| evidence_weight | 8.000 [7.999, 8.000] (20) | 7.534 [7.519, 7.548] (20) | 7.523 [7.508, 7.537] (20) |
| filled_weight | 0.000 [0.000, 0.000]* (20) | 1.240 [1.234, 1.245] (20) | 1.224 [1.219, 1.230] (20) |
| rerank_p50_ms | 2.866 [2.844, 2.889] (20) | 3.463 [3.432, 3.495] (20) | 19.491 [19.439, 19.543] (20) |
| rerank_p95_ms | 3.087 [2.999, 3.202] (20) | 3.855 [3.810, 3.900] (20) | 21.359 [20.668, 22.147] (20) |
| write_p50_ms | 4.354 [4.235, 4.474] (20) | 4.323 [4.202, 4.443] (20) | 7.892 [7.756, 8.033] (20) |
| write_p95_ms | 5.253 [5.099, 5.424] (20) | 5.198 [5.008, 5.414] (20) | 9.265 [9.061, 9.485] (20) |
| storage_bytes | 3,402,586 [3,398,295, 3,407,158] (20) | 3,422,656 [3,418,335, 3,427,153] (20) | 7,437,555 [7,432,093, 7,443,267] (20) |
| audit_completeness | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |

| Metric | frozen/vector minus online/base | frozen/flat minus online/base | frozen/graph minus online/base | frozen/vector minus online/finish_rule | frozen/flat minus online/finish_rule | frozen/graph minus online/finish_rule |
|---|---|---|---|---|---|---|
| success_rate | higher by 0.500, interval [0.500, 0.500]* | higher by 0.500, interval [0.500, 0.500]* | higher by 0.500, interval [0.500, 0.500]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips | lower by 37.900, interval [-38.650, -37.050] | lower by 37.900, interval [-38.650, -37.050] | lower by 37.900, interval [-38.650, -37.050] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips_block_4 | lower by 18.900, interval [-19.250, -18.550] | lower by 18.900, interval [-19.250, -18.550] | lower by 18.900, interval [-19.250, -18.550] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| glossy_failures | lower by 40.000, interval [-40.000, -40.000]* | lower by 40.000, interval [-40.000, -40.000]* | lower by 40.000, interval [-40.000, -40.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| attempts_to_recovery | lower by 20.000, interval [-20.000, -20.000]* | lower by 20.000, interval [-20.000, -20.000]* | lower by 20.000, interval [-20.000, -20.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| recovery_censored_blocks | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_mean | higher by 0.523, interval [0.522, 0.524] | higher by 0.523, interval [0.522, 0.524] | higher by 0.523, interval [0.522, 0.524] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | higher by 1.046, interval [1.045, 1.048] | higher by 1.046, interval [1.045, 1.048] | higher by 1.046, interval [1.045, 1.048] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| steps_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| correct_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| harmful_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| false_veto_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| abstention_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| retrieval_precision | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| failure_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| success_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_count | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| filled_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| rerank_p50_ms | higher by 2.611, interval [2.593, 2.629] | higher by 3.209, interval [3.181, 3.238] | higher by 19.236, interval [19.187, 19.284] | higher by 2.607, interval [2.589, 2.626] | higher by 3.205, interval [3.176, 3.234] | higher by 19.232, interval [19.183, 19.281] |
| rerank_p95_ms | higher by 2.790, interval [2.710, 2.896] | higher by 3.558, interval [3.519, 3.597] | higher by 21.062, interval [20.378, 21.842] | higher by 2.794, interval [2.715, 2.896] | higher by 3.562, interval [3.520, 3.605] | higher by 21.066, interval [20.376, 21.851] |
| write_p50_ms | higher by 0.563, interval [0.475, 0.650] | higher by 0.531, interval [0.436, 0.627] | higher by 4.100, interval [3.996, 4.210] | higher by 0.110, interval [0.0060, 0.209] | no difference detected | higher by 3.648, interval [3.536, 3.769] |
| write_p95_ms | higher by 0.578, interval [0.302, 0.811] | higher by 0.523, interval [0.230, 0.784] | higher by 4.591, interval [4.310, 4.859] | no difference detected | no difference detected | higher by 4.062, interval [3.791, 4.327] |
| storage_bytes | higher by 519,047, interval [516,199, 521,839] | higher by 539,117, interval [536,005, 542,091] | higher by 4,554,016, interval [4,549,675, 4,558,352] | higher by 14,140, interval [11,223, 17,028] | higher by 34,210, interval [31,043, 37,285] | higher by 4,049,110, interval [4,045,015, 4,053,193] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

## 4. Success by block, slips and recovery

Blocks 1 and 3 are matte, 2 and 4 glossy. A repeated slip is a glossy slip after an earlier glossy slip in the run's records. Recovery is the position of the first success in a glossy block, and a censored block has none and counts as its length.

| Metric | online/base | online/finish_rule | online/vector | online/flat | online/graph | online/no_finish | online/no_recent_history | online/shuffled_memory | online/no_calibration | online/critic_return_only | online/critic_risk_only | frozen/vector | frozen/flat | frozen/graph |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| success_block_1 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_2 | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) | 0.995 [0.985, 1.000] (20) | 0.997 [0.992, 1.000] (20) | 0.053 [0.025, 0.085] (20) | 0.000 [0.000, 0.000]* (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_3 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_4 | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.065 [0.043, 0.088] (20) | 0.000 [0.000, 0.000]* (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| repeated_slips | 37.900 [37.050, 38.650] (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.100 [0.000, 0.300] (20) | 0.050 [0.000, 0.150] (20) | 34.300 [32.850, 35.600] (20) | 36.900 [36.050, 37.650] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| repeated_slips_block_4 | 18.900 [18.550, 19.250] (20) | 0.000 [0.000, 0.000]* (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 16.950 [16.150, 17.700] (20) | 18.900 [18.550, 19.250] (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| glossy_failures | 40.000 [40.000, 40.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) | 0.100 [0.000, 0.300] (20) | 0.050 [0.000, 0.150] (20) | 37.650 [36.900, 38.400] (20) | 40.000 [40.000, 40.000]* (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| attempts_to_recovery | 20.000 [20.000, 20.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) | 0.000 [0.000, 0.000]* (20) | 0.025 [0.000, 0.075] (20) | 11.400 [9.175, 13.675] (20) | 20.000 [20.000, 20.000]* (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| recovery_censored_blocks | 2.000 [2.000, 2.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.450, 1.050] (20) | 2.000 [2.000, 2.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |

## 5. Graph against flat

**Online: graph did not beat flat. The outcomes below are identical in every seed.**

- success_rate: identical in all 20 seeds
- repeated_slips: identical in all 20 seeds
- return_mean: identical in all 20 seeds
- steps_matte: identical in all 20 seeds

**Frozen: graph did not beat flat. The outcomes below are identical in every seed.**

- success_rate: identical in all 20 seeds
- repeated_slips: identical in all 20 seeds
- return_mean: identical in all 20 seeds
- steps_matte: identical in all 20 seeds

All paired differences:

| Metric | online/graph minus online/flat | frozen/graph minus frozen/flat |
|---|---|---|
| success_rate | identical in all 20 seeds | identical in all 20 seeds |
| success_matte | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | identical in all 20 seeds | identical in all 20 seeds |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | identical in all 20 seeds | identical in all 20 seeds |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips_block_4 | identical in all 20 seeds | identical in all 20 seeds |
| glossy_failures | identical in all 20 seeds | identical in all 20 seeds |
| attempts_to_recovery | identical in all 20 seeds | identical in all 20 seeds |
| recovery_censored_blocks | identical in all 20 seeds | identical in all 20 seeds |
| return_mean | identical in all 20 seeds | identical in all 20 seeds |
| return_matte | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | identical in all 20 seeds | identical in all 20 seeds |
| steps_matte | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | identical in all 20 seeds | identical in all 20 seeds |
| correct_override_rate | identical in all 20 seeds | identical in all 20 seeds |
| harmful_override_rate | identical in all 20 seeds | identical in all 20 seeds |
| false_veto_rate | identical in all 20 seeds | identical in all 20 seeds |
| abstention_rate | identical in all 20 seeds | identical in all 20 seeds |
| retrieval_precision | lower by 0.385, interval [-0.387, -0.384] | identical in all 20 seeds |
| failure_recall | identical in all 20 seeds | identical in all 20 seeds |
| success_recall | identical in all 20 seeds | identical in all 20 seeds |
| evidence_count | higher by 6.163, interval [6.139, 6.186] | identical in all 20 seeds |
| evidence_weight | higher by 0.00000010, interval [0.00000010, 0.00000011] | lower by 0.011, interval [-0.011, -0.010] |
| filled_weight | higher by 0.00000010, interval [0.00000010, 0.00000011] | lower by 0.015, interval [-0.015, -0.015] |
| rerank_p50_ms | higher by 5.051, interval [4.988, 5.128] | higher by 16.028, interval [15.999, 16.057] |
| rerank_p95_ms | higher by 6.554, interval [6.427, 6.755] | higher by 17.504, interval [16.838, 18.276] |
| write_p50_ms | higher by 2.109, interval [2.054, 2.173] | higher by 3.569, interval [3.525, 3.616] |
| write_p95_ms | higher by 2.098, interval [1.936, 2.262] | higher by 4.068, interval [3.881, 4.285] |
| storage_bytes | higher by 3,512,320, interval [3,501,056, 3,524,403] | higher by 4,014,899, interval [4,012,032, 4,017,971] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds |

Evidence actually used, as means per candidate over all attempts. Weights are after the cap. The capped column counts candidates per attempt, out of 12.

| Run | Records | Retrieved weight | Filled weight | Total weight | Capped | Filled records in total | Failures among them |
|---|---|---|---|---|---|---|---|
| online/vector | 16.000 | 5.011 | 0.000 | 5.011 | 2.469 | 0 | n/a |
| online/flat | 9.837 | 4.658 | 0.274 | 4.932 | 1.843 | 35274 | 0.038 |
| online/graph | 16.000 | 4.658 | 0.274 | 4.932 | 1.843 | 153600 | 0.273 |
| frozen/vector | 16.000 | 8.000 | 0.000 | 8.000 | 11.989 | 0 | n/a |
| frozen/flat | 16.000 | 6.295 | 1.240 | 7.534 | 3.453 | 153600 | 0.375 |
| frozen/graph | 16.000 | 6.299 | 1.224 | 7.523 | 3.263 | 153600 | 0.375 |

Share of attempts in which every candidate had the same evidence records:

- online, graph and flat: 0.000
- online, flat and vector: 0.000
- online, graph and vector: 1.000
- frozen, graph and flat: 0.500
- frozen, flat and vector: 1.000
- frozen, graph and vector: 0.500

Graph paths of the selected candidate by relation, over graph's overrides:

- online: HAD_OUTCOME 6272, HAS_CONTEXT 5552, ON_OBJECT 6272, USED_ACTION 6272
- frozen: HAD_OUTCOME 6400, HAS_CONTEXT 6400, ON_OBJECT 6400, USED_ACTION 6400

## 6. Vector against flat and graph

Vector takes up to 16 nearest records at full similarity. Flat and graph take 8 and fill up to 8 more at a quarter of their similarity. Before the shared cap of 8, the largest possible totals are therefore 16 for vector and 10 for flat and graph.

| Metric | online/flat minus online/vector | online/graph minus online/vector | frozen/flat minus frozen/vector | frozen/graph minus frozen/vector |
|---|---|---|---|---|
| success_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips_block_4 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| glossy_failures | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| attempts_to_recovery | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| recovery_censored_blocks | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_mean | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| steps_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| correct_override_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| harmful_override_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| false_veto_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| abstention_rate | no difference detected | no difference detected | identical in all 20 seeds | identical in all 20 seeds |
| retrieval_precision | higher by 0.385, interval [0.384, 0.387] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| failure_recall | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_recall | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| evidence_count | lower by 6.163, interval [-6.186, -6.139] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| evidence_weight | lower by 0.079, interval [-0.085, -0.073] | lower by 0.079, interval [-0.085, -0.073] | lower by 0.466, interval [-0.481, -0.451] | lower by 0.477, interval [-0.492, -0.462] |
| filled_weight | higher by 0.274, interval [0.271, 0.278] | higher by 0.274, interval [0.271, 0.278] | higher by 1.240, interval [1.234, 1.245] | higher by 1.224, interval [1.219, 1.230] |
| rerank_p50_ms | higher by 0.143, interval [0.132, 0.154] | higher by 5.194, interval [5.133, 5.266] | higher by 0.597, interval [0.576, 0.618] | higher by 16.625, interval [16.584, 16.663] |
| rerank_p95_ms | higher by 0.246, interval [0.221, 0.270] | higher by 6.801, interval [6.667, 7.009] | higher by 0.768, interval [0.656, 0.857] | higher by 18.272, interval [17.602, 19.027] |
| write_p50_ms | lower by 0.160, interval [-0.209, -0.118] | higher by 1.949, interval [1.897, 1.998] | no difference detected | higher by 3.538, interval [3.469, 3.606] |
| write_p95_ms | no difference detected | higher by 2.036, interval [1.911, 2.173] | no difference detected | higher by 4.012, interval [3.767, 4.272] |
| storage_bytes | lower by 622,387, interval [-623,821, -620,954] | higher by 2,889,933, interval [2,878,464, 2,902,021] | higher by 20,070, interval [19,456, 20,480] | higher by 4,034,970, interval [4,032,307, 4,038,042] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

## 7. Ablations

| Metric | online/graph | online/no_finish | online/no_recent_history | online/shuffled_memory | online/no_calibration | online/critic_return_only | online/critic_risk_only |
|---|---|---|---|---|---|---|---|
| success_rate | 0.990 [0.986, 0.994] (20) | 0.999 [0.996, 1.000] (20) | 0.999 [0.998, 1.000] (20) | 0.529 [0.520, 0.539] (20) | 0.500 [0.500, 0.500]* (20) | 0.990 [0.986, 0.994] (20) | 0.990 [0.986, 0.994] (20) |
| success_matte | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_glossy | 0.980 [0.973, 0.988] (20) | 0.997 [0.992, 1.000] (20) | 0.999 [0.996, 1.000] (20) | 0.059 [0.040, 0.077] (20) | 0.000 [0.000, 0.000]* (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) |
| success_block_1 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_2 | 0.967 [0.955, 0.980] (20) | 0.995 [0.985, 1.000] (20) | 0.997 [0.992, 1.000] (20) | 0.053 [0.025, 0.085] (20) | 0.000 [0.000, 0.000]* (20) | 0.967 [0.955, 0.980] (20) | 0.967 [0.955, 0.980] (20) |
| success_block_3 | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_block_4 | 0.993 [0.985, 1.000] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.065 [0.043, 0.088] (20) | 0.000 [0.000, 0.000]* (20) | 0.993 [0.985, 1.000] (20) | 0.993 [0.985, 1.000] (20) |
| repeated_slips | 0.750 [0.500, 1.000] (20) | 0.100 [0.000, 0.300] (20) | 0.050 [0.000, 0.150] (20) | 34.300 [32.850, 35.600] (20) | 36.900 [36.050, 37.650] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) |
| repeated_slips_block_4 | 0.100 [0.000, 0.250] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 16.950 [16.150, 17.700] (20) | 18.900 [18.550, 19.250] (20) | 0.100 [0.000, 0.250] (20) | 0.100 [0.000, 0.250] (20) |
| glossy_failures | 0.800 [0.500, 1.100] (20) | 0.100 [0.000, 0.300] (20) | 0.050 [0.000, 0.150] (20) | 37.650 [36.900, 38.400] (20) | 40.000 [40.000, 40.000]* (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) |
| attempts_to_recovery | 0.100 [0.025, 0.200] (20) | 0.000 [0.000, 0.000]* (20) | 0.025 [0.000, 0.075] (20) | 11.400 [9.175, 13.675] (20) | 20.000 [20.000, 20.000]* (20) | 0.100 [0.025, 0.200] (20) | 0.100 [0.025, 0.200] (20) |
| recovery_censored_blocks | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.450, 1.050] (20) | 2.000 [2.000, 2.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| return_mean | 0.977 [0.973, 0.980] (20) | 0.984 [0.981, 0.985] (20) | 0.986 [0.985, 0.987] (20) | 0.492 [0.483, 0.502] (20) | 0.464 [0.463, 0.465] (20) | 0.977 [0.973, 0.980] (20) | 0.977 [0.973, 0.980] (20) |
| return_matte | 0.992 [0.992, 0.992] (20) | 0.988 [0.988, 0.988] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) | 0.992 [0.992, 0.992] (20) |
| return_glossy | 0.961 [0.953, 0.969] (20) | 0.979 [0.974, 0.982] (20) | 0.981 [0.978, 0.982] (20) | -0.0077 [-0.026, 0.012] (20) | -0.064 [-0.066, -0.062] (20) | 0.961 [0.953, 0.969] (20) | 0.961 [0.953, 0.969] (20) |
| steps_matte | 81.061 [80.545, 81.579] (20) | 121.205 [120.688, 121.733] (20) | 81.061 [80.545, 81.579] (20) | 83.696 [82.989, 84.384] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) |
| override_rate | 0.490 [0.486, 0.494] (20) | 0.997 [0.992, 1.000] (20) | 0.499 [0.498, 0.500] (20) | 0.320 [0.294, 0.348] (20) | 0.000 [0.000, 0.000]* (20) | 0.490 [0.486, 0.494] (20) | 0.490 [0.486, 0.494] (20) |
| correct_override_rate | 1.000 [1.000, 1.000]* (20) | 0.500 [0.500, 0.500]* (20) | 1.000 [1.000, 1.000]* (20) | 0.089 [0.063, 0.116] (20) | n/a | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| harmful_override_rate | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | n/a | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| false_veto_rate | 0.000 [0.000, 0.000]* (20) | 0.997 [0.992, 1.000] (20) | 0.000 [0.000, 0.000]* (20) | 0.346 [0.304, 0.391] (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.000 [0.000, 0.000]* (20) |
| abstention_rate | 0.010 [0.0063, 0.014] (20) | 0.00063 [0.000, 0.0019] (20) | 0.00063 [0.000, 0.0019] (20) | 0.191 [0.168, 0.214] (20) | 0.188 [0.180, 0.195] (20) | 0.010 [0.0063, 0.014] (20) | 0.010 [0.0063, 0.014] (20) |
| retrieval_precision | 0.615 [0.613, 0.616] (20) | 0.504 [0.503, 0.505] (20) | 0.611 [0.611, 0.612] (20) | 0.688 [0.681, 0.696] (20) | 0.881 [0.881, 0.881]* (20) | 0.615 [0.613, 0.616] (20) | 0.615 [0.613, 0.616] (20) |
| failure_recall | 1.000 [1.000, 1.000]* (20) | 0.997 [0.990, 1.000] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_recall | 1.000 [1.000, 1.000]* (20) | 0.747 [0.744, 0.750] (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| evidence_count | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) | 3.575 [3.575, 3.575]* (20) | 16.000 [16.000, 16.000]* (20) | 16.000 [16.000, 16.000]* (20) |
| evidence_weight | 4.932 [4.880, 4.987] (20) | 6.498 [6.427, 6.565] (20) | 5.968 [5.929, 6.007] (20) | 4.936 [4.840, 5.044] (20) | 1.472 [1.465, 1.478] (20) | 4.932 [4.880, 4.987] (20) | 4.932 [4.880, 4.987] (20) |
| filled_weight | 0.274 [0.271, 0.278] (20) | 0.850 [0.829, 0.869] (20) | 0.296 [0.294, 0.298] (20) | 0.289 [0.279, 0.299] (20) | 0.182 [0.180, 0.184] (20) | 0.274 [0.271, 0.278] (20) | 0.274 [0.271, 0.278] (20) |
| rerank_p50_ms | 7.178 [7.100, 7.265] (20) | 7.221 [7.169, 7.275] (20) | 7.250 [7.157, 7.349] (20) | 13.967 [13.849, 14.103] (20) | 1.792 [1.762, 1.823] (20) | 7.194 [7.122, 7.272] (20) | 7.199 [7.128, 7.283] (20) |
| rerank_p95_ms | 8.927 [8.770, 9.157] (20) | 9.105 [9.046, 9.165] (20) | 8.867 [8.756, 9.014] (20) | 18.567 [18.435, 18.719] (20) | 2.829 [2.795, 2.865] (20) | 8.867 [8.797, 8.944] (20) | 8.850 [8.758, 8.977] (20) |
| write_p50_ms | 6.636 [6.492, 6.777] (20) | 7.073 [6.932, 7.208] (20) | 6.676 [6.530, 6.823] (20) | 6.730 [6.613, 6.855] (20) | 4.455 [4.355, 4.560] (20) | 6.697 [6.550, 6.844] (20) | 6.705 [6.559, 6.855] (20) |
| write_p95_ms | 7.615 [7.395, 7.867] (20) | 7.975 [7.738, 8.250] (20) | 7.604 [7.375, 7.843] (20) | 7.874 [7.637, 8.113] (20) | 5.368 [5.090, 5.736] (20) | 7.669 [7.429, 7.933] (20) | 7.668 [7.435, 7.926] (20) |
| storage_bytes | 8,244,729 [8,232,004, 8,259,254] (20) | 8,894,567 [8,872,962, 8,913,749] (20) | 8,231,122 [8,219,891, 8,243,323] (20) | 8,277,046 [8,245,770, 8,311,548] (20) | 2,648,847 [2,645,120, 2,652,561] (20) | 8,246,572 [8,234,518, 8,260,377] (20) | 8,233,670 [8,221,635, 8,247,724] (20) |
| audit_completeness | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |

Paired differences from graph:

| Metric | online/no_finish minus online/graph | online/no_recent_history minus online/graph | online/shuffled_memory minus online/graph | online/no_calibration minus online/graph | online/critic_return_only minus online/graph | online/critic_risk_only minus online/graph |
|---|---|---|---|---|---|---|
| success_rate | higher by 0.0087, interval [0.0044, 0.013] | higher by 0.0094, interval [0.0056, 0.013] | lower by 0.461, interval [-0.471, -0.450] | lower by 0.490, interval [-0.494, -0.486] | identical in all 20 seeds | identical in all 20 seeds |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | higher by 0.018, interval [0.0088, 0.026] | higher by 0.019, interval [0.011, 0.026] | lower by 0.921, interval [-0.942, -0.900] | lower by 0.980, interval [-0.988, -0.973] | identical in all 20 seeds | identical in all 20 seeds |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | higher by 0.028, interval [0.013, 0.043] | higher by 0.030, interval [0.018, 0.043] | lower by 0.915, interval [-0.943, -0.883] | lower by 0.967, interval [-0.980, -0.955] | identical in all 20 seeds | identical in all 20 seeds |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | no difference detected | no difference detected | lower by 0.927, interval [-0.952, -0.902] | lower by 0.993, interval [-1.000, -0.985] | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips | lower by 0.650, interval [-0.950, -0.350] | lower by 0.700, interval [-1.000, -0.450] | higher by 33.550, interval [32.000, 34.950] | higher by 36.150, interval [35.250, 36.950] | identical in all 20 seeds | identical in all 20 seeds |
| repeated_slips_block_4 | no difference detected | no difference detected | higher by 16.850, interval [16.050, 17.600] | higher by 18.800, interval [18.350, 19.200] | identical in all 20 seeds | identical in all 20 seeds |
| glossy_failures | lower by 0.700, interval [-1.050, -0.350] | lower by 0.750, interval [-1.050, -0.450] | higher by 36.850, interval [36.000, 37.700] | higher by 39.200, interval [38.900, 39.500] | identical in all 20 seeds | identical in all 20 seeds |
| attempts_to_recovery | lower by 0.100, interval [-0.200, -0.025] | no difference detected | higher by 11.300, interval [9.075, 13.575] | higher by 19.900, interval [19.800, 19.975] | identical in all 20 seeds | identical in all 20 seeds |
| recovery_censored_blocks | identical in all 20 seeds | identical in all 20 seeds | higher by 0.750, interval [0.450, 1.050] | higher by 2.000, interval [2.000, 2.000]* | identical in all 20 seeds | identical in all 20 seeds |
| return_mean | higher by 0.0072, interval [0.0026, 0.012] | higher by 0.0098, interval [0.0059, 0.014] | lower by 0.485, interval [-0.495, -0.474] | lower by 0.513, interval [-0.516, -0.509] | identical in all 20 seeds | identical in all 20 seeds |
| return_matte | lower by 0.0040, interval [-0.0040, -0.0040] | identical in all 20 seeds | lower by 0.00026, interval [-0.00033, -0.00020] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | higher by 0.018, interval [0.0092, 0.027] | higher by 0.020, interval [0.012, 0.028] | lower by 0.969, interval [-0.990, -0.947] | lower by 1.025, interval [-1.033, -1.018] | identical in all 20 seeds | identical in all 20 seeds |
| steps_matte | higher by 40.144, interval [39.874, 40.358] | identical in all 20 seeds | higher by 2.635, interval [1.957, 3.334] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | higher by 0.507, interval [0.501, 0.513] | higher by 0.0094, interval [0.0056, 0.013] | lower by 0.170, interval [-0.197, -0.141] | lower by 0.490, interval [-0.494, -0.486] | identical in all 20 seeds | identical in all 20 seeds |
| correct_override_rate | lower by 0.500, interval [-0.500, -0.500]* | identical in all 20 seeds | lower by 0.911, interval [-0.937, -0.884] | not defined in any seed | identical in all 20 seeds | identical in all 20 seeds |
| harmful_override_rate | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | not defined in any seed | identical in all 20 seeds | identical in all 20 seeds |
| false_veto_rate | higher by 0.997, interval [0.992, 1.000] | identical in all 20 seeds | higher by 0.346, interval [0.304, 0.391] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| abstention_rate | lower by 0.0094, interval [-0.014, -0.0056] | lower by 0.0094, interval [-0.014, -0.0056] | higher by 0.181, interval [0.158, 0.204] | higher by 0.177, interval [0.169, 0.186] | identical in all 20 seeds | identical in all 20 seeds |
| retrieval_precision | lower by 0.111, interval [-0.113, -0.109] | lower by 0.0036, interval [-0.0051, -0.0021] | higher by 0.073, interval [0.066, 0.082] | higher by 0.266, interval [0.265, 0.268] | identical in all 20 seeds | identical in all 20 seeds |
| failure_recall | no difference detected | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_recall | lower by 0.253, interval [-0.256, -0.250] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| evidence_count | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | lower by 12.425, interval [-12.425, -12.425]* | identical in all 20 seeds | identical in all 20 seeds |
| evidence_weight | higher by 1.566, interval [1.524, 1.611] | higher by 1.036, interval [0.996, 1.078] | no difference detected | lower by 3.461, interval [-3.513, -3.411] | identical in all 20 seeds | identical in all 20 seeds |
| filled_weight | higher by 0.575, interval [0.555, 0.594] | higher by 0.022, interval [0.019, 0.024] | higher by 0.014, interval [0.0055, 0.024] | lower by 0.092, interval [-0.095, -0.089] | identical in all 20 seeds | identical in all 20 seeds |
| rerank_p50_ms | no difference detected | higher by 0.072, interval [0.024, 0.122] | higher by 6.789, interval [6.673, 6.931] | lower by 5.386, interval [-5.458, -5.321] | no difference detected | no difference detected |
| rerank_p95_ms | no difference detected | no difference detected | higher by 9.640, interval [9.495, 9.766] | lower by 6.098, interval [-6.304, -5.958] | no difference detected | no difference detected |
| write_p50_ms | higher by 0.437, interval [0.391, 0.479] | higher by 0.041, interval [0.00018, 0.081] | no difference detected | lower by 2.180, interval [-2.267, -2.098] | no difference detected | no difference detected |
| write_p95_ms | higher by 0.360, interval [0.213, 0.515] | no difference detected | higher by 0.259, interval [0.061, 0.458] | lower by 2.247, interval [-2.550, -1.887] | no difference detected | no difference detected |
| storage_bytes | higher by 649,839, interval [625,999, 672,364] | lower by 13,606, interval [-18,243, -9,561] | no difference detected | lower by 5,595,882, interval [-5,608,742, -5,584,402] | higher by 1,843, interval [409.600, 3,277] | lower by 11,059, interval [-13,312, -8,806] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

Paired differences from base:

| Metric | online/no_finish minus online/base | online/no_recent_history minus online/base | online/shuffled_memory minus online/base | online/no_calibration minus online/base | online/critic_return_only minus online/base | online/critic_risk_only minus online/base |
|---|---|---|---|---|---|---|
| success_rate | higher by 0.499, interval [0.496, 0.500] | higher by 0.499, interval [0.498, 0.500] | higher by 0.029, interval [0.020, 0.039] | identical in all 20 seeds | higher by 0.490, interval [0.486, 0.494] | higher by 0.490, interval [0.486, 0.494] |
| success_matte | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_glossy | higher by 0.997, interval [0.992, 1.000] | higher by 0.999, interval [0.996, 1.000] | higher by 0.059, interval [0.040, 0.077] | identical in all 20 seeds | higher by 0.980, interval [0.973, 0.988] | higher by 0.980, interval [0.973, 0.988] |
| success_block_1 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_2 | higher by 0.995, interval [0.985, 1.000] | higher by 0.997, interval [0.992, 1.000] | higher by 0.053, interval [0.025, 0.085] | identical in all 20 seeds | higher by 0.967, interval [0.955, 0.980] | higher by 0.967, interval [0.955, 0.980] |
| success_block_3 | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| success_block_4 | higher by 1.000, interval [1.000, 1.000]* | higher by 1.000, interval [1.000, 1.000]* | higher by 0.065, interval [0.043, 0.088] | identical in all 20 seeds | higher by 0.993, interval [0.985, 1.000] | higher by 0.993, interval [0.985, 1.000] |
| repeated_slips | lower by 37.800, interval [-38.550, -36.950] | lower by 37.850, interval [-38.600, -37.000] | lower by 3.600, interval [-4.600, -2.550] | lower by 1.000, interval [-1.000, -1.000]* | lower by 37.150, interval [-37.950, -36.250] | lower by 37.150, interval [-37.950, -36.250] |
| repeated_slips_block_4 | lower by 18.900, interval [-19.250, -18.550] | lower by 18.900, interval [-19.250, -18.550] | lower by 1.950, interval [-2.650, -1.250] | identical in all 20 seeds | lower by 18.800, interval [-19.200, -18.350] | lower by 18.800, interval [-19.200, -18.350] |
| glossy_failures | lower by 39.900, interval [-40.000, -39.700] | lower by 39.950, interval [-40.000, -39.850] | lower by 2.350, interval [-3.100, -1.600] | identical in all 20 seeds | lower by 39.200, interval [-39.500, -38.900] | lower by 39.200, interval [-39.500, -38.900] |
| attempts_to_recovery | lower by 20.000, interval [-20.000, -20.000]* | lower by 19.975, interval [-20.000, -19.925] | lower by 8.600, interval [-10.825, -6.325] | identical in all 20 seeds | lower by 19.900, interval [-19.975, -19.800] | lower by 19.900, interval [-19.975, -19.800] |
| recovery_censored_blocks | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* | lower by 1.250, interval [-1.550, -0.950] | identical in all 20 seeds | lower by 2.000, interval [-2.000, -2.000]* | lower by 2.000, interval [-2.000, -2.000]* |
| return_mean | higher by 0.520, interval [0.517, 0.522] | higher by 0.522, interval [0.521, 0.524] | higher by 0.028, interval [0.019, 0.038] | identical in all 20 seeds | higher by 0.513, interval [0.509, 0.516] | higher by 0.513, interval [0.509, 0.516] |
| return_matte | lower by 0.0040, interval [-0.0040, -0.0040] | identical in all 20 seeds | lower by 0.00026, interval [-0.00033, -0.00020] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| return_glossy | higher by 1.044, interval [1.038, 1.048] | higher by 1.045, interval [1.042, 1.048] | higher by 0.056, interval [0.038, 0.076] | identical in all 20 seeds | higher by 1.025, interval [1.018, 1.033] | higher by 1.025, interval [1.018, 1.033] |
| steps_matte | higher by 40.144, interval [39.874, 40.358] | identical in all 20 seeds | higher by 2.635, interval [1.957, 3.334] | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |
| override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| correct_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| harmful_override_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| false_veto_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| abstention_rate | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| retrieval_precision | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| failure_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| success_recall | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_count | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| evidence_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| filled_weight | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed | not defined in any seed |
| rerank_p50_ms | higher by 6.966, interval [6.918, 7.018] | higher by 6.995, interval [6.908, 7.089] | higher by 13.712, interval [13.597, 13.846] | higher by 1.537, interval [1.511, 1.564] | higher by 6.939, interval [6.871, 7.012] | higher by 6.944, interval [6.878, 7.023] |
| rerank_p95_ms | higher by 8.808, interval [8.757, 8.859] | higher by 8.570, interval [8.470, 8.702] | higher by 18.269, interval [18.146, 18.411] | higher by 2.532, interval [2.504, 2.561] | higher by 8.570, interval [8.508, 8.637] | higher by 8.553, interval [8.469, 8.667] |
| write_p50_ms | higher by 3.281, interval [3.207, 3.355] | higher by 2.885, interval [2.815, 2.958] | higher by 2.938, interval [2.855, 3.029] | higher by 0.664, interval [0.595, 0.726] | higher by 2.905, interval [2.810, 3.008] | higher by 2.914, interval [2.808, 3.022] |
| write_p95_ms | higher by 3.301, interval [3.001, 3.533] | higher by 2.929, interval [2.671, 3.125] | higher by 3.200, interval [2.860, 3.493] | higher by 0.693, interval [0.303, 1.094] | higher by 2.994, interval [2.675, 3.299] | higher by 2.993, interval [2.660, 3.277] |
| storage_bytes | higher by 6,011,028, interval [5,989,025, 6,029,680] | higher by 5,347,583, interval [5,337,601, 5,357,464] | higher by 5,393,507, interval [5,360,265, 5,429,931] | lower by 234,692, interval [-238,188, -231,282] | higher by 5,363,033, interval [5,352,480, 5,373,907] | higher by 5,350,130, interval [5,340,027, 5,361,232] |
| audit_completeness | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds | identical in all 20 seeds |

## 8. Overrides

An override is correct if it succeeded where base failed on the same attempt, harmful if it failed where base succeeded, and otherwise neutral.

| Run | Overrides | Correct | Neutral | Harmful |
|---|---|---|---|---|
| online/base | 0 | 0 | 0 | 0 |
| online/finish_rule | 0 | 0 | 0 | 0 |
| online/vector | 784 | 784 | 0 | 0 |
| online/flat | 784 | 784 | 0 | 0 |
| online/graph | 784 | 784 | 0 | 0 |
| online/no_finish | 1596 | 798 | 798 | 0 |
| online/no_recent_history | 799 | 799 | 0 | 0 |
| online/shuffled_memory | 512 | 47 | 465 | 0 |
| online/no_calibration | 0 | 0 | 0 | 0 |
| online/critic_return_only | 784 | 784 | 0 | 0 |
| online/critic_risk_only | 784 | 784 | 0 | 0 |
| frozen/vector | 800 | 800 | 0 | 0 |
| frozen/flat | 800 | 800 | 0 | 0 |
| frozen/graph | 800 | 800 | 0 | 0 |

The runs made 9227 overrides, and the overrides.csv files hold 9227 rows, one per override, each with its evidence IDs, scores and explanation.

### Worked example

online/graph, seed 3000, attempt 20, decision 85: On a glossy cube, memory replaced standard_0 (score 0.100, support 5.20, weighted failure fraction 1.00, 8 retrieved and 8 filled records) with cautious_0 (score 1.338, support 4.14, weighted failure fraction 0.00, 8 retrieved and 8 filled records), a margin of 1.238. Result: success. Base result: slip_during_lift.

| Field | Value |
|---|---|
| track | online |
| condition | graph |
| seed | 3000 |
| index | 20 |
| decision_id | 85 |
| finish | glossy |
| base_candidate_id | standard_0 |
| selected_candidate_id | cautious_0 |
| base_final | 0.100 |
| selected_final | 1.338 |
| margin | 1.238 |
| base_return | 0.000000040 |
| base_risk | 1.000 |
| base_support | 5.196 |
| selected_return | 0.983 |
| selected_risk | 0.000 |
| selected_support | 4.142 |
| uncertainty | 0.000 |
| base_evidence_ids | [6,14,12,30,8,39,64,60,82,84,78,72,74,83,79,67] |
| selected_evidence_ids | [54,35,3,33,23,1,18,20,5,27,53,31,49,28,42,62] |
| graph_relations | {"HAD_OUTCOME":8,"ON_OBJECT":8,"USED_ACTION":8} |
| outcome | success |
| base_outcome | slip_during_lift |
| effect | correct |

### Harmful overrides (0)

None.

## 9. Latency, storage and audit

Times are measured on online attempts only. Audit completeness includes calibration: an audit is complete when the store is consistent and the logged evidence gives the same scores and choice again.

| Metric | online/base | online/finish_rule | online/vector | online/flat | online/graph | online/no_finish | online/no_recent_history | online/shuffled_memory | online/no_calibration | online/critic_return_only | online/critic_risk_only | frozen/vector | frozen/flat | frozen/graph |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rerank_p50_ms | 0.255 [0.249, 0.261] (20) | 0.259 [0.252, 0.265] (20) | 1.984 [1.963, 2.005] (20) | 2.127 [2.103, 2.151] (20) | 7.178 [7.100, 7.265] (20) | 7.221 [7.169, 7.275] (20) | 7.250 [7.157, 7.349] (20) | 13.967 [13.849, 14.103] (20) | 1.792 [1.762, 1.823] (20) | 7.194 [7.122, 7.272] (20) | 7.199 [7.128, 7.283] (20) | 2.866 [2.844, 2.889] (20) | 3.463 [3.432, 3.495] (20) | 19.491 [19.439, 19.543] (20) |
| rerank_p95_ms | 0.297 [0.285, 0.312] (20) | 0.293 [0.281, 0.307] (20) | 2.127 [2.092, 2.164] (20) | 2.373 [2.329, 2.415] (20) | 8.927 [8.770, 9.157] (20) | 9.105 [9.046, 9.165] (20) | 8.867 [8.756, 9.014] (20) | 18.567 [18.435, 18.719] (20) | 2.829 [2.795, 2.865] (20) | 8.867 [8.797, 8.944] (20) | 8.850 [8.758, 8.977] (20) | 3.087 [2.999, 3.202] (20) | 3.855 [3.810, 3.900] (20) | 21.359 [20.668, 22.147] (20) |
| write_p50_ms | 3.791 [3.703, 3.876] (20) | 4.244 [4.124, 4.367] (20) | 4.687 [4.574, 4.797] (20) | 4.527 [4.408, 4.647] (20) | 6.636 [6.492, 6.777] (20) | 7.073 [6.932, 7.208] (20) | 6.676 [6.530, 6.823] (20) | 6.730 [6.613, 6.855] (20) | 4.455 [4.355, 4.560] (20) | 6.697 [6.550, 6.844] (20) | 6.705 [6.559, 6.855] (20) | 4.354 [4.235, 4.474] (20) | 4.323 [4.202, 4.443] (20) | 7.892 [7.756, 8.033] (20) |
| write_p95_ms | 4.675 [4.424, 4.963] (20) | 5.204 [5.002, 5.434] (20) | 5.579 [5.447, 5.724] (20) | 5.517 [5.338, 5.708] (20) | 7.615 [7.395, 7.867] (20) | 7.975 [7.738, 8.250] (20) | 7.604 [7.375, 7.843] (20) | 7.874 [7.637, 8.113] (20) | 5.368 [5.090, 5.736] (20) | 7.669 [7.429, 7.933] (20) | 7.668 [7.435, 7.926] (20) | 5.253 [5.099, 5.424] (20) | 5.198 [5.008, 5.414] (20) | 9.265 [9.061, 9.485] (20) |
| storage_bytes | 2,883,539 [2,877,854, 2,889,367] (20) | 3,388,446 [3,382,199, 3,395,011] (20) | 5,354,796 [5,347,544, 5,362,119] (20) | 4,732,409 [4,725,221, 4,739,615] (20) | 8,244,729 [8,232,004, 8,259,254] (20) | 8,894,567 [8,872,962, 8,913,749] (20) | 8,231,122 [8,219,891, 8,243,323] (20) | 8,277,046 [8,245,770, 8,311,548] (20) | 2,648,847 [2,645,120, 2,652,561] (20) | 8,246,572 [8,234,518, 8,260,377] (20) | 8,233,670 [8,221,635, 8,247,724] (20) | 3,402,586 [3,398,295, 3,407,158] (20) | 3,422,656 [3,418,335, 3,427,153] (20) | 7,437,555 [7,432,093, 7,443,267] (20) |
| audit_completeness | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |

No finished seeds ran at the same time.

storage_bytes of a frozen run leaves out the shared store that it reads, which has 6,701,594 bytes, trajectories included.

## 10. Hypotheses

Some hypotheses predict no difference. Not detecting one does not prove there is none, so the verdict on them is contradicted or not contradicted.

**H1: supported.** Online, graph repeats fewer glossy slips than base (primary).

- online/graph minus online/base, repeated_slips: lower by 37.150, interval [-37.950, -36.250]

**H2: supported.** So do vector and flat, and all three memory variants in the frozen track.

- online/vector minus online/base, repeated_slips: lower by 37.150, interval [-37.950, -36.250]
- online/flat minus online/base, repeated_slips: lower by 37.150, interval [-37.950, -36.250]
- frozen/vector minus online/base, repeated_slips: lower by 37.900, interval [-38.650, -37.050]
- frozen/flat minus online/base, repeated_slips: lower by 37.900, interval [-38.650, -37.050]
- frozen/graph minus online/base, repeated_slips: lower by 37.900, interval [-38.650, -37.050]

**H3: supported.** Graph keeps matte success and steps within the margins.

- online/graph minus online/base, success_matte: identical in all 20 seeds
- online/graph minus online/base, steps_matte: identical in all 20 seeds

**H4: not contradicted.** No memory variant beats finish_rule: none has a detected gain in success rate or in repeated slips.

- online/vector minus online/finish_rule, success_rate: lower by 0.0100, interval [-0.014, -0.0062]
- online/vector minus online/finish_rule, repeated_slips: higher by 0.750, interval [0.500, 1.000]
- online/flat minus online/finish_rule, success_rate: lower by 0.0100, interval [-0.014, -0.0062]
- online/flat minus online/finish_rule, repeated_slips: higher by 0.750, interval [0.500, 1.000]
- online/graph minus online/finish_rule, success_rate: lower by 0.0100, interval [-0.014, -0.0062]
- online/graph minus online/finish_rule, repeated_slips: higher by 0.750, interval [0.500, 1.000]
- frozen/vector minus online/finish_rule, success_rate: identical in all 20 seeds
- frozen/vector minus online/finish_rule, repeated_slips: identical in all 20 seeds
- frozen/flat minus online/finish_rule, success_rate: identical in all 20 seeds
- frozen/flat minus online/finish_rule, repeated_slips: identical in all 20 seeds
- frozen/graph minus online/finish_rule, success_rate: identical in all 20 seeds
- frozen/graph minus online/finish_rule, repeated_slips: identical in all 20 seeds

**H5: not contradicted.** Graph, flat and vector tie: no detected difference in success rate or repeated slips, in either track.

- online/graph minus online/flat, success_rate: identical in all 20 seeds
- online/graph minus online/flat, repeated_slips: identical in all 20 seeds
- online/flat minus online/vector, success_rate: identical in all 20 seeds
- online/flat minus online/vector, repeated_slips: identical in all 20 seeds
- online/graph minus online/vector, success_rate: identical in all 20 seeds
- online/graph minus online/vector, repeated_slips: identical in all 20 seeds
- frozen/graph minus frozen/flat, success_rate: identical in all 20 seeds
- frozen/graph minus frozen/flat, repeated_slips: identical in all 20 seeds
- frozen/flat minus frozen/vector, success_rate: identical in all 20 seeds
- frozen/flat minus frozen/vector, repeated_slips: identical in all 20 seeds
- frozen/graph minus frozen/vector, success_rate: identical in all 20 seeds
- frozen/graph minus frozen/vector, repeated_slips: identical in all 20 seeds

**H6: not contradicted.** Without calibration, graph behaves like base: no detected difference in success rate or return.

- online/no_calibration minus online/base, success_rate: identical in all 20 seeds
- online/no_calibration minus online/base, return_mean: identical in all 20 seeds

**H7: supported.** Without finish, graph fails the matte check against base.

- online/no_finish minus online/base, success_matte: identical in all 20 seeds
- online/no_finish minus online/base, steps_matte: higher by 40.144, interval [39.874, 40.358]

**H8: supported.** Shuffled memory loses more than half of graph's reduction in repeated slips.

- share lost: 0.903
- online/shuffled_memory minus online/graph, repeated_slips: higher by 33.550, interval [32.000, 34.950]

**H9: contradicted.** Without recent history, or with a critic that uses return or risk only, graph is unchanged: no detected difference in success rate or repeated slips.

- online/no_recent_history minus online/graph, success_rate: higher by 0.0094, interval [0.0056, 0.013]
- online/no_recent_history minus online/graph, repeated_slips: lower by 0.700, interval [-1.000, -0.450]
- online/critic_return_only minus online/graph, success_rate: identical in all 20 seeds
- online/critic_return_only minus online/graph, repeated_slips: identical in all 20 seeds
- online/critic_risk_only minus online/graph, success_rate: identical in all 20 seeds
- online/critic_risk_only minus online/graph, repeated_slips: identical in all 20 seeds

## 11. Provenance and limits

**Interruptions.** None. Every seed was completed by the process that started it.

**Deviations.** Every seed, condition, metric and comparison in the config is reported here, and no seed is excluded. This program cannot detect any other deviation from the preregistration.

**Limits**

- Finish predicts the regime perfectly, so finish_rule is close to a ceiling. Whether a memory variant beat it is the verdict on H4 in section 10.
- Outcomes are nearly deterministic for a grasp and finish, and the friction window in which the two grasps differ is narrow.
- Calibration shows glossy cubes before the first block, so recovery can be immediate. Nothing explores later, so a run without calibration cannot learn that cautious works.
- With one object and one finish cue, graph and flat can reach nearly the same records.
- Cube z is left out of the context because it reveals the hidden cube size.

**Commands**

```bash
uv run python -m episodic_memory.evaluation.runner --config configs/eval_final.toml --final
uv run python -m episodic_memory.evaluation.report --config configs/eval_final.toml
```

A batch that finished no seed is not shown, unless it was the first.

**Hashes and versions**

- commit: a519b6aa588c457a56ff74004823320c747dd9dd
- started: 2026-12-29T05:03:48.504664+00:00
- config_sha256: 0dedbeeabf7fa7fbb2451e69c06134a9a6beb7bef2d2a5bf8d5ba5a8977b589d
- preregistration_sha256: 3514c51deae20215fc50dcf7b290adbdfdb8670b74fc7b9a3dc453d76cb372c7
- regimes_sha256: f2b2378a116f1be7ad8f517ee3412556ebc00efa93b401b1ed46d7e69376fc33
- frozen_store_sha256: f08b894ed9fab72191da9fe5bfc3e31d915e02214491e01275a5f06ed52dc96a
- source_sha256: 720fb0c297f1f5effabe39d9c4b4a4ce6e0b4f8e9ef490cab2f1d1dc71802ffd
- python: 3.11.16
- sqlite: 3.53.1
- episodic-memory: 0.1.0
- numpy: 1.26.4
- robosuite: 1.5.2
- mujoco: 3.3.0
- platform: Darwin-arm64
- bandwidth: 0.25
- bootstrap: 10000 resamples, seed 6001
- seed 3000, seed.json: f0a35773b8d43a69787baf2ddb251aacd01550df2e18f72b5c4cea01c1e5c5f4
- seed 3001, seed.json: 155217c66c5519063ede151c1aff42b78f7df3b5618d11387a3c548afdad673d
- seed 3002, seed.json: 2d5158441be84fd7fcd546c784d77e8388dcf17bbd321279a9e557bb18af44d2
- seed 3003, seed.json: 65f36344512cd82e2db1b6855389de15efe3a04b39599f2f616025cf7cf46a54
- seed 3004, seed.json: f10e016e28c94ab4e1148aac440519613dcd30420db197d7d13e3264bce239fa
- seed 3005, seed.json: bbe0a6d9ceeb28e6a55b5c90388d0bd76dd21bf2d06c06f34735ab4f0b9550c7
- seed 3006, seed.json: cfdb570cb7d21434b849fee2fd62d8be88bbc02a3b56f63b46a48920cc2fd77e
- seed 3007, seed.json: 2c8e42b35c74fef43918ab003357275fc1db6eb900dc581321f36c419be5fcdf
- seed 3008, seed.json: e12e278d374a7bac567ef299e9f0fcc7016da3aa90c5f641053d701d0170beac
- seed 3009, seed.json: 1ffc8beeb96e4354e457b097409d3b19514206dd11f969a9f529980e059c08ec
- seed 3010, seed.json: d2a040a9a4bd43ea4876a2fbb9b17e8c483d46b4c333120fe1a242ae2f0a88f3
- seed 3011, seed.json: e9906765ecc08fcff8a10105df58a921f6ab6e830ae499ddd027a5ccad1aca16
- seed 3012, seed.json: 22b61a309c0acc7900e4567bfd2753933aec3432c345a92500f502676774db03
- seed 3013, seed.json: 3edd741a93770d3c85b1ae7ffacf132a39891c147e7be89451df4f40f1a32e21
- seed 3014, seed.json: 75f7735b661fdbfadb2033b3f81f20725f61964a1fc07378c78fa5cc8720cd17
- seed 3015, seed.json: 325b17e30d23f9cd4b216bf95ed68a818ca9aaae3a5e7900ab8624dd251b75a7
- seed 3016, seed.json: 576418e55b8c8543e3b8b1cab94c962726fdab2607038a1a3f31d729514ac1c4
- seed 3017, seed.json: 35fdcf6341b6f3bff45988562953708ec5fd5c71d87c326a3bf056c33c3ea0a1
- seed 3018, seed.json: d778b0de052efca15ea00e483983a2f78b0a1486452515c667d92296bf1d96ee
- seed 3019, seed.json: e171fe71d966240681eb4ab2fe44ccb9e72bdbc8197a0ca20b6ca68d37d24471
