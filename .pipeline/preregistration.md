# Preregistration: M6 evaluation

**Status.** Written before the rehearsal and before any final seed was simulated, scheduled or looked at. It is frozen by hash together with `configs/eval_final.toml` and committed before the final runs. With `docs/plans/v1-plan.md` it is the amendment record for `docs/design.md`. The numbers in `configs/eval_final.toml` are binding; this file explains them.

## 1. What had been seen before this was written

**No hypothesis below is blind.** Each had been looked at on at least one tuning seed.

**Sources.** The M3 figures and the M5 success counts are in committed artifacts. The M5 margins, all M6 trial results, the statement that repeats gave the same outcomes, and the trial bandwidth selection are developer reports without a saved log. The ablation results come from a later statement by the implementer to the lead, from memory.

- **M3** fixed the regimes: 100 held-out trials per cell gave glossy standard 0/100, and 100/100 in the other three cells.
- **M5**, seed 1060, 8 online attempts, with a test bandwidth of 0.5: `vector`, `flat`, `graph` and `finish_rule` all succeeded 8 of 8, `base` 4 of 8. The memory variants made identical choices, with override margins of 1.205 to 1.238 against the threshold of 0.08.
- **M6 trial runs** of the whole pipeline: seed 1061, 3 attempts per block (12 online per run), bandwidth 0.25, a 64-record store. They were repeated several times with the same outcomes, so they count as one observation:
  - Online, `base` repeated 6 glossy slips; `vector`, `flat`, `graph` and `finish_rule` none.
  - In the frozen track each memory variant repeated 1. The three were identical in outcomes in each track.
  - All six ablations were seen by the implementer:

    | Ablation | Seen on seed 1061 |
    |---|---|
    | `no_finish` minus `base` | matte success identical, 40 more matte steps |
    | `no_recent_history` minus `graph` | success and repeated slips identical |
    | `shuffled_memory` minus `graph` | 5 more repeated slips; share of the reduction lost 0.833 |
    | `no_calibration` minus `base` | success and return identical |
    | `critic_return_only`, `critic_risk_only` minus `graph` | success and repeated slips identical |

- **Small file-handling checks** on seeds 1060 and 1061, 8 runs per seed without the ablations and 1 attempt per block. Their outcomes were not reported to the lead.
- **Bandwidth trial** on seeds 1060 and 1061: 0.25 selected, with median support 4.05. The real selection came later (section 6).

**Order of events.** This rests on the accounts of the lead and the implementer; no log shows it, including the temporary change in item 4.
1. The predictions H1 to H9 and the two matte margins were written in the M6 brief, after M5 and before any M6 trial.
2. The implementer wrote the numeric rules of section 4 into the report code before the first M6 trial. This is the implementer's account.
3. The lead adopted those rules unchanged after that trial had been run, but before receiving its results. The verdict words were set at the same time. The brief heads that section "before QA and before any M6 run"; that means before any run with the real M6 seeds, and this list is the more exact account.
4. One outcome led to a temporary change: H8 was made undefined for a single seed, then changed back. No threshold, rule, budget, margin, seed or condition was changed because of an outcome, and nothing was added to break ties.

The rehearsal on seed 1040 comes after this text and before the final runs, so its results will also have been seen. They change nothing here. If something in this file had to change, the user would decide, and the change would be disclosed.

## 2. Design

- **Seeds:** 3000 to 3019, 20 paired seeds. The unit of analysis is one run: one seed under one condition and track.
- **Schedule:** 80 attempts per run in four blocks of 20: matte, glossy, matte, glossy. Within a seed, every condition gets the same poses, order and cube size.
- **Calibration:** 64 attempts per seed, 8 per family per finish, simulated once and replayed into every calibrated run, including `base` and `finish_rule`. Each family rotates its three variants 3, 3 and 2 times per finish.
- **Online track, 11 conditions:** `base`, `finish_rule`, `vector`, `flat`, `graph`, and six ablations of `graph`: `no_finish`, `no_recent_history`, `shuffled_memory`, `no_calibration`, `critic_return_only`, `critic_risk_only`.
- **Frozen track, 3 conditions:** `vector`, `flat`, `graph`.
- **Size:** 17,600 online, 4,800 frozen and 1,280 calibration attempts: 23,680 in total.

## 3. Primary claim

Online, `graph` minus `base`, paired by seed. **Supported only if all three hold:**

| Metric | Rule |
|---|---|
| `repeated_slips` | upper 95% limit below 0 |
| `success_matte` | lower 95% limit at least -0.05 (2 of 40 attempts) |
| `steps_matte` | upper 95% limit at most +5.0 control steps |

- A **repeated slip** is a glossy online attempt labelled `slip_during_lift` when the run's records already held an earlier glossy slip. Calibration slips count as earlier slips. So in calibrated online runs practically every online glossy slip counts as repeated, even the first one online. In the frozen track the records include the shared store, so every glossy slip there counts as repeated too. `no_calibration` starts without records, so its first slip does not count and it can score one lower than `base` for that reason alone.
- The two matte margins were proposed by the lead, because the plan asks for a matte check without giving numbers. **The user approved them on 2026-12-28, before the rehearsal:** at most 5 percentage points of matte success lost, and at most 5 extra control steps on average. As the table says, the limits of the intervals must meet them, not only the means. Return is not used for the matte check: on matte, cautious took about 40 more steps in M3 but lost only 0.004 return.
- Margins are compared with a tolerance of 1e-9 for rounding.

## 4. Hypotheses

Limits are those of the paired 95% intervals. H1 is only the first of the three conditions in section 3, so H1 can be supported while the primary claim fails.

| | Prediction | Holds when |
|---|---|---|
| H1 (primary) | `graph` repeats fewer glossy slips than `base` | online, `repeated_slips`: upper limit below 0 |
| H2 | so do the other memory variants, in both tracks | the same for online `vector` and `flat`, and frozen `vector`, `flat` and `graph`, all against online `base` |
| H3 | `graph` keeps matte success and steps | online: `success_matte` lower limit at least -0.05 and `steps_matte` upper limit at most +5.0 |
| H4 | no memory variant beats `finish_rule` | every memory variant, both tracks: `success_rate` lower limit at most 0 and `repeated_slips` upper limit at least 0 |
| H5 | `graph`, `flat` and `vector` tie | every pair, both tracks: 0 inside the limits for `success_rate` and `repeated_slips` |
| H6 | `no_calibration` behaves like `base` | 0 inside the limits for `success_rate` and `return_mean` |
| H7 | `no_finish` cannot tell the regimes apart | it fails at least one H3 matte check against `base` |
| H8 | `shuffled_memory` loses most of the benefit | `(shuffled - graph) / (base - graph)` over mean `repeated_slips` above 0.5; undefined if `graph` has no reduction. It compares means and has no interval |
| H9 | recent history and either critic term alone make no difference | `no_recent_history`, `critic_return_only`, `critic_risk_only` against `graph`: 0 inside the limits for `success_rate` and `repeated_slips` |

**Verdict words.** H1, H2, H3, H7 and H8 are "supported", "not supported" or "undefined". H4, H5, H6 and H9 predict no difference, and not detecting one does not prove there is none. They are "not contradicted", "contradicted" or "undefined", never "supported".

**Ties.** A tie between `graph`, `flat` and `vector`, and with `finish_rule`, is likely. It will be reported as "identical in all 20 seeds" or "no difference detected", never as a win or as proof of equality. If `graph` loses to `flat`, the report says so.

## 5. Statistics

- Percentile bootstrap over seeds: 10,000 resamples, generator seed 6001, two-sided 95%. Paired differences drop a seed if either side is undefined, and the number of seeds is printed.
- An interval without spread is marked. It shows no variation between seeds, not certainty.
- **Every metric and comparison outside section 3 is secondary**, including H2 and H4 to H9. H3 holds the two matte conditions of the primary claim. There is no correction for multiple comparisons, so a secondary difference is weaker evidence than the primary claim, even where the report words it as a gain or a loss.
- **Graph against flat.** For each track the report prints "graph beat flat on ..." or "graph lost to flat on ..." for each of `success_rate`, `repeated_slips`, `return_mean` and `steps_matte` whose interval excludes 0. Otherwise it prints that graph did not beat flat. This is uncorrected and secondary: 4 metrics in 2 tracks give 8 chances of a difference.

**Metrics**, all reported for every run, whatever the result:
- **Success:** `success_rate`, `success_matte`, `success_glossy`, `success_block_1` to `success_block_4`
- **Glossy failures:** `repeated_slips` (primary), `repeated_slips_block_4`, `glossy_failures`, `attempts_to_recovery`, `recovery_censored_blocks`
- **Return and effort:** `return_mean`, `return_matte`, `return_glossy`, `steps_matte`
- **Decisions:** `override_rate`, `correct_override_rate`, `harmful_override_rate`, `false_veto_rate`, `abstention_rate`
- **Evidence:** `retrieval_precision`, `failure_recall`, `success_recall`, `evidence_count`, `evidence_weight`, `filled_weight`
- **Cost and audit:** `rerank_p50_ms`, `rerank_p95_ms`, `write_p50_ms`, `write_p95_ms`, `storage_bytes`, `audit_completeness`

Their definitions are in section 6 of `.pipeline/briefs/M6.md` and in `evaluation/metrics.py`.

**Comparisons**, all paired by seed, first minus second:
- **Online:** every other condition minus `base`; `vector`, `flat` and `graph` minus `finish_rule`; `graph` minus `flat`, `flat` minus `vector`, `graph` minus `vector`; every ablation minus `graph`.
- **Frozen:** `vector`, `flat` and `graph` minus online `base` and minus online `finish_rule`; the same three pairs among the memory variants.

## 6. Bandwidth

Chosen once on seeds 1000 to 1009 (640 attempts), by leave-one-out prediction from vector evidence only. A value is eligible if the median support from same-family, same-finish records is at least 4.0; the lowest Brier score wins.

| h | Median support | Brier score |
|---|---|---|
| **0.25** | 4.03 | 0.0000 |
| 0.5 | 6.03 | 0.0003 |
| 0.75 | 6.54 | 0.0198 |
| 1.0 | 5.63 | 0.0659 |
| 1.5 | 4.62 | 0.1343 |

**0.25 is the lowest value in the grid and only just meets the support rule.** Outcomes are nearly all-or-nothing, so the Brier score mostly measures evidence leaking in from the other finish, which grows with h. All five values were eligible, so here the edge of the grid decided. A smaller value might have scored equally well, but could have failed the support rule. The grid and the rule were not changed.

**Low support is a real limit at this value.** In 88 of the 640 predictions (14%) the executed candidate's total support was below 3, the critic's minimum. Such a candidate cannot win. Memory falls back to the base choice for low support only if no candidate has enough, or if another candidate wins and the base choice itself lacks it. The 14% is therefore not a forecast of the fallback rate. It also comes from vector evidence: `flat` and `graph` can gather less support from the same records, and real runs hold a different number of records. `abstention_rate` reports all fallbacks, including those for margin and conflict.

## 7. Budgets

- All memory modes: at most 16 records and a total weight of 8.0 per candidate, each record weighing at most 1.
- `flat` and `graph` share the same 8 nearest records and may add up to 8 more at a factor of 0.25. `vector` takes the 16 nearest at full weight, so before the cap its total can reach 16, against 10 for `flat` and `graph`. It may therefore gather support more easily. Actual counts and weights are reported.
- Critic, unchanged since M4: `base + 0.7 * return - 0.9 * risk`; support at least 3 for the winner and the base choice; margin at least 0.08; fallback if `sqrt(p(1-p)/support)` exceeds 0.25, checked for the winner only. Each remembered return is clipped to between 0 and 1 before averaging.

## 8. Frozen track

- One read-only store of 320 calibration records: seeds 1010 to 1014, 64 each, 40 per family per finish. Every choice is marked `calibration`; no memory was used to build it.
- SHA-256: `f08b894ed9fab72191da9fe5bfc3e31d915e02214491e01275a5f06ed52dc96a`, checked before and after every seed.
- `vector`, `flat` and `graph` read this store only. A run's own attempts go to its own database and are never retrieved.
- These runs have no calibration of their own and start with an empty recent history, which then grows from their own attempts.
- `base` and `finish_rule` use no memory, so their online runs serve as the comparison here too.

## 9. Exclusions, failures and stops

- No seed, run or attempt is excluded for its outcome.
- An interrupted seed is set aside, kept, listed in the report, and run again from the start under the same schedule.
- A fault in the code during the final runs stops the evaluation, and the user decides. So does a changed store hash or an incomplete audit.
- Finished seeds are never run again. The one exception is a seed whose files were damaged by a power cut (section 11): it is set aside, listed in the report as interrupted, and run again.
- After the freeze commit no file in `src/` or `configs/` changes until the final runs are complete. Afterwards only `report.py` may change, and any such change is disclosed.

## 10. Limits to keep in mind when reading the result

**The task**
- The regime is nearly deterministic: M3 found 0/100 or 100/100 in every cell. Intervals may have no spread.
- Only 1 of 45 glossy settings qualified in the sweep, and its friction lies about 2% above the calculated holding limit. The result says little about other settings.
- Finish predicts the regime perfectly, so `finish_rule` is close to a ceiling. The evaluation can show memory learning that rule, not improving on it.
- Standard and cautious differ in both lift speed and dwell, so the effect cannot be assigned to one of them.
- Some slips close to the height limit may be labelled drops. `glossy_failures` counts every glossy failure, whatever its label.

**The method**
- Calibration covers glossy before block 1, so `attempts_to_recovery` may be near 0. `no_calibration` cannot recover either, because nothing explores.
- Evidence is restricted to the candidate's own family in every memory mode, including `vector`.
- The cube's height is left out of the context, because it reveals the hidden cube size. This departs from "cube position" in the design. Gripper width is in it but carries no information, because it was the same before every attempt in the ten matte resets measured.
- `graph` fills through typed links. Successes share one outcome node and failures are split by type, so filling tends to add records like the leading outcome of the nearest ones. Records are filled in order of the number of links they share with the nearest records, then by distance. Links of different kinds count separately, except that a failure's outcome link and failure-type link count as one. That exception was fixed in M4, before any memory result.
- `shuffled_memory` permutes outcomes at retrieval only. The database keeps the true ones, and graph links still follow the true ones.
- Whether an override was correct or harmful is judged by the paired `base` run at the same attempt. This relies on attempts not depending on earlier ones, tested in M5 on three cases.

**The measurements**
- Latency depends on this machine and its load. Final seeds that overlapped in time are listed from recorded clock times, which a clock change could make wrong.
- `storage_bytes` of frozen runs leaves out the shared store; its size is given separately.
- `report --check` compares bytes. Another machine or NumPy build may differ in the last digit; this is untested.

## 11. Operating rules

- `artifacts/m6` is not cleaned, moved or edited once the rehearsal has run. Git ignores its databases, so it is backed up after the final runs. Two exceptions, both recorded in `.pipeline/changes.md`: removing a stray file that a check names as belonging to no decision, and renaming a seed damaged by a power cut to `seed-N.interrupted-K` if it is not in git history.
- Python, SQLite and packages are not updated until all seeds are done.
- The freeze commit is never amended or rebased. `scripts/freeze.sh --check` runs after it and before the first final run.
- The gate runs on the same machine and in the same clone, which must not be a shallow one.
- iCloud sync of the Desktop folder is off during the runs. It was off when checked on 2026-12-28.
