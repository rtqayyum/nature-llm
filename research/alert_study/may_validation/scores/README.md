# Completed May Qwen validation

On 28 November 2026, the returned extraction archive from UAEU job 3126016 passed the exact-input, representative-notice, source-code, published-shard and generation-receipt checks. All 96 shards covered 8,310 distinct inputs linked to 9,050 originals. The weights, runtime and prompt identities matched the registered quantized Qwen2.5-7B configuration. Slurm accounting supplied by the researcher recorded COMPLETED, exit 0:0 and elapsed 02:36:44. That elapsed time covers the extraction job. Forecast fitting and scoring ran in the analysis environment.

Both Qwen forecast arms were frozen before their errors were computed. They use the registered boosted-tree head, shared text and rule inputs, chronological training and paired population. All 46,621 May station-hours have both measured outcomes and weekly lags. Extraction retained local Qwen role assignments on 390 rows. Eighty incidents across 30 dates supplied disjoint extracted roles at two retained stations, giving 160 rows for the exchange sensitivity. These counts describe extraction output under the deterministic verifier.

## Operator-access comparison

| Forecast | Subway MAE, entries | Bike MAE, departures |
|---|---:|---:|
| Weekly seasonal | 84.380687 | 7.851440 |
| Native/cue boosted model | 84.653627 | 7.761818 |
| Full-text boosted model | 84.821623 | 7.767103 |
| Full text plus rule names and roles | 84.821623 | 7.767103 |
| Above plus Qwen station names | 84.821623 | 7.767103 |
| Above plus Qwen station roles | 84.821623 | 7.767103 |

The Qwen arms matched the full-text predictions exactly at saved ten-decimal precision in both modes. All exchanged-role forecasts also matched the corresponding original-role forecasts. The same equality held in the registered lag-free sensitivity.

Against the controls fixed from April (weekly for subway and full text for bikes), the full Qwen arm produced a **−0.261278% equal-mode reduction in MAE**, a small increase in error. The descriptive seven-day paired block interval was **−0.567955% to +0.013114%**. Subway reduction was −0.522555%, and bike reduction was 0%. Roles versus names was 0% with a zero-width empirical interval because every paired forecast was identical. Removing the pre-registered parser-audit cases and linked rows gave −0.241507% against fixed controls, with interval −0.544335% to +0.029152%. Three-day blocks gave −0.261278% with interval −0.653059% to +0.042628%.

May selects weekly seasonal for subway and native/cue boosting for bikes as practical comparators for a later study. That selection uses May outcomes. The lag-free sensitivity also showed zero incremental effect of roles and substantially higher error than its station/hour-of-week median baseline. [All natural-unit errors](mae.csv) · [All paired contrasts](contrasts.csv) · [May-selected controls](may_selected_controls.csv)

## Verification and publication decision

A second complete fit reproduced all four prediction files and the forecast receipt byte for byte. An independent calculation from paired errors reproduced the primary point estimate and seven-day interval. The interval describes this May panel. The data supply one-city development evidence under timely operator access to counts.

**Decision on 28 November 2026.** Close the registered superiority study with a null incremental role result. Defer a Nature Communications submission based on either the completed transfer campaign or this alert method. The current evidence supplies no predictive gain from the registered role features. A larger-model campaign or independent-city accuracy campaign would require a revised, testable design and new development evidence. The completed evaluation, source joins, extraction records and null results are preserved for reporting and reuse.

The text review and timing audits explain limits of the forecast task. They do not by themselves establish why the fitted models ignored the role features. A separate mechanism investigation could examine feature prevalence, tree split selection and short-lived instructions. Those explanations remain hypotheses.

## Reproduce

Use the pinned source inventories and source-cache layout in the [protocol](../README.md). The [forecast receipt](../qwen_forecasts/receipt.json) records all extraction and prediction hashes.

```bash
root=research/alert_study/may_validation
python "$root/freeze_qwen.py" "$CACHE" "$NOTICE_CACHE" "$root/qwen_forecasts"
python "$root/score_frozen.py" "$root/qwen_forecasts" "$root/scores"
```

The published predictions and the frozen panel suffice to replay the scoring. The archive's SHA-256 is `fabb1c491fb75789d59c203259d3fbd9a082c0b40ae05296f6cf4c857578be74`.
