# Direct sparse feature diagnostic

Run on 29 November 2026 after the pooled-tree diagnosis. The protocol specified one fixed penalty, three rolling development folds and all comparison arms before this run's aggregate scores. Every outcome was already exposed in prior development. [Protocol](PROTOCOL.md)

The direct head fits normalized weekly residuals with weighted median regression. Its correction is nonzero only when Qwen resolves a local role. The names arm has one coefficient. The roles arm adds the nine frozen role indicators. This isolates a direct sparse response path on top of weekly seasonal. Original first-notice features determine the corrected subset.

| Evaluation month | Weekly subway MAE | Roles subway MAE | Weekly bike MAE | Roles bike MAE | Equal-mode MAE reduction vs weekly |
|---|---:|---:|---:|---:|---:|
| March | 67.767849 | 67.791080 | 6.887046 | 6.897067 | −0.089897% |
| April | 80.883305 | 80.889273 | 7.454221 | 7.453082 | +0.003951% |
| May | 84.380687 | 84.381726 | 7.851440 | 7.853846 | −0.015936% |

Roles changed 338 bike predictions in March; 366 subway and 12 bike predictions in April; and 43 subway and 345 bike predictions in May, relative to the names-only arm. Thus a direct response path uses sparse features in several fits. The resulting accuracy changes are negligible or harmful. The feature-selection bottleneck alone does not account for a useful missed gain under this correction.

Training uses only earlier completed hours and purges recurring episodes shared with the evaluation. It also retains the original May purge in all three folds. Consequently the March/April populations differ slightly from earlier exploratory campaigns. The full row and incident counts are in the [scores](results/scores.csv). The strongest May bike comparator from the original study, native/cue boosting at 7.761818, also has lower error than this sparse correction.

The predictions and coefficients were frozen before computing aggregate errors. An independent check verified key uniqueness, finite forecasts, all network MAEs and that every untagged row exactly retained its weekly forecast. This is a development diagnostic, with no inferential superiority claim. [Coefficients](results/coefficients.csv) · [Fold counts and prediction hashes](results/receipt.json)

## Reproduce

~~~bash
root=research/alert_study/revised_hypothesis/sparse_correction
python "$root/run.py" "$CACHE" "$NOTICE_CACHE" "$root/results"
~~~

The run writes paired forecasts before scoring them. This checkpoint publishes the coefficients, hashes and all subgroup scores. The forecast archive is reproducible from the pinned source caches and published extraction shards.
