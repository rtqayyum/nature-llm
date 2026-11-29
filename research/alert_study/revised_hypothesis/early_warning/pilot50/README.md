# Timing subway alert revisions against published train stops

This January–May 2026 NYC development study examined 50 previously selected incident groups. A reader mapped stopping instructions in 40 revisions. A train already showed the complete announced stopping pattern before all 14 restoration revisions and before 5 of 26 new instructions. The other new instructions first matched after the revision minute in five cases and stayed unobserved in 16. Fifteen of the 19 earlier matches were visible at the start of the window. In the 34 explicit stopping instructions alone, the corresponding earlier counts were 12/12 and 3/22. Track-only language can describe movements with unchanged station calls.

Seven directly witnessed changes to the same train's list of future stops matched the instruction across three incidents. The earliest witnessed change preceded one notice minute and followed two. In the other 37 mapped events the clock ordering of a matching edit is unknown. Both the notice and the train feed describe reported or predicted operations. Counts of passengers receiving a warning or switching modes cannot be inferred.

## Sample and evidence

The [sample freeze](https://github.com/rtqayyum/nature-llm/commit/744064061f826da5901569b0a8fe0a9b25d7548a) preceded the raw replay. The [measurement freeze](https://github.com/rtqayyum/nature-llm/commit/a3ed3c55a22f012d7444562f390b4483d228403a) fixed a single AI-assisted internal reader's 50 classifications, dated geometry and the train-conditioned forecast recipe before decoding the pilot feeds. Jan–May demand had been exposed in earlier development. The [supplementary parser comparison](EXTRACTOR_COMPARISON.md) was specified after viewing train coverage and before opening the new count errors. Candidate confirmation periods remain reserved.

| Question | Measured evidence |
|---|---|
| What changed in the official notice? | [All 50 pairs and earlier messages](notice_pairs.jsonl), [identifiers and strata](sample.csv), [reader's instructions and marker stops](readings.csv), [dated schedule paths](geometry.csv) |
| What could be seen in the train feed? | [Forty daily source digests](archive_sources.csv), [capture timestamps and hashes](captures.csv.gz), [eligible train stop sets](signatures.csv.gz), [50 event-level results](timing.csv), [first complete signatures](first_patterns.csv), [all seven edit intervals](edits.csv), [independent raw-byte checks](raw_audit.json) |
| Which outcomes and predictions were compared? | [125 linked station-hours from 32 incidents](marker_hours.csv), [coverage for all 50 incidents](marker_coverage.csv), [rolling folds](folds.csv), [paired forecasts](predictions.csv), [hashes](forecast_receipt.json), [monthly and pooled MAE](scores.csv), [all 100 parser outputs](qwen_versions.json) |
| Can an observation be traced through to counts? | [First directly witnessed event](trace/stations.csv), [26 assigned docks and individual dock totals](trace/docks.csv), [fare-record and trip-archive sources](trace/sources.json). Four complexes yielded 496 rail entries and 24 bike starts in the January 2 22:00 local hour. |

Coverage was 3,414 of 3,416 requested event–feed–minutes, with 3,413 usable producer times. In mapped cases, 29,705 consecutive same-train comparisons passed the filters. Distinct compared train identities summed within events numbered 1,090. The train sample includes alternate services following ordinary stop patterns. Its unit of analysis is an incident, and the minutes and trains within it are repeated observations.

## Forecast decision

The [post hoc single-incident omission check](incident_sensitivity.csv) records the within-incident change and the pooled change after leaving that incident out. Lower error with revised wording occurred in 11 of 22 rail incidents and 15 of 22 bike incidents.

The first fold trained on 29 station-hours from ten incidents in January–February. March, April and May supplied 28, 34 and 34 evaluation station-hours, respectively. Across those 96 hours from 22 incidents on 19 dates, switching only the available wording from the previous to the current notice lowered rail MAE from 122.0494 to 121.8163 and bike MAE from 19.5801 to 19.2216. The weekly baseline scored 83.8438 rail and 8.4583 bike. Adding rules yielded identical forecasts to current text. Adding Qwen changed the pooled errors to 121.4645 and 19.2211. The outcome-blind reader's localization is shared by all arms and conditions the diagnostic. The design contains no ordinary-hour negative sample, false-alarm operating point or independent confirmation.

**Publication decision, 29 November 2026.** Report the timing audit and the negative forecast benchmark. Defer a Nature Communications submission on an incremental passenger-warning or forecasting-superiority claim. The data do not justify a larger-model campaign. The [separate registered first-notice study](../../../may_validation/scores/README.md) and [alert exposure record](../../../EXPOSURE.md) retain their original interpretation.

## Reproducing the measurements

Use Python 3.12, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, gtfs-realtime-bindings 1.0.0, protobuf 6.33.5 and libarchive-c 5.3 with a system libarchive. The archived tables and forecasts can be scored with only numpy and the Python standard library. The [completed paper](../../../../../paper/nyc_alert_forecasting.pdf) puts these measurements alongside the registered May comparison. The following commands run from the repository root. Use a writable cache and output directory of your choice. File digests detect changes to public inputs. Run the forecast with one BLAS thread to reproduce the saved precision.

```bash
p=research/alert_study/revised_hypothesis/early_warning/pilot50
cache="$PWD/work/pilot50-cache"
out="$PWD/work/pilot50-reproduction"
mkdir -p "$out"
cp "$p"/{forecast_receipt.json,marker_hours.csv,marker_coverage.csv,folds.csv,predictions.csv,timing.csv,edits.csv,captures.csv.gz,signatures.csv.gz} "$out/"
python "$p/score_pilot.py" "$out"
python "$p/fetch_sources.py" "$cache" forecast
python "$p/select_sample.py" "$cache" "$out/sample.csv"
python "$p/fetch_sources.py" "$cache" geometry
python "$p/geometry.py" "$cache" "$out/geometry.csv"
python "$p/fetch_sources.py" "$cache" trains
python "$p/extract_captures.py" "$cache" "$cache/minutes"
python "$p/replay.py" "$cache/minutes" "$out"
python "$p/audit_edits.py" "$cache" --evidence-directory "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$p/forecast.py" "$cache" "$out"
python "$p/score_pilot.py" "$out"
python "$p/fetch_sources.py" "$cache" trace
python "$p/trace_counts.py" "$cache" "$out/trace"
```

The forecast script reads the committed, receipt-backed replay tables and parser outputs as fixed inputs. To regenerate the 100 adjacent-notice parser outputs, use `python "$p/extract_roles.py" "$cache/model" "$out/qwen_versions.json"` on a compatible Linux x86-64 CPU. It reuses 44 exact input keys from the verified first-notice shards and runs 56 new inferences with the frozen model and prompt. The clean rerun of the numerical forecast produced identical input, fold and prediction hashes. The original May first-notice scoring tables were also reproduced byte for byte.
