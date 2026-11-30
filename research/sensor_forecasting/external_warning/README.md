# Do motorway warning investments transfer to a new region?

**External result and publication decision, 1 December 2026.** The development comparison selected the larger boosted model. On geographically separate Slough-area motorways in February 2026, it warned of 3 of 156 observable slowdowns and issued 38 false alerts. The reference warned of 7 with 60 false alerts, and increasing sensor coverage warned of 6 with 32. The selected investment met the false-alert allowance. Its measured recall did not reach the required gain over the reference and logistic models. Defer a Nature Communications submission on a transferable investment advantage.

[Download the manuscript as a PDF](motorway_warning_study.pdf) · [Editable manuscript](manuscript.md) · [Full-size vector figure](warning_tradeoff.pdf) · [Source data and four-region analysis](../motorway_month/README.md)

## Comparison at fixed operating thresholds

| Strategy | Development hits / 753 | External hits / 156 | External false alerts | External false alerts per 100 observable section-days |
| --- | ---: | ---: | ---: | ---: |
| Smaller reference model | 10 | 7 | 60 | 16.21 |
| Extra sensors | 14 | 6 | 32 | 8.65 |
| Different placement, same budget | 10 | 0 | 1 | 0.27 |
| Larger model, selected in development | 25 | 3 | 38 | 10.27 |
| Logistic regression | 8 | 1 | 12 | 3.24 |
| Time of week | 0 | 0 | 0 | 0.00 |

One observable section-day is 96 eligible issue quarters. There were 370.06 such days. The allowance of 25 false alerts per 100 section-days and the minimum useful gain of five recall points were study choices. The paired recall difference for the selected model was −2.56 points against the reference (descriptive 95% interval −20.00 to +5.78) and +1.28 against logistic regression (−3.26 to +6.38). The external month is now exposed. Using it to select extra sensors would require fresh evidence for a claim about that new decision.

## What the data establish

The 638 development episodes were deduplicated across nearby sensors and section boundaries. The prediction experiment required corroboration inside each hidden five-kilometre section. The resulting 753 development section onsets can include different sections affected by one moving slowdown. The external target came from 48 eligible detectors, with 156 observable section onsets in 14 of 15 sections and 129 on the M25. The two complementary deployments use six and 13 remote sensors for the reference and 11 and 25 for the expanded design. A distinct clock-time replay let every warning advance the cooldown even when its outcome would later be unavailable. The selected model issued 42 alerts, including three verified hits, 38 false alerts and one unverifiable alert.

[Registered protocol](PROTOCOL.md) · [Development operating points](development_operating_points.csv) · [External metrics](external_metrics.csv) · [Paired uncertainty](paired_recall_intervals.csv) · [Cases per section](external_case_support.csv) · [All-hour replay](calendar_time_metrics.csv) · [External decision](external_decision.json)

## Provenance and reproduction

[External design commit](https://github.com/rtqayyum/nature-llm/commit/cee4bc4f059fab1e6070bdbd69020d04a0c02e59) · [Investment and thresholds frozen](https://github.com/rtqayyum/nature-llm/commit/1ba7181c79b43c14a8e58340e6369ee072aaa256) · [All external forecasts frozen before scoring](https://github.com/rtqayyum/nature-llm/commit/4909b891c2ec5de7d084a6e8b257e30d9ede1136) · [Exposure record](EXPOSURE.md)

The February scores cover 15 sections × 2,688 issue times for each model. The six archived score arrays, exact outcomes and warnings allow direct paired comparisons. An independent calculation reread all 69 original WebTRIS reports and checked 231,840 raw site-quarters including the January baseline. It reconstructed every primary onset and every issued warning. [Forecasts](forecasts) · [Source receipts](external_sources.csv) · [Event matches](event_matches.csv.gz) · [Issued warnings](issued_warnings.csv.gz) · [Audit receipt](external_audit.json)

To repeat external scoring offline, use a working copy and Python 3.12 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. Run the following in this directory.

```bash
mkdir -p /tmp/motorway-warning
cp observations/road_panel_slough_area.npz /tmp/motorway-warning/
python evaluate.py /tmp/motorway-warning
```

For a full source audit, use `python external_sources.py /tmp/motorway-warning --frozen-map`, followed by `python replay_audit.py /tmp/motorway-warning`. To refit the published study, first run `python ../motorway_month/archive.py restore /tmp/motorway-warning` and then `OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python models.py development /tmp/motorway-warning`. Recreate the external scores with `OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python models.py predict /tmp/motorway-warning`. Scripts write regenerated study files beside their source. The external normalized fields were archived from National Highways WebTRIS for the chosen study sites. Speed is in km/h. The external panel SHA-256 is 341038a62bf0d889a41f9cb9d3e271fddef74f7b1d7450fcfb2a52267116c8ce. [National Highways WebTRIS](https://findtransportdata.dft.gov.uk/dataset/webtris-traffic-flow-api)
