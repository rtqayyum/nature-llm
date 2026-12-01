# Early warning on motorway sections without live target measurements

May and June 2026 supplied 684 corroborated slowdowns around Bristol and Slough. A schedule learned from two weeks of earlier local observations warned of 82 with 86 verified false alerts at its tighter registered setting. The original reference warned of two with 88 false alerts. Adding live traffic to local historical odds warned of 105, with 329 false and 13 unverified alerts. The primary development-selected schedule warned of 37 and missed the predeclared Bristol improvement. The geographical confirmation of the combined method could not be scored because the source supplied zero July or August records across the 133 Leeds and Southampton sites. Defer a Nature Communications submission on a transferable warning advantage. [Working paper](motorway_warning_followup.pdf) · [Editable text](manuscript.md)

## Evidence

| Question | Archived material |
| --- | --- |
| What was fixed before testing? | [Initial protocol](PROTOCOL.md), [development choices](development.csv), [model hashes and rules](development_lock.json), [exposure record and commit sequence](EXPOSURE.md) |
| Did historical records and live data help at the same sites? | [Regional metrics](regional_metrics.csv), [all monthly operating points](monthly_metrics.csv), [paired recall intervals](paired_intervals.csv), [equal-warning-count diagnostic](equal_warning_count.csv) |
| How did the false-alert trade-off change? | [Alternative settings, lead times and denominators](sensitivity_summary.csv), [secondary paired intervals](sensitivity_intervals.csv) |
| Can individual warnings be checked? | [One row per issued warning at each primary policy](issued.csv.gz), [one row per eligible onset per arm](events.csv.gz), [traces to raw detector records](source_examples.csv), [coverage](coverage.csv), [audit](audit.json) |
| Can the experiment be reproduced? | [Normalized observations](observations/), [frozen scores](forecasts/), [hashes](forecast_lock.json), [National Highways receipts and selected donors](sources/), [Bristol map](bristol_inventory.csv) |
| What happened in independent confirmation? | [Protocol](confirmation/PROTOCOL.md), [forecast hashes](confirmation/forecast_lock.json), [source-window audit](confirmation/availability.csv), [checks on both API hosts](confirmation/host_checks.csv), [issued warnings](confirmation/issued.csv.gz), [undefined accuracy results](confirmation/decision.json) |

The tighter schedule increased Bristol’s verified false alerts from 6 to 58 while reducing Slough’s from 82 to 28. Its pooled 45-minute median lead refers to successful warnings. The combined method warned of 38 of 356 Bristol slowdowns and 67 of 328 Slough slowdowns, with a 30-minute pooled median lead. Every comparison uses a full calendar clock. Unverified warnings appear as a separate category. For the prospective threshold policy, target observability is used only after issuing. The common-count ranking diagnostic uses the future observation mask and is retrospective.

`issue_slot` and `onset_slot` count 15-minute intervals from 00:00 on day one of the cohort in the agency’s source clock. The newest donor interval starts one quarter before issue. A blank lead, recall, precision or verified false rate means its denominator or supporting observations were absent. Pessimistic calendar false rates count each unverified issuance as false. June source observations also provide the eligible part of the July donor reference week. August provided no donor reference observations.

## Reproduce from the repository

Use Python 3.12 with NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, joblib and threadpoolctl. The paper additionally uses Matplotlib, ReportLab and the DejaVu fonts. From the repository root, run the commands below in a working checkout. These operations regenerate results in their study directories.

```bash
study=research/sensor_forecasting/more_warnings
cache="$PWD/work/motorway_warning_followup"
mkdir -p "$cache"
python research/sensor_forecasting/motorway_month/archive.py restore "$cache"
cp research/sensor_forecasting/external_warning/observations/road_panel_slough_area.npz "$cache/"
cp "$study"/observations/*.npz "$study"/confirmation/observations/*.npz "$cache/"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$study/experiment.py" develop "$cache"
python "$study/experiment.py" predict "$cache"
python "$study/experiment.py" predict "$cache" --confirmation
python "$study/score_results.py" "$cache"
python "$study/score_results.py" "$cache" --confirmation
python "$study/sensitivity_report.py" "$cache"
python "$study/render_paper.py"
sha256sum -c "$study/reproduction_checksums.sha256"
```

A replay from an empty cache reproduced all 27 [checksums](reproduction_checksums.sha256), including both sets of frozen forecast arrays, the warning and event ledgers, principal results and the PDF.

The forecast pipeline and the archives are sufficient for an offline scoring replay. The confirmation arrays preserve the data available at collection, including the all-missing forecast months. Raw-source audits additionally need the catalogue and zipped API replies. The catalogue digest is specified in the original [acquisition code](../motorway_month/acquire.py). The National Highways API lists the sites at [the catalogue endpoint](https://webtris.nationalhighways.co.uk/api/v1.0/sites). With that file in the cache as `uk-sites.json`, run `sources.py` once per phase and then `audit_new.py` with the same cache, adding `--confirmation` for the summer phase. `confirmation_availability.py` counts raw rows inside the forecast windows and checks both published hosts. Source re-acquisition verifies the archived site receipts and flags different archive vintages. [WebTRIS update notice](https://webtris.nationalhighways.co.uk/Home/News)

## Publication decision

The spring evidence supports a practical comparison between a short local monitoring campaign and remote-only warnings. The registered primary Bristol gain fell short. The 440 subsequent combined warnings were all unverifiable. A transferable operational claim requires independently observed donor and target records with known dates and an operator-acceptable regional false-alert cost. A later backfill can verify the archived missing-input forecasts. A reconstruction that also restores donor measurements needs its own forecast freeze before target scoring.
