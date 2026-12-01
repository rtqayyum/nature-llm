# S4. Choosing motorway warnings under a fixed alert budget

The study asks whether eight weeks of local observations and a weekly warning allowance buy useful advance warning of corroborated motorway slowdowns. A second test asks whether remote live traffic or a frozen Qwen correction improves an already commissioned seasonal schedule. The primary comparisons, new roads, dates and thresholds were registered before downloading the external observations. The development and external data sets have separate forecast locks, result tables and exposure records in this directory.

[Working paper](manuscript.md) · [Report with thirteen figures](S4_motorway_warning_study.pdf) · [External decision](results_external/decision.json) · [External workload and performance](results_external/totals.csv) · [Paired contrasts](results_external/paired.csv) · [Hindsight bounds](results_external/expanded_ceiling_posthoc.csv) · [Exploratory full-week replay](results_external/full_clock_totals.csv)

## Evidence and inputs

- [Registration](PROTOCOL.md), [exposure chronology](EXPOSURE.md) and [pre-scoring interpretation checks](DIAGNOSTICS.md).
- [Map-selected detector inventory](sources/inventory.csv), individual daily-report receipts under `sources/` and exact normalized quarter-hour panels under `observations/`. The site map is the national catalogue fingerprinted in the earlier [acquisition code](../motorway_month/acquire.py). Each receipt contains the public URL, site ID, response size, returned rows and SHA-256 of the original response. The normalized panels keep speed, volume, quality and presence by detector and quarter. Overlapping warm-up dates occur in multiple downloads.
- [External forecast lock](lock_external.json) and [development forecast lock](lock_development.json). Every file under `forecasts_external/` contains the published warning locations, actual issue quarters and original reservations for eleven methods at three budgets. Quarter zero is the start of the local calendar month. All five-kilometre sections are directional. Source civil timestamps follow the archived WebTRIS convention.
- [External event-level records](results_external/events.csv.gz) and [issued warning records](results_external/issued.csv.gz). Outcomes come from corroboration by at least two eligible mainline detectors in the target section. At issue, each separately masked target uses remote detectors. The archive supplies no real-time data delivery receipt.
- [External visibility audit](audit_external.csv) and [figure-to-data index](figure_index.csv). All figure coordinates are derived from the published CSV tables and warning records.
- [Reproduction receipt](reproduction.json). An offline replay matched 62 files byte for byte, including both forecast locks, all 32 monthly action files, both sets of result tables and the figure report. Each of the 708 raw source responses matched its recorded digest.

## Reproduction

Run from this directory with Python, NumPy, pandas, SciPy, scikit-learn, threadpoolctl, lxml and Matplotlib. All operations below can use repository-local data. The Qwen correction is the existing frozen lookup for 196 reachable sensor states from S2. Its checksum is embedded in each forecast lock. Issuing warnings uses this table directly.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 issue_forecasts.py development
python3 issue_forecasts.py external
python3 diagnostics.py development visibility
python3 diagnostics.py external visibility
python3 evaluate_warnings.py development
python3 evaluate_warnings.py external
python3 diagnostics.py development ceilings
python3 diagnostics.py external ceilings
python3 allocation_bound.py
python3 full_clock.py
python3 figures.py
```

To rebuild normalized panels from the public API, supply a directory containing the fingerprinted `uk-sites.json` and an output cache to `python3 study_data.py CATALOGUE_DIRECTORY RAW_CACHE`. For audit or replication, retain the deposited source receipts when a provider revises historical records. The committed locks and normalized panels identify the version actually scored.
