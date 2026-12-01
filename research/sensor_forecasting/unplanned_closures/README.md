# S5. First reports of unplanned motorway lane closures

[Study results and decision](RESULTS.md) · [Ten measured figures](S5_closure_timing.pdf) · [Registered protocol](PROTOCOL.md) · [Source access required for the forecasting comparison](DATA_REQUEST.md)

## Evidence

- `search_receipts.csv` contains 30 successful historical searches. `archive_index.csv.gz` retains derived facts and response and message-text digests. `record_version_checks.csv` records the separate permalink queries for the 24 selected IDs. Source pages were accessed for research on 1 December 2026. Research retrieval times are separate from historic incident clocks.
- `sample.csv`, `detectors.csv`, `sample_lock.json`, `detector_receipts.csv`, `detector_panel.npz`, `matched_windows.csv.gz` and `timing_summary.csv` document the original map-only analysis. The corresponding files under `coverage/` implement the explicitly secondary pre-period reporting screen. Original and screened sets use identical notice IDs. The `coverage/april_receipts.csv` includes every candidate screened, including those with no usable history.
- The normalized sensor panels include detector IDs, native quarter close and usable speeds in km/h. Missing or invalid speeds remain missing. The matched rows include the two reference speeds, the measured speeds at each quarter, outcome class, road and notice ID. Fields of the form `speed_a_+1` mean the speed at detector A in the quarter closing 15 minutes after the proxy decision.
- `timeline_example.csv` records source-specific times from a 1 December public timeline. `live_receipts.csv` and `live_item_versions.csv.gz` preserve the timestamps and digests of nine successful receipt checks during a bounded two-minute collection. Original mixed-source third-party XML and full HTML are not redistributed. `source_overlap_probes.csv` gives the status, dates and row counts for 42 independent WebTRIS availability requests.
- [Exposure chronology](EXPOSURE.md) and [verification receipt](verification.json) distinguish the historical and prospective evidence, and the primary and secondary analyses. All roads and dates used for these probes are development exposures.

## Offline replay

Run from this directory with Python, pandas, NumPy, SciPy, lxml and Matplotlib, preserving the surrounding repository. No cluster or API credentials are needed for offline verification.

```sh
python3 detector_audit.py
python3 screen_coverage.py score
python3 figures.py
```

For source reconstruction, provide a local cache and the fingerprinted `uk-sites.json` used in S4. The public data can change after collection, so compare downloaded response hashes with the deposited receipts. Execute source reconstruction in a copy of the study. Accessing the current RSS again produces new evidence.

```sh
python3 archive.py "$CACHE/queries" "$CATALOGUE"
python3 check_versions.py "$CACHE/by_id"
python3 detector_audit.py --collect "$CACHE"
python3 screen_coverage.py screen --cache "$CACHE" --catalogue "$CATALOGUE"
python3 screen_coverage.py collect --cache "$CACHE"
```

For a new bounded live intake demonstration, `python3 capture.py "$CACHE/live" --polls 3 --seconds 60` records exact bytes and receipt times. The `source_checks.py` script reads those receipts and probes road-sensor availability. The authorized official DATEX option in `capture.py` uses a supplied endpoint. The completed demonstration used public RSS.
