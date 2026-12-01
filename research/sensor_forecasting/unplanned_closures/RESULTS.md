# Do first reports of unplanned lane closures arrive early enough?

**S5 source and detector feasibility study · Tariq Qayyum · 1 December 2026**

## Publication decision

Defer a claim of improved 15–45 minute warning accuracy. The public archive made it possible to link actual lane-closure records to nearby motorway detectors. None of 24 selected records established when a recipient first had the displayed version. In the secondary analysis with 20 complete matched sets, zero report-time windows and one of 60 earlier clock-matched windows contained a new two-detector slowdown. Four report windows already had slow traffic at both detectors. The result identifies what the archived clocks can support. It leaves open the value of genuinely early dispatches.

## Source test

The S5 protocol was recorded at `432c166`. We searched the M1, M4 and M6 on every date from 25 May to 3 June 2026. Those 30 queries returned 2,446 rows and 1,801 distinct archive IDs. Some records recur on multiple query dates. Of the unique IDs, 73 met the active, unplanned, running-lane, direction and location requirements. We selected 24 by a fixed hash order and locked the pair assignments before scoring (`38426c8`). All 24 individual ID lookups returned exactly one body. Its digest agreed with the date-search body for each record. None supplied a contemporaneous subscriber receipt, and one of the sampled descriptions contained a field describing a previous reason. Repeating a lookup today cannot prove that an operator saw those words at the reported time. Calculations below use that clock only as a diagnostic proxy. [Registration](PROTOCOL.md) · [Archive](https://www.traffic-update.co.uk/archive/) · [Sample](sample.csv) · [Individual lookup evidence](record_version_checks.csv)

## Independent measurements

The rounded location pins mapped 23 of 24 notices to two distinct same-direction WebTRIS mainline detectors within three kilometres of the pin and 0.35–3 km of each other. At each location we compared the report clock with the same weekday and clock one, two and three weeks earlier. All controls were selected without regard to their eventual outcome. Each speed entered the analysis only at the close of its native 15-minute interval. Each detector's nighttime 85th percentile came from the preceding seven days. A new event required two clear and then two slow quarters per detector, with onsets no more than one quarter apart. Slow meant speed at or below 60% of the local reference. “Neither” includes clear, recovering and single-detector patterns. [Outcome implementation](detector_audit.py) · [WebTRIS](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)

The registered, purely map-based choice yielded only three complete report-plus-control sets. Once that result was known, we froze a secondary coverage rule (`c9fa88a`) using 13–19 April, before even the earliest matched control. Of 385 nearby candidate detectors, 212 met the predeclared April availability requirements. Changing 20 pair assignments and freezing them at `f4301c7` increased complete matched sets from three to 20. Both analyses retain all 24 sampled notice IDs. [Coverage rule](COVERAGE_CHECK.md) · [April receipts](coverage/april_receipts.csv) · [Frozen alternative pairs](coverage/sample.csv)

| Analysis at the displayed clock | Windows | New slowdown 15–45 min later | Already slow at both sites | Neither | Unverified |
|---|---:|---:|---:|---:|---:|
| Registered nearest pair, all mapped reports | 23 | 0 | 1 | 2 | 20 |
| April-qualified pair, all mapped reports | 23 | 0 | 4 | 17 | 2 |
| April-qualified reports with all three controls verified | 20 | 0 | 4 | 16 | 0 |
| Earlier weeks for those same 20 reports | 60 | 1 | 2 | 57 | 0 |

The distinction matters for an actual warning. On 26 May an M1 southbound breakdown was listed at 08:59. At the 09:00 proxy decision the two detectors measured 43.5 and 51.5 km/h. Their corresponding reference speeds were 103.0 and 104.5 km/h. Both were already below the slowdown threshold. These measurements do not date the original dispatch or establish what caused the slowdown. [Notice and detector mapping](coverage/sample.csv) · [Measured speeds](coverage/matched_windows.csv.gz)

For the 19 report-and-control sets that remained verifiable under all three clock alignments, shifting the report clock one hour earlier produced three apparent new report-window onsets, using the displayed time produced zero, and shifting it one hour later produced one. The equivalent 57 control windows yielded one, one and zero. No evidence qualified the hour-earlier clock as an operationally available warning time. These are sensitivity checks. The archive does not establish feed-wide activity or downtime, so these selected windows do not estimate network-wide recall, false-alert burden or improvement over S4. [Timing sensitivity](coverage/timing_summary.csv) · [Matched records](coverage/matched_windows.csv.gz)

## Can newer records close the gap?

A separate publicly visible M1 southbound timeline on 1 December documented a delay sign at 07:30, an explicit National Highways two-lane closure at 08:02 and the lifting of that restriction at 09:25. Assigning the lane information to the first sign would move it 32 minutes earlier than its own timeline entry. These facts come from a retrospective public timeline retrieved that day. During a separate two-minute prospective capture demonstration, nine successful RSS polls across M1, M4 and M6 yielded six changed entry versions and zero newly appearing IDs after startup. Changes in the content hash alone do not identify a new lane closure. The third-party feed combines operator, sign and traffic information. [Dated M1 timeline](https://motorways.me/m1/crash-j15-j14-southbound-1-dec-2026-1svkje9) · [Timeline receipt](timeline_example.csv) · [RSS receipts](live_receipts.csv) · [Source descriptions](https://motorways.me/about)

We checked two historically reporting sites on each pilot motorway. The six June 3 daily queries returned 576 quarter-hour rows. All 36 queries on six later dates (15 July, 15 August, 15 September, 15 October, 26 November and 1 December) returned HTTP 204 and no rows. National Highways reported a pause in monthly updates on 17 September. These observations apply to the six sites and dates queried. They prevent a matched cross-period comparison using these sources today. [Individual probes](source_overlap_probes.csv) · [WebTRIS service notice](https://webtris.nationalhighways.co.uk/Home/News)

## Research implication

The useful experimental unit is a **specific version of an unplanned closure message paired with a still-clear road section**. A first event timestamp and a final lane description can manufacture tens of minutes of apparent lead. The next comparison needs a historical subscriber archive or prospective original snapshots with independently recorded receipt clocks, and independent speed outcomes covering the same period. The NTIS specification documents that reconnecting sends the current event state and provides no historical event catch-up. A subscriber able to supply both events and raw detector measurements offers a practicable alternative during the WebTRIS pause. The original S4 result and the proposed S5 five-point recall gate stand. Until the source requirement is met, the calendar, native-field and incremental LLM arms have no confirmatory S5 scores. [Data requirements](DATA_REQUEST.md) · [NTIS data subscriptions](https://trafficengland.info/) · [NTIS specification §4.6.3](https://repo.datex2.eu/sites/default/files/NIS%20P%20TIH%20008%20NTIS%20DATEXII%20v8.pdf)

[Ten measured figures](S5_closure_timing.pdf) · [Figure-to-data index](figure_index.csv) · [Reproduction](README.md)
