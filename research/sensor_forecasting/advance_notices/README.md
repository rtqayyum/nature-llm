# S3. Can advance roadworks notices improve motorway warnings?

We compared the local time-of-week schedule (S1), the previously frozen numerical and Qwen alternatives (S2), and new warning methods using genuinely earlier planned-roadworks records (S3). At an equal budget of 1,080 alerts, S1 warned of 120 of 1,084 independently observable slowdowns. The primary S3 method warned of 100. Its recall difference was −1.85 percentage points, with a paired 95% interval of −5.96 to +1.59. Defer a Nature Communications submission claiming S3 superiority. [Working paper and fourteen figures](S3_motorway_results.pdf) · [Individual vector figures, PNGs and plotting data](s3_figures.zip) · [Editable manuscript](manuscript.md)

## Results on four new corridors

| Method | Events warned | Recall | Verified false | Unverified |
| --- | ---: | ---: | ---: | ---: |
| S1 local time-of-week schedule | 120 | 11.07% | 899 | 61 |
| S2 numerical analogues | 118 | 10.89% | 900 | 62 |
| S2 analogues + Qwen on traffic conditions | 118 | 10.89% | 900 | 62 |
| S3 structured fields alone | 100 | 9.23% | 935 | 45 |
| S3 fields + literal text rules | 94 | 8.67% | 932 | 54 |
| S3 fields + Qwen on notice wording | 100 | 9.23% | 932 | 48 |
| S2 + S3 notices | 98 | 9.04% | 932 | 50 |

Each method used the same 116 detectors and quota. We assessed 24 area-months from January–June 2026. Useful warnings arrived 15–45 minutes before a two-detector slowdown, with a 30-minute median lead for S1 and S3. S3 gained 11 events that S1 missed and lost 31 that S1 warned about. The text and native-fields-only methods warned of exactly the same 100 events. The seven main methods were evaluated at three quotas, with six additional ablations at the primary quota. [Results by corridor and workload](results.csv) · [All monthly results](monthly_results.csv) · [Paired uncertainty](paired.csv) · [Gained and lost events](overlap.csv) · [Study decision](decision.json)

## Earlier information and the role of text

The 29 National Highways XML releases contain 47,400 national entries, counting repetitions between weekly releases. A total of 540 distinct works mapped to the four new corridors. Forecasts could borrow only from a snapshot whose actual object modification time, catalogue publication day and record publication time were available by the start of the forecast day. Works map to retained detectors on the same road within three kilometres of the native centre. We distinguish the initial published timestamp of an event from the first proven availability of each version. [Weekly archive receipts](sources/weekly_snapshots.csv) · [Linked full-version records](sources/linked_versions.csv.gz) · [Descriptions](sources/descriptions.csv.gz) · [National Highways catalogue](https://www.data.gov.uk/dataset/5b3267d8-4307-4eef-a9af-3a4c28224694/highways_agency_planned_roadworks)

Of 964 missed S1 events, 482 had an advance notice. Plans were active in 48.5% of event windows and 46.5% of verified event-free windows. In the previously exposed S2 areas, 93 of 241 missed S1 events had a qualifying notice. These earlier observations are reported separately from S3’s held-out performance. [New event-specific coverage](coverage.csv.gz) · [Earlier S2 coverage check](prior_coverage.csv.gz) · [Observable and event-free denominators](support.csv)

Qwen2.5-1.5B scored 757 distinct road-and-direction questions about 381 descriptions in both A/B label orders. It assigned at least 0.5 relevance to 754 queries. A post-outcome internal AI-assisted audit read a hash-selected sample of 32 before seeing their individual predictions. At the diagnostic 0.5 cutoff, Qwen agreed with 18 readings and the fixed literal rules agreed with 31. The primary forecast uses the continuous weights. [Qwen receipt and prompt](qwen_receipt.json) · [Both sets of raw logits](qwen_notice_logits.csv.gz) · [Blinded readings with their rationale](semantic_readings.csv) · [Audit counts](semantic_accuracy.csv)

## Figures and reproduction

The archive supplies each figure as a vector PDF and a high-resolution PNG with a numerical CSV. The figure index lists every caption. Figures 1–13 cover study support, source age, specificity, alert performance, geographic uncertainty, false and unverified alerts, changes in the events warned, workload sensitivity, lead time, ablations, precision–recall, a raw detector trace and coverage of S1 misses. Figure 14 reports the subsequent blinded text diagnostic. [Figure catalogue](figure_index.csv) · [Literature and design rationale](METHODS.md) · [Registration and exposure sequence](EXPOSURE.md)

Run from the repository root with Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and lxml. The full reconstruction operates in a temporary directory and uses the archived original Qwen outputs. It regenerated the frozen scores and actions in all 24 cohorts and verified 39 scientific output hashes.

```sh
python research/sensor_forecasting/advance_notices/reproduce.py --full
```

Individual warning and event ledgers include the cohort, section, model, quota and time. Detector traces and source URLs allow independent checks against original bytes. The normalized road panels and full decision arrays are archived. To regenerate the language-model logits, run `read_notices.py WEIGHTS CACHE` with the official GGUF in the model receipt and `llama-cpp-python==0.3.19`. To regenerate the figures and report, run `figures.py FIGURE_DIR` followed by `render_report.py FIGURE_DIR TEMP_DIR` from this directory with matplotlib, ReportLab and pypdf. [Issued warnings](issued.csv.gz) · [Distinct event ledger](events.csv.gz) · [Raw-version and two-detector examples](trace_examples.csv) · [Audited original speeds](trace_speeds.csv) · [Forecast lock](forecast_lock.json) · [Reproduction hashes](reproduction.json)
