# Can advance roadworks notices improve motorway warnings?

Tariq Qayyum’s nature-llm forecasting study · Working manuscript · 1 December 2026

## Abstract

Motorway operators have a limited number of warnings they can issue. Does knowing the agency’s published roadworks plan help them warn of more slowdowns 15–45 minutes in advance? We compared a local time-of-week schedule (S1), numerical traffic matching with an optional language model (S2), and S3, which adds time-stamped roadworks records and asks Qwen to interpret their wording. We froze the forecasts before scoring 1,084 independently observable slowdowns in 24 corridor-months. At 1,080 warnings per method, S1 caught 120 slowdowns, S2 caught 118 and S3 caught 100. S3’s recall difference from S1 was −1.85 percentage points (paired 95% interval −5.96 to +1.59). Native fields alone caught exactly the same 100 events as S3. A dated plan was available for half the events S1 missed. Its presence provided little separation between event and event-free windows.

| Method at the primary quota | Hits / 1,084 | Recall | Verified false | Unverified |
| --- | ---: | ---: | ---: | ---: |
| S1 local schedule | 120 | 11.07% | 899 | 61 |
| S2 numerical traffic matching | 118 | 10.89% | 900 | 62 |
| S2 numerical matching + Qwen | 118 | 10.89% | 900 | 62 |
| S3 structured notice fields | 100 | 9.23% | 935 | 45 |
| S3 fields + literal text rules | 94 | 8.67% | 932 | 54 |
| S3 fields + Qwen (primary) | 100 | 9.23% | 932 | 48 |
| S2 + S3 notice information | 98 | 9.04% | 932 | 50 |

<!-- page -->

## Data and forecast design

The test covered the M25 in Surrey and Essex, the M6 in Cheshire and the M62 in Merseyside during January–June 2026. A map-only selection supplied 116 detectors and 24 directional five-kilometre sections with no detector IDs shared with the earlier UK experiments. Each model received a 14-day local commissioning period in December 2025. In deployment, local readings on the target section were hidden. A slowdown required two consecutive low-speed quarters at two neighbouring detectors following previously clear traffic, using 60% of the preceding week’s overnight reference as the threshold. There were 381,156 verifiable section-quarters. Each credited warning matched one event.

We retrieved 29 dated National Highways XML files containing 47,400 national records across releases, with repeat appearances included. Of these, 540 distinct work identifiers mapped to the four test corridors. Each day used the latest snapshot available at local midnight. Both the end of its catalogue publication day and its recorded object modification timestamp had to have passed. The individual record also had to be public. The native features were the motorway, mapped works centre, planned start and end, and expected delay. We retained an original source hash for each version. A matching work centre could be up to three kilometres from a sensor. Planned works can extend beyond a centre point.

S1 schedules warnings from local historical risk. S2 retrieves the 72 most similar local traffic situations, using lagged remote measurements, with an optional correction from the S2 checkpoint. S3 adjusts section risk using the works expected in the next 15–45 minutes. Qwen2.5-1.5B read 381 distinct descriptions for 757 road-and-direction queries in both answer orders. The primary maximum adjustment multiplied odds by four. All methods shared the same operator quota and one-hour cooldown. The registered comparisons included three workloads, a fields-only arm, a rule reader, fixed S1 times, seven-day-delayed access and timing sensitivities. Forecast arrays and actual issued warnings were frozen before target scoring.

[Study design and exact feature definitions](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/advance_notices) · [National Highways works catalogue](https://www.data.gov.uk/dataset/5b3267d8-4307-4eef-a9af-3a4c28224694/highways_agency_planned_roadworks) · [National Highways WebTRIS](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)

<!-- page -->

## What the notices added

An eligible version was visible before 531 of the 1,084 slowdowns. Of the 964 events missed by S1, 482 had an advance notice overlapping the exact onset. On the earlier, already exposed S2 roads the corresponding count was 93 of 241 misses. Focusing on verifiable 15–45 minute forecast windows in the new experiment, planned works were active in 48.5% of positive windows and 46.5% of event-free windows. A large number of available notices therefore translated into a small difference in how often an alertable event followed.

S3 newly caught 11 events and lost 31 that S1 had caught. All four corridors had fewer hits under S3. At the half, primary and double workload, the S1/S3 hit counts were 63/58, 120/100 and 163/151. The median useful lead was 30 minutes for both at the primary quota. Holding S1’s issue times fixed brought S3 to 114 hits. Delaying access to notices by seven days yielded 100. Changing the primary notice strength from four to two yielded 111, and increasing it to eight yielded 98. Across all observable quarter-hours, S2 with Qwen had average precision 0.114 compared with 0.079 for S1. This ranking improvement produced no increase in hits at the fixed operational budget.

Qwen assigned at least 0.5 relevance to 754 of 757 notice-direction queries. In a post-outcome check, one internal AI-assisted reader assessed 32 hash-selected queries before seeing their individual predictions. The literal rules agreed on 31 and Qwen agreed on 18. All 14 queries read as irrelevant were called relevant by Qwen. In the first registered S3-only example, two anticlockwise M25 detectors verified a slowdown at 06:30 on 29 April after a 05:45 warning. The original works notice named the clockwise carriageway. The hit is genuine under the scoring rule. The notice offers no direct explanation of that opposite-direction event.

## Publication decision

The preregistered large-gain criterion required ten additional recall points, a positive lower paired bound, a gain in all four corridors and no increase in false or unverified alerts. S3 missed that criterion. Defer the Nature Communications submission on an S3 superiority claim. The upper interval endpoint of +1.59 points is well below the target. The geographic and time-block intervals are descriptive for these corridors.

<!-- page -->

## Scope, reproducibility and related work

This experiment evaluates scheduled roadworks and one frozen Qwen reader. An incident dispatch, a first lane-control activation or an observed work start would provide a different signal. Scheduled work can be delayed or rescheduled. Broad centre-point matching can link both carriageways, and complete closures can remove detector observations. We counted such unverifiable warnings explicitly. Model choices for S2 were made on other roads, including some later calendar months. The held-out test is geographic and retrospective. Archive timestamps support as-of availability of the notices. Actual driver delivery and the causal effect of any work were outside the measurement.

Two thousand paired resamples retained sections across months and resampled circular two-day blocks within each corridor-month. We independently replayed 32,996 location choices at three workloads and verified 144 hidden/future traffic perturbations. Original XML and detector bytes were rechecked for a trace in each corridor. One pair of simultaneous events can have the same section and start quarter. Event ordinals preserve separate identities during paired inference. The forecast and issued-alert files were fixed before this reporting correction. [Code, source receipts, forecasts, results and exposure record](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/advance_notices)

Zhang et al. compare traffic model variants across datasets and illustrate prediction against observation. The geographic comparisons and individual trace here apply that design to distinct warning events. [Nature Communications (2026)](https://doi.org/10.1038/s41467-026-73610-2)

Karim and Adeli evaluate freeway incident algorithms through detection rate, false alarms, time and portability. Our operational plots report the corresponding advance-warning measures. Pesti and Brydia examine mobility and queue-warning evaluation in actual work zones. Their study motivates checking the availability of work notices against observed traffic. [Journal of Transportation Engineering (2003)](https://ascelibrary.org/doi/10.1061/%28ASCE%290733-947X%282003%29129%3A1%2857%29) · [Transportation Research Record (2017)](https://doi.org/10.3141/2617-07)

Saito and Rehmsmeier explain precision–recall evaluation for rare positives. Figure 11 uses that approach on observable quarters. Figures 1–13 correspond to the registered study questions. Figure 14 reports the subsequent text-reading diagnostic. [PLOS ONE (2015)](https://doi.org/10.1371/journal.pone.0118432)
