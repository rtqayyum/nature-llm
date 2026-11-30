# Can more sensors improve congestion warnings on unmonitored roads?

A Madrid test of sensor placement and model capacity.
Tariq Qayyum’s nature-llm forecasting study · Working manuscript · 1 December 2026

## Abstract

A transport operator can add sensors, move them, or run a larger forecasting model. Which change helps detect the start of congestion on roads that have no live readings? We compared all three choices on separate streets and dates in Madrid. Of 55,497 eligible site-level forecasts, 30 preceded a new high-load episode. At a common 5% false-positive rate, the 157-sensor reference and the placement chosen on calibration streets each detected one of the 30. Using 313 sensors or a larger boosted model detected zero. A logistic regression using the original 157 sites detected five. The episode count and the number of false warnings limit any investment recommendation.

## Question and design

Traffic4cast evaluated 15-minute citywide congestion-class predictions from sparse detectors in London, Madrid and Melbourne. We ask whether a forecasting team can choose among three investments on development streets and obtain the expected gain on streets it has never monitored. Each alternative had the same targets, dates and forecast horizon. [1]

Madrid publishes a local road-load index derived from vehicle flow and occupancy. We defined onset as an increase to at least 70 on the 0–100 scale after two readings below 70. At an issue time of 16:45, for example, the model could see other roads through 16:30 and had to predict a new high reading at 17:00. The city archive supplies the outcome. Measuring queues, driver delay or live data latency would require separate observations. [2]

We selected 48 well-represented streets from the July 2024 map before accessing evaluation outcomes. Each contributed four spatially separated target monitors. A fixed name-based split assigned 24 streets to fitting, eight to calibration and 16 to evaluation. We excluded donor sites on the designated streets, cross-street mentions and sites within 150 m of a designated monitor. We also separated donor sites by at least 75 m. The resulting 1,565 eligible donor sites supplied budgets of 79, 157 and 313. Only donor-street readings entered the forecast features.

The fitting period was August 1–14, with 44 onsets in 117,521 eligible site-quarters. Calibration used August 15–21, with seven onsets in 20,656. Evaluation used August 22–31. The protocol and, subsequently, the calibration choice and all nine sets of predictions were recorded in Git before evaluation accuracy was computed.

<!-- page -->

## Results on unseen streets

All 16 evaluation streets contributed measurements. Sixty of 64 designated sites contributed at least one eligible forecast. Only six sites on five streets recorded the 30 qualifying onsets. Nine of the ten days contained an onset. Seven episodes stayed high in the following quarter-hour, among 55,109 eligible forecasts for that outcome.

| Forecast design | Sensors | Recall at 5% FPR | True alerts* | False alerts* | Actual FPR* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time of week | 0 | 3.3% | 0 | 1,960 | 3.53% |
| Smaller model, map placement | 79 | 3.3% | 1 | 6,541 | 11.79% |
| Reference, map placement | 157 | 3.3% | 2 | 4,485 | 8.09% |
| Learned placement | 157 | 3.3% | 2 | 6,173 | 11.13% |
| Extra sensors, map placement | 313 | 0.0% | 0 | 5,488 | 9.89% |
| Larger boosted model | 157 | 0.0% | 1 | 3,629 | 6.54% |
| Larger model with Chronos | 157 | 0.0% | 2 | 4,514 | 8.14% |
| Random placement | 157 | 6.7% | 1 | 1,855 | 3.34% |
| Logistic regression | 157 | 16.7% | 4 | 2,679 | 4.83% |

FPR is the fraction of negative cases that received warnings. The common 5% comparison interpolates on each model’s evaluation ROC curve. Asterisks mark counts and rates obtained by carrying each model’s calibration threshold forward. These are retrospective warning decisions on archived records.

The calibration comparison favoured learned placement. It detected two of seven onsets at the common false-positive rate, versus one for the reference or larger model and zero for extra sensors. It replaced 18 of the 157 reference sites. On evaluation streets its recall difference from the reference was 0.0 percentage points, with a descriptive 95% paired interval of −6.0 to 0.0. Extra sensors and the larger model each differed by −3.3 points, with intervals of −13.3 to 0.0 and −13.1 to 0.0. The logistic control differed by +13.3 points, with an interval of 0.0 to 35.8.

At the calibration-selected warning threshold, learned placement issued 6,173 false warnings for two correct warnings. The reference caught the same number with 4,485 false warnings. The logistic control caught four of 30 with 2,679 false warnings. With seven sustained onsets, the reference, learned placement, extra sensors and larger model each had zero recall at a common 5% FPR.

One example can be traced to the source. On August 22, Torrelaguna monitor 10833 recorded load 20 at 16:30, 8 at 16:45, 98 at 17:00 and 99 at 17:15. All nine methods missed this onset at their calibration thresholds. The companion data identify all 30 onsets and the corresponding warnings.

<!-- page -->

## Interpretation and publication decision

For Madrid in August, a placement rule selected from seven events did not improve on the geographic reference. More sensors and more model capacity also failed to improve recall at the agreed operating point. The logistic model’s higher observed recall makes it an essential comparator in the next study. Six sensors supplied all the events, and one supplied nine. These data cannot establish which investment will work on another road network or how much that investment would cost.

**Decision.** Defer a Nature Communications submission based on this pilot. The broader scientific question is whether an agency can predict, before deployment in a new metropolitan area, which investment will detect more sustained slowdowns at a tolerable false-warning burden. A convincing answer needs comparable speed measurements, multiple networks, and an operational threshold fixed before evaluation.

We verified a practical route to that test. On one development day, Madrid’s M30 records provided 25,236 quarters with positive speed and observed flow from 268 monitors. On October 1, 2025, eight sampled M602 sites in Greater Manchester yielded 768 quarters with speed and volume. Three of eight sampled M6 sites in the West Midlands yielded 285. The other five sampled M6 records had no paired speed and volume that day. These measurements establish source availability for selected roads. Independent-city forecasting accuracy and field costs remain unmeasured. [2, 4]

## Analysis details and availability

The geographic rule greedily covered target locations from a map. The learned placement pooled associations between remote readings and subsequent onsets by distance and direction, conditional on period, day type and a reference reading on fitting streets. Both boosted models used the same geographic and lagged measurements. They contained 455 and 7,320 fitted tree nodes, respectively. The supplementary model also used two-step quantiles from a frozen Chronos-Bolt Tiny with 8,652,672 parameters. It processed 134,236 donor windows. Its training-corpus overlap with Madrid is unknown. [3]

We retained urban readings with a normal quality flag, positive integration count and in-range load. All eligible non-onsets counted as negatives, including already-busy periods. We used 500 paired resamples of streets and circular two-day blocks. One resample had no positive events, leaving 499 for the intervals. The raw archive replay reproduced both endpoint counts and all nine integer warning totals. Perturbing all target histories and contemporaneous or future donor readings left the ordinary graph inputs unchanged at three checked issue times on all 64 designated test sites.

## Sources and accompanying materials

[1] Neun et al. Traffic4cast at NeurIPS 2022. Proceedings of Machine Learning Research 220, 251–278. [Study](https://proceedings.mlr.press/v220/neun23a.html)

[2] Ayuntamiento de Madrid. July monitor locations, August 2024 traffic archive and municipal field definitions. [Historical data](https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico)

[3] Amazon. Chronos-Bolt Tiny, frozen revision a0e552d. [Model card](https://huggingface.co/amazon/chronos-bolt-tiny)

[4] National Highways. WebTRIS Traffic Flow API. [Site and report definitions](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)

[5] Project archive. [Protocol, forecasts, tables and source audit](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/madrid)
