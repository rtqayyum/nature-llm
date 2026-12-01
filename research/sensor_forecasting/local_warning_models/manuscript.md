# When and where to warn of motorway slowdowns

Tariq Qayyum’s nature-llm forecasting study · Working manuscript · 1 December 2026

## Abstract

Can a language model warn of more motorway slowdowns when an operator can issue only a fixed number of alerts? We tested two changes. The first ranked road sections from similar past traffic conditions and added a risk adjustment from Qwen2.5-1.5B. The second allowed the operator to move a warning to a different time. We used two weeks of earlier local observations for commissioning, then froze predictions before measuring outcomes in four new English regions. In Kent and Sheffield, the Qwen-assisted method and the classical time-of-week schedule both caught 27 of 112 observable slowdowns. In Leicester and Preston, adaptive timing with numerical traffic analogues caught 33 of 203, compared with 47 for the fixed schedule. Adding Qwen to adaptive timing reduced the count to 26. The two registered comparisons failed to establish a large gain over the classical schedule.

## Selecting the section at the same warning times

Every method issued 350 alerts at identical times in April and May in Kent and Sheffield. Each had the same historical commissioning sample and could use the most recent permitted remote traffic readings. For every successful alert, the verified onset fell 15–45 minutes after issue.

| Method | Warned / 112 | Recall | Verified false | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Remote-speed persistence | 7 | 6.3% | 209 | 134 |
| Qwen alone | 7 | 6.3% | 309 | 34 |
| Logistic regression | 12 | 10.7% | 311 | 27 |
| Gradient-boosted trees | 12 | 10.7% | 323 | 15 |
| Numerical traffic analogues | 26 | 23.2% | 271 | 53 |
| Proposed analogues + Qwen | 27 | 24.1% | 269 | 54 |
| Classical local schedule | 27 | 24.1% | 322 | 1 |

The proposed method caught 15 more events than the logistic and boosted controls, a 13.4-point difference in recall. It caught the same 27 events as the strongest classical comparator. Its 53 fewer verified false alerts were accompanied by 53 additional unverifiable alerts. Counting every unverifiable alert as false gives both methods 323 unsuccessful alerts. All 27 hits were in Sheffield. The common schedule offered just one warning time that could reach any of the 19 Kent onsets.

<!-- page -->

## What happened when warning times could move?

Only 33 of the original 350 issue times had a verifiable onset in any section 15–45 minutes later. The classical schedule reached 27 of those 33. Even perfect section selection at those times could add only six hits, or 5.4 percentage points of overall recall. We therefore registered a separate timing experiment in Leicester and Preston in March and April. Each method retained a daily quota totaling 288 alerts. An adaptive policy used the present risk and a value learned from the commissioning fortnight for saving an alert until later that day.

| Method in Leicester and Preston | Warned / 203 | Recall | Verified false | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Fixed local schedule | 47 | 23.2% | 237 | 4 |
| Fixed times, numerical analogues | 47 | 23.2% | 224 | 17 |
| Fixed times, analogues + Qwen | 40 | 19.7% | 231 | 17 |
| Adaptive timing, local schedule | 31 | 15.3% | 218 | 39 |
| Adaptive timing, numerical analogues | 33 | 16.3% | 194 | 61 |
| Adaptive timing, analogues + Qwen | 26 | 12.8% | 207 | 55 |

Adaptive numerical timing moved 255 of the 288 warnings. It gained five events the fixed classical schedule missed and lost 19 that the schedule caught. Just 41 of its alert times had an observable onset within reach anywhere, compared with 63 under the fixed schedule. Its recall difference was −6.9 points (paired 95% interval −17.9 to +1.5). Its successful alerts had a median lead of 45 minutes compared with 30 for the fixed schedule. Under adaptive timing, Qwen added four hits in Leicester and lost 11 in Preston relative to the numerical method.

![Comparison of working methods across the two external experiments](comparison.png)

Figure 1. The two panels contain different sets of roads and events. Within each panel, every method spends the same total number of alerts. Points in the right panel show the effect of moving the issue time for each risk score.

<!-- page -->

## What improved, and at what cost?

The earlier Bristol and Slough study supplied 684 verified onsets. Learning a tighter schedule from two weeks of section history increased the number warned from 2 to 82, with 86 verified false alerts versus 88 for the original tree and a 45-minute median lead. This sensitivity result motivated stronger local baselines. Its false-alert cost varied by region. These four region-months were exposed before the present model comparison and served as development data.

A different operating rule produced a narrower gain on the fresh Kent and Sheffield data. Allowing warnings at any time, with each method’s threshold fixed in development at a 0.25 false-alert allowance, the numerical analogue and the schedule each caught 22 of 112. The analogue produced 39 verified false and zero unverifiable alerts, compared with 54 false and one unverifiable alert for the schedule. This is a 27.8% reduction in verified false alerts at the same hit count. They shared 21 of the 22 events and had a 45-minute median lead. Adding Qwen caught 17 with 66 verified false alerts. In a retrospective ranking comparison with exactly 88 verified false alerts per method, numerical analogues and the hybrid each caught 26 and the schedule caught 25.

## Design and interpretation

Across two complementary deployments, we hid whole five-kilometre sections and allocated one third of eligible remote detectors. At forecast time the newest donor interval began at least 15 minutes before issue. Each qualifying event required two clear intervals, then two intervals at or below 60% of the preceding week’s overnight reference speed, corroborated by a neighboring detector on the same section. We matched one warning to each credited event. Missing verification is reported separately. Archive timestamps establish measurement time. They leave actual feed delivery latency unknown.

The classical schedule estimated a section’s time-of-week risk, partially pooled toward regional risk. The proposed numerical model retrieved 72 historical opportunities on the same section with similar clock time, remote speed, trend and volume. The Qwen variant adjusted its odds from a standardized traffic summary. We evaluated 196 possible summaries with both label orders and froze the logits. Logistic regression using exactly the four summary categories caught 8 of 112 events, compared with 7 for direct Qwen. Our result applies to this frozen, zero-shot 1.5B checkpoint and these structured inputs. Nearest-neighbour traffic prediction and citywide LLM forecasting provide relevant precedents. [Smith et al.](https://doi.org/10.1016/S0968-090X(02)00009-8) · [Zhang et al.](https://doi.org/10.1038/s41467-026-73610-2)

Two thousand paired resamples retained sections across months and resampled circular two-day blocks. For the first test, adding Qwen to the numerical model gained one event, +0.9 recall points (0.0 to +3.8). For the second test, its incremental effect under adaptive timing was −3.4 points (−21.2 to +13.0). Keep the local schedule as the benchmark. Defer a Nature Communications submission claiming a transferable LLM advantage.

A future study could use the first published versions of incident and lane-closure notices. First measure how many missed onsets had a notice on the relevant road and direction at least 15 minutes beforehand, alongside notice frequency during event-free periods. Where that coverage exists, compare the schedule, the schedule with structured notice fields and the schedule with those fields plus LLM-extracted text at equal alert quotas on fresh roads. [National Highways data services](https://nationalhighways.co.uk/about-us/our-responsibilities/keeping-you-informed-about-your-journey/)

Data and methods. [Protocols, frozen forecasts, results and reproduction instructions](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/local_warning_models) · [National Highways WebTRIS](https://webtris.nationalhighways.co.uk/api/swagger/ui/index) · [Official Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [Earlier warning study](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/more_warnings)
