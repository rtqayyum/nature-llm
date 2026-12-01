# How much advance warning can motorway traffic provide?

Tariq Qayyum’s nature-llm forecasting study · Working manuscript · 1 December 2026

## Abstract

Can an operator warn of a sustained slowdown on a motorway section with no live detector feed? We compared remote traffic readings with a two-week record of the section’s previous slowdowns. Models were trained on Madrid, Greater Manchester and the West Midlands. We froze their forecasts before measuring May and June 2026 outcomes in Bristol and Slough. Across 684 corroborated slowdowns, the original reference warned of two. The development-selected local schedule warned of 37. A tighter schedule specified as a sensitivity analysis warned of 82 with 86 verified false alerts, compared with 88 for the reference. Combining local history with live traffic warned of 105 with 329 verified false alerts. The registered primary improvement in Bristol fell below its target. Two further regions had no published observations during their confirmation months. These results quantify the trade-off an operator would face and leave geographical confirmation open.

## Extra warnings and their cost

| Warning method | Warned / 684 | Recall | Verified false | Unverified | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original reference | 2 | 0.3% | 88 | 3 | 22.5 min |
| Live speed and flow | 6 | 0.9% | 92 | 0 | 30 min |
| Primary local schedule | 37 | 5.4% | 164 | 5 | 45 min |
| Tighter local schedule | 82 | 12.0% | 86 | 4 | 45 min |
| Local history + live traffic | 105 | 15.4% | 329 | 13 | 30 min |

All five methods faced the same events. A warning counted when it preceded an observable onset by 15, 30 or 45 minutes. Each onset could earn one hit. The tighter schedule issued 172 warnings. Of the 168 that could be checked, 82 were correct (48.8%). The combined method issued 447 warnings, with 105 correct among 434 verifiable warnings (24.2%). Accepting the more permissive registered setting increased that method’s count to 156 of 684, with 710 verified false alerts and 28 unverified.

## The forecasting question

Traffic4cast examined how sparse detectors can predict traffic on a road graph. Zhang and colleagues studied citywide traffic forecasting with a language model. Here an operator must choose when to warn a particular motorway section, without seeing its current speed. A useful warning must precede a verified event, and each false alarm consumes operator attention. The comparison asks what a short period of monitoring at the target section adds to that decision. [Neun et al.](https://proceedings.mlr.press/v220/neun23a.html) · [Zhang et al.](https://doi.org/10.1038/s41467-026-73610-2)

<!-- page -->

## Where the gains occurred

Bristol contributed 356 observable onsets on the scheduled network, and Slough contributed 328. The tighter schedule warned of 26 in Bristol and 56 in Slough. The combined method warned of 38 and 67 respectively. The aggregate false-alert count conceals a geographical difference. Switching from the reference to the tighter schedule increased verified false alerts from 6 to 58 in Bristol and reduced them from 82 to 28 in Slough.

![Recall and false alerts for the four scored region-months](warning_results.png)

Figure 1. Each point uses a threshold carried from development. The vertical dashed line marks 25 verified false alerts per 100 observable section-days. The figure shows the tighter schedule from the sensitivity analysis and the pre-specified history-plus-live comparison. The primary local schedule is reported in the table.

The primary schedule improved Bristol recall by 2.25 percentage points (descriptive 95% paired interval 0.00 to 6.57). The registered primary benchmark required at least five points there and a strictly positive lower bound. The live speed-and-flow model improved Bristol recall by 0.56 points (0.00 to 2.17). In a capacity-matched comparison with speed alone, both models warned of two Bristol events. Adding flow supplied little evidence of a transferable advantage by itself.

The tighter schedule’s pooled gain over the reference was 11.70 points (1.75 to 20.40). For the combined method it was 15.06 points (2.59 to 26.28). These are secondary comparisons. The combined method’s regional intervals included zero in both Bristol and Slough. At the same retrospective allocation of 90 verifiable warnings across the four months, ranking times by the local schedule caught 37 events, the combined score caught 23, and the reference score caught zero. This calculation uses future knowledge of which times can be verified and serves only to compare rankings.

One warning can be traced to individual detector observations. On 5 May, the primary schedule flagged the Bristol M4 B section at 15:30. At site M4/3839B, speed fell from 83.7 km/h at 15:30 to 48.3 at 15:45 and 35.4 at 16:00, below its 58.9 km/h threshold. M4/3847B corroborated the slowdown with a qualifying run beginning at 16:00. The recorded lead to the section onset was 15 minutes.

<!-- page -->

## Design, controls and verification

Earlier work selected a larger boosted model on three development regions. It warned of three of 156 observable February 2026 onsets in Slough at the original operating rule. Its smaller reference warned of seven. That exposed month motivated a question about operating thresholds and local history. Both original models reproduced all 40,320 archived February risk scores exactly. We carried their original thresholds into the new full-calendar-time replay.

Alternating five-kilometre sections were hidden in two complementary deployments. The reference sensor budget retained one third of eligible donor sites, rounded up. Donor readings came from the same motorway and direction within 15 km. The newest input interval began 15 minutes before issue. A site slowdown required two consecutive 15-minute speeds at or below 60% of its preceding week’s overnight 85th percentile, following two clear intervals. We required corroboration within the same section by neighboring detectors. The ground-truth and donor roles switched between deployments.

The speed-only and speed-plus-flow models used the same tree capacity and training regions. The historical method estimated section risk by time of week, adjusting for observable opportunities and shrinking sparse estimates toward the region’s profile. In Bristol and Slough it used 15–28 February. The combined score multiplied current model odds by the squared ratio of local to regional historical odds. Development chose the schedule for the main historical arm and this weight for the live comparison. The tighter schedule required two consecutive quarters below its reset level before another warning. All online rules enforced a minimum hour between warnings in a section.

We selected thresholds from region-held-out development scores, then replayed them on every quarter before checking outcome availability. The main allowance was 0.25 verified false alerts per observable section-day. The tighter and more permissive settings used development allowances of 0.10 and 0.50. Paired intervals used 1,000 resamples of sections and circular two-day blocks. Independent policy replays, hidden-input perturbations and eight detector runs checked the scoring and signal timing. Historical archive timestamps do not establish live delivery latency.

## Independent confirmation and publication decision

We registered Leeds and Southampton for July and August, with April commissioning and unchanged model parameters. Across 81 Leeds and 52 Southampton sites, all forecast-month source counts were zero. The July requests returned only preceding June observations. National Highways reported a pause in updates. The combined rule issued 440 warnings during those months. All were unverified, leaving recall, precision and the verified false-alert rate unmeasurable.

Defer a Nature Communications submission on transferable warning performance. Local history yielded more timely warnings in the two measured regions, with a substantial difference in false-alert burden by region. Confirmation requires linked donor and outcome observations for the registered summer sites. A retrospective replay with restored donor data would require a new forecast freeze before inspecting its target outcomes. The archived forecasts preserve what the available feed would have produced.

Data and code. [Study, protocols, source receipts and measured tables](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/more_warnings) · [Original external study](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/external_warning) · [National Highways WebTRIS](https://webtris.nationalhighways.co.uk/api/swagger/ui/index) · [Service notice](https://webtris.nationalhighways.co.uk/Home/News) · [Madrid traffic archive](https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico)
