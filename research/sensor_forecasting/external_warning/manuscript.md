# Can a motorway warning strategy transfer to a new region?

An external test of sensor placement, sensor coverage and forecasting model size

Tariq Qayyum’s nature-llm forecasting study · Working manuscript · 1 December 2026

## Abstract

Transport agencies can add road sensors, change their locations or improve their prediction model. We tested whether a choice made on three networks would give useful advance warning on a fourth. We used measured motorway speeds to identify sustained slowdowns confirmed by two detectors. A month-long census found 112 such episodes in Madrid, 213 in Greater Manchester and 313 in the West Midlands. For the warning experiment we hid whole motorway sections and evaluated forecasts 15–45 minutes before onset. The three development regions selected the larger boosted model. In the preregistered February 2026 test around Slough, it warned of three of 156 observable section onsets and issued 38 false alerts. The smaller reference model warned of seven and issued 60 false alerts. Both stayed inside the prespecified allowance. The selected upgrade failed to demonstrate the required recall improvement in the new region.

## The decision before deployment

A forecaster can rank roads by predicted risk, but a traffic operator must decide which measurements and model to use before observing future incidents. Traffic4cast established a benchmark for estimating citywide congestion from sparse detector inputs. Zhang and colleagues studied a language-model framework for urban traffic flow. Here the decision is different. A fixed investment and warning threshold must transfer to geographically separate roads, and every issued warning has to be counted. [1, 2]

The development sample covered the M-30 in Madrid in August 2024 and six motorways in two English regions in September 2025. We selected locations from public maps before measuring the monthly outcomes. At each site, the previous week’s overnight speeds supplied a reference. A qualifying slowdown required two consecutive 15-minute readings at or below 60% of reference after two above it, plus corroboration nearby on the same carriageway. Across the three months, 181 of 259 selected detectors passed the baseline and monthly coverage checks. [3, 4]

| Development region | Eligible / selected detectors | Network episodes | Four complete weeks |
| --- | ---: | ---: | --- |
| Madrid | 76 / 85 | 112 | 27, 25, 18, 32 |
| Greater Manchester | 56 / 85 | 213 | 42, 51, 57, 47 |
| West Midlands | 49 / 89 | 313 | 63, 77, 77, 69 |

The 638 episodes include the last two or three days of each month. Of these episodes, 256 spanned a section boundary. Under a stricter 50% speed threshold, the three regional counts were 76, 177 and 276.

<!-- page -->

## What transferred to Slough

The development comparison hid alternating five-kilometre sections in two complementary deployments. Each section supplied its own two-detector outcome and could be evaluated once. This gave 753 observable section onsets across the three development regions. The earlier network census merged events across section boundaries. Leaving each region out of training in turn, the larger boosted model warned of 25 section onsets, the reference model 10, and the same small model with extra sensors 14. The larger model and all six operating thresholds were then locked.

The external test comprised 69 mapped sites on the M4, M25 and M40 around Slough. The closest was about 117 km from a sampled English development site. Forty-eight detectors qualified for outcome measurement. Fourteen of 15 sections recorded an onset, and 129 of 156 onsets occurred on the M25. There were 35,526 observable forecast opportunities, equivalent to 370.06 complete section-days.

| Frozen warning strategy | Hits / 156 | False alerts | Recall | False alerts per 100 observable section-days |
| --- | ---: | ---: | ---: | ---: |
| Reference model | 7 | 60 | 4.49% | 16.21 |
| Extra sensors | 6 | 32 | 3.85% | 8.65 |
| Different placement, same budget | 0 | 1 | 0.00% | 0.27 |
| Larger model selected in development | 3 | 38 | 1.92% | 10.27 |
| Logistic regression | 1 | 12 | 0.64% | 3.24 |
| Time of week | 0 | 0 | 0.00% | 0.00 |

Each strategy retained its own development threshold. The design allowed up to 25 false alerts per 100 observable section-days. The smaller reference identified four more onsets than the selected model and issued 22 more false alerts. Extra sensors identified three more onsets than the selected model with six fewer false alerts. These are comparisons at the locked thresholds. The study selected the larger model before the external result was available.

![Observed recall and false alerts](warning_tradeoff.png)

Figure 1. Development recall uses predictions for regions omitted from training. The external false-alert allowance and all thresholds were fixed in advance. The points show realized operating conditions.

<!-- page -->

## Uncertainty and the publication decision

The larger model’s recall difference from the reference was −2.56 percentage points (descriptive paired 95% interval −20.00 to +5.78). Its difference from logistic regression was +1.28 points (−3.26 to +6.38). It met the false-alert allowance and the external event-support criteria. The registered success criterion also required at least a five-point gain over both controls with a positive lower interval bound against each. The external evidence fell short of that criterion.

Across all 420 calendar section-days, a second replay issued warnings even during quarters where a later outcome could not be verified. The larger model issued 42 warnings, of which three were correct, 38 were false and one was unverifiable. For its three hits the median time from recorded issue to onset was 30 minutes. Historical archives do not measure feed delivery delays or operator response times.

**Publication decision.** Defer a Nature Communications submission claiming a transferable sensor or model investment advantage. The data support a reproducible external validation with low recall at the specified false-alert allowance. The English regions share an operator, and the external test changed both geography and season. The results cannot identify the least expensive investment or the false-alert burden that an agency would accept.

## Methods and reproducibility

Madrid supplied speed in km/h and the English provider supplied mph. We converted speeds to km/h, required positive flow, retained quality-approved records and kept missing values distinct from stopped traffic. The reference speed was the 85th percentile from 00:00–06:00 over seven preceding nights. Detector admission required at least 75% valid coverage during the outcome month. Within-road runs were linked when their linear and geographic separation were each at most three kilometres and their times met the registered overlap or short-gap rule. [3, 4]

For each deployment the reference selected one third of available donor sites by map coverage. Extra sensors increased this share to two thirds. Alternative locations used prior-week slowing at donor sites. Around Slough, the two complementary reference deployments used six and 13 sensors. Every traffic measurement used for prediction came from outside the hidden sections and was stamped at least 15 minutes before issue. The reference and larger boosted models contained 455 and 7,320 fitted tree nodes. A 60-minute cooldown limited repeated alerts. Matching credited each eligible onset at most once. We resampled sections and circular two-day blocks together 1,000 times, retaining the original alert decisions.

A separate replay verified all 69 external reports, compared 231,840 raw site-quarters, recovered all 156 observable onsets and reproduced all six alert policies. Thresholds, case-level warnings, uncertainty estimates and source hashes are public. [5]

## Sources

[1] Neun et al. Traffic4cast at NeurIPS 2022. Proceedings of Machine Learning Research 220, 251–278. [Paper](https://proceedings.mlr.press/v220/neun23a.html)

[2] Zhang et al. A scalable and generic framework for city-wide traffic prediction with large language model. Nature Communications 17, 7466 (2026). [Paper](https://doi.org/10.1038/s41467-026-73610-2)

[3] Ayuntamiento de Madrid. Historical detector observations and location coding. [Archive](https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico)

[4] National Highways. WebTRIS historical traffic flow and speed reports. [API documentation](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)

[5] Qayyum, nature-llm project. Registered studies, forecasts and verification artifacts. [Repository](https://github.com/rtqayyum/nature-llm/tree/main/research/sensor_forecasting/external_warning)
