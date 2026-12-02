# Can official incident messages warn of motorway slowdowns?
## A three-metro study of warning reach and false alarms
Development manuscript • 2 December 2026

### Abstract
We tested whether an official incident bulletin, as the only live input, can identify a directional five-kilometre motorway section that will newly slow down 15–45 minutes later. Six road stretches around Helsinki, Tampere and Turku supplied 16 weeks of retrospective data. We linked 110 mapped public bulletin versions from 69 situations to historical vehicle speeds. The primary outcome required a sustained new slowdown at two detectors within five minutes of each other. Only one qualifying onset occurred, and none occurred in the four test weeks. A proxy that warned at the official footprint issued 13 test warnings, of which 12 were verified false for this forecast target and one was unverified. Extending warnings upstream issued 11, of which 10 were verified false and one was unverified. Recall and improvement in recall are undefined. An exploratory local-detector analysis explains a second limitation. Of 22 local onsets in an earlier validation period, none had a qualifying bulletin that could have generated a warning in time.

### Research contribution
The experiment distinguishes three questions. Did traffic slow down? Had a usable bulletin already arrived about a relevant place? Did the warning policy choose that place and time? Counting all three prevents a large volume of vehicle records or repeated text revisions from being mistaken for many independent forecasting examples. A false warning here means a failure to forecast this specific future speed outcome. The published incident itself may still be accurate and useful.

### Four-week primary comparison • 24 August–20 September
| Warning policy | Warnings | Hits | Verified false | Unverified |
|---|---:|---:|---:|---:|
| Official footprint at issue | 13 | 0 | 12 | 1 |
| First monitored upstream section | 11 | 0 | 10 | 1 |
| Upstream at calibration-matched volume* | 11 | 0 | 10 | 1 |

*The closest attainable calibration volume was 20 warnings versus 22 for the official proxy; the resulting test totals were 11 versus 13. Both upstream settings therefore give the same result. Two fewer false warnings accompanied two fewer warnings issued. With zero verified hits, false warnings per hit cannot be estimated.

### Publication decision
Hold a Nature Communications submission claiming improved warning performance. This evidence supports a feasibility finding on outcome scarcity and bulletin timing. It provides no estimate of a general performance advantage across cities. The 16-week Finnish cohort is now exposed.
<!-- page -->
## Data and methods
The six five-kilometre sections span two stretches each on Road 1 near Helsinki, Road 3 near Tampere and Road 1 near Turku. We considered both carriageways. Two traffic measurement stations per stretch lay 1.25–4.92 routed kilometres apart. Each detector lay within 24 m of its routed axis and its forward bearing agreed within 37 degrees. Static geometry was retrieved after the observation period. Two stretches per metro cannot represent its entire road network.

Fintraffic supplied 1,799 distinct situations across the weekly national archive queries, with 3,086 returned versions. Version 1 was recovered for 1,728 situations nationwide and all 104 in the initial regional screen. The final mapped sample comprised 69 situations, 110 versions and 213 version-by-directed-section pairs. Bulletin times use the later of the agency release and version timestamps. There are no historical client receipt times. A version ceases eligibility at its successor, stated end or two hours. Finnish text filters exclude identified planned works, scheduled sports events and clearances. Free-text locations and incident classifications have yet to receive bilingual human review.

Prediction inputs comprise the latest eligible bulletin, its published location and direction, time of day, age of the message and static road geometry. A candidate section intersects the published footprint or lies up to 15 km upstream. Where published direction could not be resolved, both carriageways were eligible. Model candidates start on the next available five-minute tick. Warnings on the same directed section must be at least 60 minutes apart. The official comparator warns immediately at the mapped location when the version is issued. This is a geographic interpretation of the bulletin, not an agency commitment to predict congestion.

For outcome verification only, 1,411 of 1,428 requested station-day files yielded 53,063,364 original vehicle rows including the preceding reference week. We removed flagged records and invalid inputs, aggregated valid speeds into five-minute medians and required five vehicles per detector bin. Reference speed was the 85th percentile of valid nighttime bins in the preceding week. A new slowdown required two bins above 60% of the reference followed by two at or below that threshold. Both detectors had to transition within five minutes; duplicate onsets were suppressed for an hour. Both detectors supplied enough vehicles in 333,787 of 387,072 five-minute section-direction bins (86.2%). Missing evidence was retained as unverified.

The first eight weeks were allocated to training, four to calibration and four to temporal testing. Each incident stayed in one split. Labels had to mature before a split boundary. We fixed a research tolerance of four verified false warnings per hit and at most 10% unverified. A positive claim also required a positive lower bound on the paired recall difference and gains in at least two metros. The public protocol preceded primary scoring. With no qualifying test events, the recall difference and its interval are unestimable.
<!-- page -->
## Where the forecasting signal was lost
In the primary analysis, the one corroborated onset occurred on 11 June at 16:30 local time on Helsinki H1, direction 2. No mapped official message made it reachable in the forecast window. Of 1,159 possible five-minute message-based decisions across the study, none had a verified positive label. The primary model training set had 37 independent bulletin situations with zero verified positives. It could not train a supervised model to distinguish a future corroborated slowdown. There was also no basis for an independent city-transfer or LLM accuracy estimate.

For an inspectable negative example, bulletin GUID50469652 version 1 mapped to Tampere T1 in direction 1 on 26 August at 15:53:44 local time. In the extracted verification trace, five-minute medians ranged from 85 to 100 km/h at station 471 and 75 to 91 km/h at station 449. Their respective slowdown cutoffs were 70.5 and 61.8 km/h. The evidence bundle links each detector bin to the bulletin version, directional section and source checksum.

### Exploratory audit in the first twelve weeks
After the primary analysis, we inspected the training and calibration weeks separately from the final four weeks. Allowing a sustained local drop at either detector produced 55 onsets, including 33 in training and 22 in calibration. Requiring both detectors within five minutes retained one; extending the tolerance to 15 or 30 minutes retained two. Only three of 33 local training onsets and zero of 22 local validation onsets had a timely mapped candidate. These are coincidences in time and space. Causal effects of the reported incidents were not adjudicated.

| Method on local validation endpoint | Warnings | Hits / 22 | Verified false | Unverified |
|---|---:|---:|---:|---:|
| Official footprint | 22 | 0 | 20 | 2 |
| First upstream | 20 | 0 | 18 | 2 |
| Structured logistic regression | 21 | 0 | 18 | 3 |
| Message text plus logistic regression | 19 | 0 | 16 | 3 |
| Gradient boosting | 18 | 0 | 15 | 3 |
| Shallow neural network | 23 | 0 | 22 | 1 |
| Nearest historical analogue | 0 | 0 | 0 | 0 |

We fitted the five statistical models on the first eight weeks, with three positive situations supplying eleven correlated positive candidate rows. Each model’s decision threshold approximated the official warning count on the training sample. The next four weeks were used for exploratory validation. The neural optimiser reached its 250-iteration limit. The analogue abstained throughout validation. Even perfect ranking within this candidate set could have reached none of the 22 local onsets. These results do not measure general neural or language-model forecasting ability.
<!-- page -->
## Interpretation and next experiment
The first bottleneck was the outcome definition. Motorway traffic did slow at individual detectors, but very few local drops reached two detectors within five minutes. The second was timely message coverage. On these earlier validation weeks the archive and map supplied no timely operational action for any of 22 local onsets. A more powerful text encoder cannot select a missing action. Different corridors, greater spatial coverage, better interpretation of bulletin locations or genuinely earlier official bulletins could change either finding.

A study keeping the same scientific question should first establish a development cohort with both independently verified section events and traceable timely bulletins. A concrete design is to preselect denser detector coverage from station geometry, establish a section-speed definition against paired traces or independent segment travel times, and have a bilingual reviewer map a blinded sample of bulletins using only their public versions. Count reachable events and false-warning exposure on development weeks before choosing a model. Estimate the needed number of independent corridor-weeks from those counts, then publish the protocol and reserve new roads and dates for the final comparison. These Finnish weeks can inform that design. They cannot serve as a fresh test of any revised label or footprint.

### Relation to prior work
Zhang et al. used multi-mode training followed by target-mode adaptation in a city-wide traffic-flow forecasting study. Their study motivates pooled training and independent transfer testing. Our question has a different information budget and outcome. Tygesen et al. combined incident reports and recent measured traffic flow to forecast congestion propagation. Their results establish an important comparator design for a future sensor-augmented analysis. Raw scores across these studies do not estimate the gain over a message-only service.

### Data, code and citations
Fintraffic / Digitraffic (2026). Road traffic messages and traffic measurement system historical vehicle data. Modified by filtering, aggregation, spatial matching and event labelling. CC BY 4.0. www.digitraffic.fi/en/road-traffic/ and www.digitraffic.fi/en/road-traffic/lam/
Road axes © OpenStreetMap contributors; OSRM routing via routing.openstreetmap.de. Open Database License. www.openstreetmap.org/copyright
Zhang, J. et al. (2026). A scalable and generic framework for city-wide traffic prediction with large language model. Nature Communications 17, 7466. doi.org/10.1038/s41467-026-73610-2
Tygesen, M. N. et al. (2023). Incident congestion propagation prediction using incident reports. ACM SIGSPATIAL SuMob. doi.org/10.1145/3615899.3627934
The companion archive contains the protocol, scripts, five-minute detector summaries, versioned bulletin data, thresholds, warning-level evidence and figure source tables. Public protocol commit de9eaf5. The California feasibility collection has a separate exposure record and contributes no forecast scores here.
