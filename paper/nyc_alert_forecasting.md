# Subway service alerts and hourly travel demand in New York City

Tariq Qayyum

29 November 2026

## Abstract

When a subway alert announces that trains will skip or resume local stops, the same instruction may already be visible in published train predictions. We tested whether alert wording adds information about hourly subway entries and nearby bike-share departures. In a retrospective comparison of May 2026 data specified before we opened that month’s counts, adding language-model station roles left all 46,621 paired station-hour forecasts unchanged. We then selected 50 revisions across five months, enriching the sample for stopping changes, and mapped 40 to a direction and intermediate stops before replaying archived train feeds. A train already showed the complete announced pattern before 14 of 14 restoration notices and 5 of 26 new instructions. Direct changes in the same train’s predicted stops matched an instruction in three incidents. The first observed change preceded one notice and followed two. Among 96 station-hours from 22 incidents evaluated chronologically, switching from previous to revised wording lowered mean absolute error from 122.05 to 121.82 subway entries and from 19.58 to 19.22 bike departures. The same hour one week earlier yielded lower errors of 83.84 and 8.46. The archives can distinguish an announcement from an observable change to a train prediction. These experiments establish neither a reliable passenger-warning lead nor an accuracy advantage over the weekly baseline.

## Introduction and objectives

An express-service instruction names a route and two endpoints, yet the passengers most affected may be waiting between those endpoints. A later notice can introduce the instruction, move one boundary or announce normal service. A transit operator deciding where to direct staff or bikes needs to know what the wording adds to the train predictions already available, and whether that difference matters for travel counts.

Prior work has forecast metro ridership during unplanned events, estimated incident duration from alert sequences, and compared passenger notices with disturbances inferred from vehicle locations. A recent city-wide language-model framework also motivated testing what language representations contribute to traffic prediction. These studies address different links between operations, text and demand [1–4].

We set three objectives. **First**, link adjacent versions of a notice to direction-specific intermediate stops, station complexes, nearby docks and measured hourly counts. **Second**, locate the first compatible published stopping pattern and the first change to the same train’s stop list relative to the revision minute. **Third**, measure whether updated wording or extracted station roles lower forecast error against simple text and weekly-count comparisons on identical station-hours.

<!-- pagebreak -->

## Data and study design

**Observations and targets.** We linked the New York Metropolitan Transportation Authority (MTA) versioned subway alerts, dated timetables, station directory and hourly ridership to Citi Bike trip starts [5–7]. The rail target sums fare-category entries for a station complex during one local clock hour. The bike target counts distinct trip starts at docks assigned to that complex. Each month’s map assigned docks observed in the last seven days of the previous month to the nearest complex within 500 m. A mapped catchment could record zero starts during an observed citywide hour. Missing fare aggregates and catchments without mapped docks were excluded.

**First-notice comparison.** The target was the first full hour after the original notice. Native route fields and the dated timetable determined eligible stations. We assigned each complex-hour to the earliest eligible original notice and resolved ties by event ID. We retained rows with both targets and both weekly counts. January–April contributed 190,606 training rows after recurrence purging. May contributed 46,621 rows from 1,593 incidents over 31 dates. We fixed the outcome mask, comparator choices and boosting recipe on 25 November 2026, before opening May demand. May notice texts had contributed to a parser audit.

We compared weekly counts, a boosted model using native alert fields and simple wording cues, and boosted full-text models with and without station-role features. Text features were fitted on training data. The Qwen2.5-7B extractor used a fixed prompt. The verifier required a station name present in the notice and a recognized role label, such as skipped stop, short turn or boarding platform. Its 8,310 distinct inputs in 96 verified shards represented 9,050 original notices. The registered comparison used seven-day paired circular blocks of May dates, 5,000 resamples, and equal weight on the two modes’ percentage error reductions. The interval describes this development month.

**Revision sample.** Among 7,973 January–May incidents with at least one paired station-hour, we used a fixed hash order to select eight candidate stopping changes and two comparison updates per month. Both adjacent versions had to precede the original target hour, with strictly increasing issue times. We kept one incident per recurrence group and excluded two previously worked groups. This yielded 50 groups on 40 dates. One AI-assisted internal reader examined the notice history, fixed the revised action, route, direction, boundaries and interior local stops, and checked their order against service-date timetable paths. Six notices specified a track without explicitly promising a stopping pattern. We repeated the timing comparison after excluding them. Candidate status in the text screen did not determine the final reading.

**What the feed measured.** We sampled the last available route-feed capture in every minute from 30 minutes before to 30 minutes after the revision [5,8]. A producer timestamp more than 120 seconds old or later than capture was ineligible. A train needed both boundary stops in the correct order and direction, with usable future predictions. For a local instruction, a complete pattern included all marked intermediate stops. For express service it included none. To identify an edit, consecutive captures at most 90 seconds apart had to show the same route, trip ID, service date and start-time field. We required a strict addition of markers for local service or a strict removal for express. Missing data left ordering unknown. We compared both ends of each edit interval with the full recorded notice minute.

<!-- pagebreak -->

## When a train prediction preceded the notice

Forty of the 50 revisions could be mapped to a direction and intermediate stops on a dated timetable. They covered 32 dates. Twenty-six introduced an instruction and 14 reported restoration. Nine other revisions addressed the cause while reporting continued delays. One described local running without resolving the direction. We retrieved 3,414 of 3,416 requested event–feed–minute records, of which 3,413 passed the producer-clock check. We obtained 29,705 consecutive same-train comparisons in the mapped incidents.

![Timing of complete train stop patterns and directly observed changes](figures/nyc_alert_timing.png)

Figure 1. Timing relative to the recorded revision minute. A counts the first appearance of a complete announced pattern on any eligible train, including trains already following their usual stopping pattern. No first appearances fell within the recorded minute. B shows the two captures bounding the first compatible change to the same train in each of the three incidents where such a change was witnessed. The shaded band spans the recorded notice minute. The other 37 mapped incidents had no directly witnessed compatible edit in the sampled window.

At least one train already matched the announced pattern before all 14 restoration notices and before 5 of 26 new instructions. In 15 of these 19 cases, a match was visible in the first sampled minute, making its onset unknowable. Five new instructions first matched after the notice and 16 had no complete match in the window. Excluding track-only wording gave the same qualitative separation. The earlier counts were 12 of 12 explicit restorations and 3 of 22 explicit new instructions. A match on one train can coexist with disruption on another.

Seven distinct same-train edits were directly witnessed. For the first edit in each incident, the bounding captures fell 6.83–7.91 minutes after the start of the January 2 notice minute, between 6.13 and 7.13 minutes before the February 26 notice minute, and 2.98–3.98 minutes after the April 3 notice minute. Each change involved a new instruction. An independent decoding pass through the three original daily archives verified all 14 bounding train observations. These intervals date changes to what a feed displayed. Neither the time of a physical service change nor the moment a passenger saw a warning was observed.

<!-- pagebreak -->

## Forecast errors on paired station hours

**First notices.** The Qwen extractor assigned local roles on 390 of the 46,621 May station-hours. Eighty incidents retained two stations with disjoint roles, yielding 160 rows on which roles could be exchanged. Adding names, adding roles and exchanging the two stations’ roles all produced identical predictions at saved ten-decimal precision on their respective rows. The lag-free sensitivity also yielded identical forecasts with and without the Qwen features. None of the four refitted boosted models split on a Qwen feature.

Table 1. Mean absolute error (MAE) on the May first-notice panel. Each column reports absolute count errors per station-hour. Lower values indicate more accurate forecasts.

| Forecast | Subway entries | Bike departures |
|---|---:|---:|
| Same hour one week earlier | 84.381 | 7.851 |
| Native alert fields and wording cues | 84.654 | 7.762 |
| Full notice text | 84.822 | 7.767 |
| Full text, rules and Qwen roles | 84.822 | 7.767 |

The comparison fixed in April used weekly counts for rail and full text for bikes. Against those controls, the Qwen role model increased equal-mode error by 0.261%. Expressed as an error reduction, the estimate was −0.261% with a descriptive 95% block interval of −0.568% to +0.013%. In 989 of the 1,593 incidents, the archive recorded a revision before the target hour. This motivated the separate revision analysis.

**Updated wording.** Of 40 mapped revisions, 32 had paired outcomes and weekly inputs at an interior station, giving 125 station-hours. We fitted on January–February, scored March, and expanded training monthly through May. The three evaluation folds contained 28, 34 and 34 station-hours, from 22 incidents on 19 dates in all. Forecasts were issued 4–46 minutes before the target hour in those 22 incidents (median 23.5). At the minute boundary after the revision, the model used the share of eligible trains listing the station, train coverage, current native fields, elapsed times and the weekly count. We held these features and fitted coefficients fixed while switching only the previous or current wording. A ridge model (penalty 10) predicted a weekly residual divided by one plus the weekly count. It used training-standardized numeric covariates and up to 500 words and word pairs weighted by term frequency and inverse document frequency. Predictions were clipped at zero.

Table 2. MAE in the revision pilot on the same 96 evaluation station-hours for both modes. The weekly comparator uses the same target and population. Table 1 and Table 2 cover different populations.

| Forecast | Subway entries | Bike departures |
|---|---:|---:|
| Same hour one week earlier | 83.844 | 8.458 |
| Train predictions and native fields | 125.574 | 19.658 |
| Train and native fields with previous wording | 122.049 | 19.580 |
| Train and native fields with revised wording | 121.816 | 19.222 |
| Revised wording plus rules | 121.816 | 19.222 |
| Revised wording plus rules and Qwen | 121.464 | 19.221 |

<!-- pagebreak -->

## Tracing the forecasts to measured demand

At 21:40 New York time on January 2, incident 232174 reported uptown D, N and R delays at 36 St in Brooklyn. At 21:46, notice 473625 replaced 473623 and instructed uptown D trains to run express from 36 St to DeKalb Av. At the 21:47 forecast origin, seven eligible D trains still listed all four interior markers. The first observed compatible removal was bounded by captures at 21:52:49.895 and 21:53:54.590. The target began at 22:00. We independently reconstructed the four station totals from 21 fare-category records and distinct trip starts across 26 assigned docks.

Table 3. The January 2 trace from revised notice to complex and dock outcomes. Station names and identifiers follow the MTA directory. Together, the four complexes recorded 496 entries and 24 bike starts between 22:00 and 23:00 local time.

| Intermediate station | Complex ID | Assigned docks | Subway entries | Bike starts |
|---|---:|---:|---:|---:|
| 25 St | 31 | 5 | 43 | 0 |
| Prospect Av | 30 | 6 | 81 | 4 |
| 4 Av–9 St | 608 | 5 | 218 | 11 |
| Union St | 28 | 10 | 154 | 9 |

The trace shows why an operationally specific notice can add timing information while leaving passenger impact uncertain. A bike start near the subway has no trip-purpose label, and system totals combine riders on multiple routes and directions. Even in this resolved example, the observed counts cannot be attributed to the alert or to a transfer between modes.

## Interpretation

Updated wording reduced the pooled pilot MAE by 0.233 subway entries and 0.359 bike departures relative to previous wording. In a post hoc incident-level check, rail improved in 11 of 22 incidents and bike in 15 of 22. Omitting one incident at a time gave differences (revised minus previous MAE) from −2.049 to +1.078 entries and from −0.416 to −0.141 bike starts. These are sensitivity ranges. The weekly baseline was materially more accurate for both outcomes. Only seven evaluation station-hours carried a Qwen-named local station. Adding Qwen changed the fits and reduced rail MAE by a further 0.352 and bike MAE by less than 0.001. This supplementary comparison was specified after viewing train-feed coverage and before scoring the revised forecasts.

For an operator, the meaning of a pre-existing train pattern depends on the notice. A single train can return to ordinary stopping before an announcement that covers an entire segment. Establishing useful warning for demand would require an independently reviewed corridor definition, continuous observation including ordinary hours, a preselected deviation threshold, and lead time at the same false-alarm rate. We did not estimate those quantities.

<!-- pagebreak -->

## Scope and reproducibility

The revision sample deliberately overrepresents express and local wording, and its recurrence definition can separate incidents sharing a cause. A single reader selected the corridors. All pilot forecasts therefore condition on knowledge of the revised corridor, including forecasts using previous wording. Performance does not estimate a system that must find affected corridors itself. Strict train matching can miss an edit when trip IDs change, stops drop out of a prediction or a boundary has been passed. A 30-minute window on either side also censors earlier and later changes.

Both count comparisons assume timely operator access to completed counts. In the May first-notice panel, 801 of 46,621 rows met four necessary public-source timing conditions. Every one of those rows included a weekly fare component subsequently updated. Archived final counts therefore cannot establish the accuracy of a live public-input system. All five NYC months were development data by the revision analysis. The provisional NYC and Boston confirmation periods remained unopened. The tests support reporting a New York timing result and a negative accuracy benchmark. An independent-city or operational passenger-warning claim remains open.

**Data and code availability.** Public trip, alert, station, timetable and ridership sources are listed below. The project archive provides the original adjacent messages, source hashes, train identities, stop sets, station and dock IDs, matched hourly counts, per-row predictions and the reproduction code. The notice sample and the reader’s measurement rules were fixed in separate commits before the train replay. AI assistance supported annotation, code and manuscript drafting. Separate computational checks reproduced the registered May score tables, the pilot’s forecast hashes and the seven direct changes from the daily source archives. [Study materials and row-level results](https://github.com/rtqayyum/nature-llm/tree/b4ca581d1e04c48361bf21788d5a6cda2c05ca7e/research/alert_study/revised_hypothesis/early_warning/pilot50) · [May forecast protocol and scores](https://github.com/rtqayyum/nature-llm/tree/b4ca581d1e04c48361bf21788d5a6cda2c05ca7e/research/alert_study/may_validation)

## References

1. Zhang J, Deng C, Yang L, et al. A scalable and generic framework for city-wide traffic prediction with large language model. Nature Communications 17, 7466 (2026). [doi.org/10.1038/s41467-026-73610-2](https://doi.org/10.1038/s41467-026-73610-2)

2. Zhao Y, Ma Z, Jiang X and Koutsopoulos HN. Short-term metro ridership prediction during unplanned events. Transportation Research Record 2676, 132–147 (2022). [doi.org/10.1177/03611981211037553](https://doi.org/10.1177/03611981211037553)

3. Fang B, Zha R and Di X. Do math-reasoning LLMs help predict the impact of public transit events? Transportation Research Part C (2026). [doi.org/10.1016/j.trc.2026.105802](https://doi.org/10.1016/j.trc.2026.105802)

4. Marra AD and Corman F. Evaluating real-time information systems on public transport disturbances (2023). [ETH Zurich Research Collection](https://www.research-collection.ethz.ch/entities/publication/fbec1ec5-246d-404b-bb80-7b2624ffd033)

5. Metropolitan Transportation Authority. Versioned service alerts, subway stations and timetable feeds. [Alerts](https://data.ny.gov/d/7kct-peq7) · [Stations](https://data.ny.gov/d/39hk-dx4f) · [MTA developer resources](https://www.mta.info/developers)

6. Metropolitan Transportation Authority. MTA Subway Hourly Ridership, beginning 2025. [New York State Open Data](https://data.ny.gov/d/5wq4-mkjj)

7. Citi Bike. System data and historical trip files. [Citi Bike system data](https://citibikenyc.com/system-data)

8. Subway Data NYC. Raw MTA GTFS Realtime messages, daily archives and download timestamps. [Archive and documentation](https://subwaydata.nyc/programmatic-access)
