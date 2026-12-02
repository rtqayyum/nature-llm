# Corridor-day reconstruction and warning updates

This campaign combines Dutch NWB motorway and junction geometry, DATEX II vehicle flows, speeds, and as-received incident updates. Individual vehicles traverse a SUMO network that includes merging traffic, diverging routes and overlapping incident restrictions. Count-only demand reconstruction, held-out detector speeds and near-neighbour onset lags provide separate checks on the physics. See [design](design.md) for assumptions, development dates and stopping rules.

## Running on UAEU

The login launcher takes the full GitHub revision as its only argument. Download launch.sh from that revision and run it with bash. It submits one installation job, four acquisition jobs on distinct weekdays and one calibration job. It records IDs in the revision directory and reuses active or completed submissions. The default location is `~/nature-llm/work/corridor_days/<revision>/`. Each capture requests two cores on longq and up to six hours of real time from 05:00 UTC. Late scheduling reduces exposure. A window with fewer than 90 minutes remaining is skipped and logged. Analysis requests 20 cores and runs after the capture jobs finish. Do not combine the morning outcomes with earlier 150-minute samples by simple addition.

Each session contains the matched road map and site definitions, source receipts, compact observations and a completion record. The analysis logs under `results/` contain the development runs, selected parameters, validation metrics and transfer decision as available. A completed analysis can legitimately hold the transfer test. Current schedulers and input services must grant regular public network access from compute nodes.

## Development replay and instrument check

The archived 2 December replay includes 164 eligible geometry-matched situations and 173 subsequent record versions. The as-issued named/upstream comparison reconstructs the published 55 warnings in each arm with zero and one hit respectively. In the update replay that upstream hit disappeared: two consecutive publications omitted the situation by 15:23:06 UTC. The earlier alert was received at 15:20:06 and the slowdown started at 15:59. This example documents a premature withdrawal relative to the forecast target. The bulletin's disappearance does not establish when the underlying obstruction cleared. The three-arm adaptive comparison issued 26 warnings per arm, with zero hits. These are exploratory field results and the December archive lacks official-road validation.

A separate six-poll field check used 113 directed NWB edges and matched 113 vehicle-count sites, with five distinct measured minutes. Direct source counts covered three of 18 modeled entrances. The A2 demand observation matrix had rank eight for 11 boundaries and A12 had rank seven for seven. The fitted entrance flows are estimates. Field traces overlapped two road-number-matched incident periods on A2. SUMO inserted 857 vehicles on A2 and 448 on A12 in the engineering check. No complete slowdown or propagation sample qualified in this short window. The warm-up was deliberately disabled for this plumbing check. Normal campaign scoring discards 30 minutes.

The shell jobs use pinned SUMO 1.25.0 and a checksum-verified CPython 3.11 runtime. Field observations are from Nationaal Dataportaal Wegverkeer. Road geometry is from PDOK / Rijkswaterstaat NWB. Each archived configuration records the original URL and download digest.

- [Field replay counts](evidence/warning_counts.csv)
- [Field action ledger](evidence/actions.csv)
- [SUMO engineering results](evidence/engineering_check.csv)
- [Reduced six-poll field archive](evidence/engineering_inputs.zip)
- [PDOK NWB collection](https://api.pdok.nl/rws/nationaal-wegenbestand-wegen/ogc/v1/collections/wegvakken)
- [NDW public data and conditions](https://opendata.ndw.nu/)
