# Can a new region tell whether to add sensors or improve its model?

**Subsequent result.** The full development census and the external Slough test are complete. [638 corroborated development episodes](../motorway_month/README.md) · [External forecast results and manuscript](../external_warning/README.md)

The Madrid urban pilot used a municipal load index and observed 30 onsets on the test streets. A stronger study would evaluate sustained losses of measured speed on comparable road networks. Its practical question is which change provides additional warning under the same false-alert allowance, and whether a decision learned elsewhere works in an unseen metropolitan area. This is a proposed follow-on study.

## Measured source availability

The Madrid check used August 1, 2024. The English check used October 1, 2025. Both are development exposures for data availability. No forecast has been scored in either English region.

| Network and sample | Coverage actually recovered |
| --- | --- |
| Madrid, municipal M30 | 25,236 site-quarters from 268 distinct detector IDs with positive speed and observed flow |
| Madrid, municipal C30 category | 10,279 site-quarters from 116 IDs under the same field checks |
| Greater Manchester, M602 | 768 paired speed–volume quarters across all eight sampled active mainline sites |
| West Midlands, M6 near Birmingham | 285 paired quarters from three of eight sampled active mainline sites. Five daily reports supplied zero paired observations. |

The English sample used the nearest eight catalogue-listed active A/B mainline sites on the specified route to each city centre. The full 25 km search included 804 listed-active records near Manchester and 866 near Birmingham. A catalogue entry alone cannot establish usable speed coverage. Managed motorways and major roads have different traffic regimes from the Madrid urban streets. These English areas share an operator. Independent sources in additional jurisdictions would strengthen any claim to wider transfer.

[Machine-readable results, dates and source hashes](speed_sources.json) · [Coverage script](qualify.py) · [National Highways API documentation](https://webtris.nationalhighways.co.uk/api/swagger/ui/index) · [Madrid source manifest](../madrid/sources.json)

## Next experiment

1. Build a corridor-by-week coverage table from a development month at each network. Align local clocks and units, assign direction, deduplicate co-located detectors and distinguish missing speeds from stopped traffic. Check how many distinct directional corridors and weeks contribute sustained speed drops. Use disjoint time windows for source checks and future testing.
2. Define sustained slowdown using speed relative to a road’s previously estimated free-flow speed. Keep target-street calibration speeds used for labels away from every placement and forecasting feature. Group adjacent site detections into corridor episodes. Set the minimum useful improvement and affordable false warnings per corridor-day before comparing methods.
3. Choose between more sensors, replacing sites and a larger model using development regions. Include logistic regression, time-of-week and map-only placement. Freeze the decision, thresholds, data-availability assumptions and predictions before scoring whole unseen regions. Measure recall, warning time, false alerts per corridor-day and cost where actual operator records exist. An investment recommendation requires a repeatable gain over the simple control and a usable alert burden.

The immediate feasibility question is whether enough distinct, reliably observed corridors and episodes exist across weeks in each network. The one-day source check bounds what is known today. [Madrid results and publication decision](../madrid/README.md)
