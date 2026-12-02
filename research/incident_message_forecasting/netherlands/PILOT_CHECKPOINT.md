# Dutch development checkpoint, 2 December 2026

## Measurements verified before the local workspace disconnected

We formed 161 directional sections from 1,592 loop-derived travel-time links. Five preliminary sections failed the cross-version geometry/length check. We replay decisions using only a first-received incident message and the road map. Independent speeds are used for adjudication.

At the 13:52:34 UTC checkpoint, 15 situations passed the geometry screen and 14 agreed with the motorway number and direction in the independent location table. At the 14:13:35 UTC checkpoint, 29 new situations passed the independent road-number check. The road-verified policies had zero observed new slowdowns at that checkpoint. These counts come from the local window and must not be added to the overlapping GitHub window. The earlier extraction through the 14:03 UTC outcome minute had 27 newly mapped situations in the geometry-only cohort; all 27 were vehicle obstructions explicitly marked false for knownByTmc.

The initial geometry-only example at Moordrecht matched the A12, but the bulletin's VILD location 22366 named the N451. The road-verified cohort excludes it.

## Maarsbergen trace

The first road-verified example was vehicle-obstruction situation NDW06_220b5961-50f0-4b22-8bc7-c1410aa57182, version 1, received 2026-12-02T13:30:34.282739Z. VILD 6.14.A point 7302 names the A12 at Maarsbergen. Both the bulletin and the 5,205 m section A12-r-0121hrr0764ra0 have positive ALERT-C direction. The incident record's knownByTmc flag was false.

| Offset | Source minute UTC | Loop km/h | Floating-car km/h |
| --- | --- | ---: | ---: |
| −5 | 13:25 | 101.286 | 108.253 |
| At receipt | 13:30 | 102.956 | 108.721 |
| +15 | 13:46 | 102.393 | 105.905 |
| +30 | 14:01 | 97.594 | 105.692 |
| +45 | 14:16 | Unavailable in hosted archive | Unverified |

The probe series used eleven separate floating-car links over 99.9% of the route. Each value uses the exact same provider measurement minute as the loop estimate. The 0-minute and +15-minute loop readings were also reconstructed directly from individual XML elements: 5,205 m in 182 s and 183 s, respectively. The primary outcome is the sustained slowdown definition in PROTOCOL.md. Landmark speeds alone cannot adjudicate the interval.

The control-centre-confirmed subgroup, traffic distributed via a public agency feed, and operational warnings are different quantities. No public warning was sent. No Dutch model accuracy result is supported by these checkpoints.

## Completed hosted follow-up

The hosted archive contains 40 of the 42 measurements needed to adjudicate the Maarsbergen section. The 13:36 and 14:16 UTC readings are absent and no qualifying onset was recorded in the interval. The outcome remains unverified. The local session's replayable evidence archive could not be located. Its checkpoint observations remain separate.

See the [hosted results and workload tables](HOSTED_RESULTS_2026-12-02.md). The next weekday captures run 3–16 December, with the final evidence review on 17 December.
