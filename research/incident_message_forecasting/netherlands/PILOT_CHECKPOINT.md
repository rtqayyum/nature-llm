# Dutch development checkpoint, 2 December 2026

## Measurements verified before the local workspace disconnected

We formed 161 directional sections from 1,592 loop-derived travel-time links. Five preliminary sections failed the cross-version geometry/length check. We replay decisions using only a first-received incident message and the road map. Independent speeds are used for adjudication.

At the 13:52:34 UTC checkpoint, 15 situations passed the geometry screen and 14 agreed with the motorway number and direction in the independent location table. At the 14:13:35 UTC checkpoint, 29 new situations passed the independent road-number check. The road-verified policies had zero observed new slowdowns at that checkpoint. These counts come from the local window and must not be added to the overlapping GitHub window. The earlier extraction through the 14:03 UTC outcome minute had 27 newly mapped situations in the geometry-only cohort; all 27 were vehicle obstructions explicitly marked false for knownByTmc.

The initial geometry-only example at Moordrecht matched the A12, but the bulletin's VILD location 22366 named the N451. The road-verified cohort excludes it.

## Trace to finish against the hosted harvest

The first road-verified example was vehicle-obstruction situation NDW06_220b5961-50f0-4b22-8bc7-c1410aa57182, version 1, received 2026-12-02T13:30:34.282739Z. The bulletin SHA-256 is 7aef78717a29dbfcf5bef65b471bcb6c65cb3cea3786d2e8dd29d8503a89e8. VILD 6.14.A point 7302 names the A12 at Maarsbergen. Both the bulletin and the 5,205 m section A12-r-0121hrr0764ra0 have positive ALERT-C direction. The incident record's knownByTmc flag was false.

| Offset | Source minute UTC | Loop km/h | Floating-car km/h |
| --- | --- | ---: | ---: |
| −5 | 13:25 | 101.286 | 108.253 |
| At receipt | 13:30 | 102.956 | 108.721 |
| +15 | 13:46 | 102.393 | 105.905 |
| +30 | 14:01 | 97.594 | 105.692 |
| +45 | 14:16 | Pending hosted lookup | Unverified |

The probe series used eleven separate floating-car links over 99.9% of the route. Each value uses the exact same provider measurement minute as the loop estimate. The 0-minute and +15-minute loop readings were also reconstructed directly from individual XML elements: 5,205 m in 182 s and 183 s, respectively. The primary outcome is the sustained slowdown definition in PROTOCOL.md. Landmark speeds alone cannot adjudicate the interval.

The control-centre-confirmed subgroup, traffic distributed via a public agency feed, and operational warnings are different quantities. No public warning was sent. No Dutch model accuracy result is supported by these checkpoints.

## Current extended run and dates

GitHub Actions run 46893871410 was independently verified in its collection step. It started after this bulletin and should contain the critical +45-minute loop reading and its surrounding observations. Check the exact section, measurement minute and source digest in the finalized archive before publishing. The local 65-minute archive could not be verified through completion. The 2 December extended job predates the later VILD enrichment. Where the original message cannot be verified against the official road table, mark that subgroup unknown.

The first hosted archive is scheduled for review at 20:45 UAE time on 2 December. Follow-up captures are scheduled on weekdays 3–16 December, with a final evidence review scheduled for 17 December. Fitting and calibration require independent positive groups and a later untouched external test for a superiority claim.
