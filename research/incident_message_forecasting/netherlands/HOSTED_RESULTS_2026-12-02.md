# Can an incident bulletin warn of a motorway slowdown?
## Results from the first extended Dutch development capture, 2 December 2026

Across 161 directional sections on four motorways, loops yielded 20,268 usable section-minutes out of 24,311 (83.4%). The 150-minute hosted capture contained 151 distinct bulletin publications and 164 newly eligible situations under the geometry screen. None was marked as confirmed by the traffic control centre. Six distinct situation IDs had a positive candidate. Multiple IDs can point to one slowdown.

Loops detected 12 new section slowdowns. Eleven had a complete 45-minute bulletin history. For four of those eleven, at least one first-received bulletin placed the onset within the candidate sections at a lead of 15–45 minutes. Reach counts opportunities before warning selection and cooldown.

| Geometry-based warning policy | Warnings | Hits | Verified false | Unverified | Pending at close |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named section | 107 | 1 | 43 | 27 | 36 |
| Named section plus first upstream | 139 | 1 | 50 | 44 | 44 |
| Named section, paired bulletins | 55 | 0 | 20 | 16 | 19 |
| First upstream only, same paired bulletins | 55 | 1 | 15 | 20 | 19 |

Adding the upstream section yielded seven additional verified false warnings with the same hit count. At matched workload, an upstream warning issued at 15:20:06 UTC preceded a 15:59 UTC onset on the geometry-matched A12 by 38 min 54 s. The paired upstream arm recorded 15 verified false warnings for that hit, exceeding the protocol limit of four per hit. Many outcomes were missing or pending. This window provides no basis for a forecasting gain claim.

The launch predated the official VILD decoder. The hosted extracts retain positions and bearings but omit bulletin location codes, raw message XML and the road audit. Official road agreement for the 164 hosted eligible situations is unknown. The road-verified learning gate has insufficient support. The local Maarsbergen case was independently road-verified. Its hosted section trace has 40 of 42 required minutes, with 13:36 and 14:16 UTC missing. No qualifying onset was recorded there in the eligible interval. Its outcome and +45-minute speed remain unverified.

### Evidence and overlap

The hosted replay uses the first-received messages and independent loop speeds in the [checksummed evidence](evidence/46893871410/). Its counts exclude the overlapping [local pilot checkpoint](PILOT_CHECKPOINT.md). A reproducible combined day requires the local archive. From this directory, run `python cohort.py evidence/46893871410/Dutch_Motorway_Evidence.zip --output hosted` in a fresh output location, followed by `python learning.py hosted`. If the local archive is recovered, pass both ZIP paths to cohort.py and rebuild in a fresh directory.

[Capture run](https://github.com/rtqayyum/nature-llm/actions/runs/46893871410) · [Protocol](PROTOCOL.md) · [Exposure record](EXPOSURE.md)
