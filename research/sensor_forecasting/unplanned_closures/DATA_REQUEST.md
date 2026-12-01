# Historical data needed for an independent S5 test

A source provider or subscribing research partner can supply a small extract first. The ten-day development pilot used 25 May to 3 June 2026 on the M1, M4 and M6. Those roads and dates can be used to verify the transfer and timestamp conventions. A separate declaration will identify new corridors and dates before a forecasting comparison.

## Minimum extract

- Original unplanned-event messages, including first messages, revisions, withdrawals and full refreshes. Preserve source event ID, version or sequence, source publication clock with UTC offset, road, carriageway direction, point or chainage, lanes affected, native cause and original public wording.
- Contemporaneous subscriber receipt times with timezone and the byte hash or durable archive object for each received version. Include the subscriber's collection intervals, successful empty snapshots and gaps. An incident-start or last-modified column on a final export cannot recover the first message.
- Independently measured interval speeds and validity or volume for at least two nearby same-direction mainline detectors. Include detector IDs, positions, reference period and whether a timestamp marks the start or end of an interval. Use distinct sources for the forecasting input and verification measurements where the input feed incorporates traffic speed.
- Native-field definitions and any restrictions on sharing aggregate results or reproducibility checksums. Omit personal and vehicle identifiers.

The official [NTIS subscription portal](https://trafficengland.info/) describes event data and raw roadside traffic data. The [National Highways developer portal](https://developer.data.nationalhighways.co.uk/) separately lists road and lane closures. The [NTIS interface specification](https://repo.datex2.eu/sites/default/files/NIS%20P%20TIH%20008%20NTIS%20DATEXII%20v8.pdf) distinguishes an active-event refresh after reconnection from a historical sequence of versions (section 4.6.3). The [WebTRIS service bulletin](https://webtris.nationalhighways.co.uk/Home/News) documents a pause in monthly updates. A successful current subscription by itself does not establish a historical backfill.

## Prospective collection

The bounded collector stores exact XML bodies by SHA-256, an immutable receipt per request, publication times, per-entry hashes and failed polls. An alert already present at startup is a left-censored observation. A disappeared entry in a capped public RSS feed is not proof of clearance. Use locally recorded receipt time as the earliest action time and retain successful empty or unchanged polls. The third-party RSS can mix sign reports, operator reports and commercial traffic data. Preserve and compare source-specific events before using any operator or LLM arm.

For an authorised official pull endpoint, set `NH_CLOSURES_URL` and, if required, `NH_CLOSURES_KEY` in the local environment. Supply the exact unplanned DATEX endpoint from the user's subscription. The key travels only in the HTTPS request header. Run `python3 capture.py PRIVATE_DIRECTORY --mode official --polls 3 --seconds 60` for a bounded receipt check. A separate subscription or verified backfill is needed for the corresponding sensor outcomes. The official authenticated path was not exercised in this study.

## Public archive check, 1 December 2026

Three development incidents have paired WebTRIS data for every quarter-hour boundary from one hour before to one hour after the first quarter-hour boundary on or after the displayed report time. We selected the first incident in the locked sample order on each road for which the screened report window and all three historical controls had a classification. The [54 readings](public_speed_traces.csv) preserve speed in the source units, volume, detector ID, source URL and the SHA-256 of the decompressed original response. We verified all six response hashes against the committed April-screened detector receipts.

| Road and direction | Public archive ID | Displayed local clock | WebTRIS detector IDs |
|---|---|---|---|
| M1 southbound | GUID1-6043318 | 26 May, 08:59 | 18894, 18895 |
| M6 northbound | GUID1-6048432 | 28 May, 17:34 | 19208, 19224 |
| M4 eastbound | GUID1-6052333 | 31 May, 07:56 | 19044, 19117 |

The Wayback availability API returned no snapshot for each corresponding motorway RSS URL queried at the incident clock. A control query for the BBC homepage on the first date returned a timestamped capture. The May and June Common Crawl collections ended on 21 May and began on 5 June, leaving the entire pilot period between collections. These checks apply only to the named indexes and URLs. The [query receipts](public_archive_checks.json) include the actual Wayback responses and Common Crawl collection dates.

A 2019 Office of Rail and Road report describes a separate NTIS **Daily Aggregated Traffic Data** product containing incidents as well as speeds, including changes received late and incorporated into Day 5 and Day 8 files. The NTIS external design document identifies the subscriber interface as **E33-PublishDATD**. We could not verify a public 2026 extract for these incidents or a subscriber receipt for the first notice body. If a release becomes public, check the Day 1 version, the original message sequence and delivery clocks before scoring. All three incidents above remain development examples. [Office of Rail and Road, pp. 42–43](https://www.orr.gov.uk/media/10534/download#page=42) · [NTIS external interface design, section 3](https://repo.datex2.eu/sites/default/files/WA119-08-007-002-03-05-21%20R3%20E21%20DATEXII%20Subscribers%20EIDD%20v8%2000.pdf)
