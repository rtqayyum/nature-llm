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
