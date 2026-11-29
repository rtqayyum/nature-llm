# Internal transition-label review

On 29 November 2026, one internal AI-assisted reader reviewed 32 development events. The fixed sample took eight hash-selected cases from each combination of native-field and rule-signature change. The four archive strata contain 6,027, 331, 801 and 1,891 events. The sample is stratified; its unweighted fractions do not estimate archive-wide prevalence. Demand counts and forecast errors were withheld.

| Reading of the selected transition | Cases |
|---|---:|
| New operational instruction introduced | 11 |
| Explicit restoration of the original instruction | 5 |
| Restoration of one component, another unresolved | 1 |
| Existing instruction omitted without explicit restoration | 5 |
| Cause addressed while delays continue | 5 |
| Different operational instruction substituted | 1 |
| Native metadata changed with operational text unchanged | 1 |
| No interpretable end in available messages | 3 |

Among the 24 sampled events flagged as changed, six selected updates explicitly ended at least one original operational instruction. Eleven introduced a new instruction. The final message mentioned delays in 31 of all 32 cases. A specific reroute or skipping instruction can end while delay recovery continues. Metadata changes, rule-signature changes and complete incident recovery therefore require separate labels.

For example, event 246660 retained the same operational wording while its native fields added the R route and delays. Its first metadata transition was four minutes after issue, yet its final message still described rerouting. Event 243389 explicitly restored express stopping after local operation while retaining delays. In event 240806, express stopping resumed but the lower-level boarding instruction was not explicitly resolved.

The review supports changing the persistence target from time to the first state change to **time until an explicit report ends a specific operational instruction**. The original event-level change ledger remains a candidate screen. It must not automatically supply service-restoration labels.

[Selection protocol](PROTOCOL.md) · [Sample IDs and source version IDs](sample.csv) · [All readings](readings.csv) · [Source message projections](cases.jsonl) · [Counts](summary.json)

The reviewed text is development material and the classifications come from a single reader. Independent annotation and a larger sample are required to quantify label reliability. In particular, omissions and partial restorations require clause-level interpretation.

## Reproduce selection

~~~bash
root=research/alert_study/revised_hypothesis/persistence/review
python "$root/prepare_review.py" "$CACHE" "$root"
~~~

The replay verifies the five original source hashes before producing the sample and message projections. It reproduced the prespecified sample SHA-256 exactly.
