# Feasibility of labels for reported operational-state changes

The first ledger covers 9,050 initially issued January–May notices and their 21,518 archived version rows from the five pinned source captures. It compares every later message with the first message within the same event ID.

| Observed item | Events |
|---|---:|
| Changed native routes or status at a later version | 2,692 |
| Changed the resolved rule-parser station/role signature | 2,222 |
| Had a resolved rule role at first issue | 1,100 |
| Had a first-issue role and a later changed role signature | 1,048 |

These are observable report transitions under the frozen parser. They are candidates for reviewed supervision. They do not identify physical service-restoration times or prove that an instruction ceased to hold when its signature disappeared. Planned work, partial restoration, wording coverage and missing final updates require explicit review.

The ledger records first-alert IDs, first observed transition-alert IDs, elapsed minutes, version counts and final available record times. Later messages are used only in this label-feasibility audit. A persistence model's input must be cut at its forecast origin; supervised future changes would appear only on training labels.

Before fitting the planned survival component, audit a fixed sample of transition positives and apparent no-transition cases. Classify full restoration, partial change, changed applicability, parser failure and ambiguous closure. Obtain censoring bounds from documented source coverage, independent of eventual outcomes. Choose whether the estimand is duration of reported instructions or duration of measured operational disruption. Physical duration requires corresponding operational evidence.

The existing alert sources support a reported-state task immediately. Whether that estimated persistence improves demand forecasts remains the hypothesis under development. [Source hashes and counts](ledger/summary.json) · [First observed transitions](ledger/events.csv)

~~~bash
root=research/alert_study/revised_hypothesis/persistence
python "$root/build_ledger.py" "$CACHE" "$root/ledger"
~~~

## Completed internal review

The 32-case stratified review found that first transitions mix newly added instructions, restoration, omitted wording and metadata changes. The proposed supervision unit is now a specific operational instruction, with an endpoint that explicitly reports its restoration or replacement. [Readings and source projections](review/README.md) · [Label specification](INSTRUCTION_LABELS.md)
