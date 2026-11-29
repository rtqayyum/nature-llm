# Internal review of report-transition labels

Fix the sample before displaying its messages. Partition the 9,050 development events by whether native fields and resolved rule roles ever changed from the first version. These four groups are disjoint. In each group take eight events in ascending SHA-256 order of "persistence-transition-review-v1/<event_id>", breaking ties by event ID. Review 32 events in total. This stratified audit tests the transition definitions; its unweighted fractions cannot estimate archive-wide prevalence.

For each event read the first message and the first native-change message if present, otherwise the first rule-change message, otherwise the last archived message. Also read the final message. Use the complete available context in those records. Record whether the chosen transition reports restoration of the original specific operational instruction, partial or different instructions, a newly introduced instruction, parser/wording ambiguity, or no interpretable end. Record whether delays remain explicit. A return to scheduled station calls can end a particular skip/local/turnback instruction while delays continue. Distinguish the endpoint of that instruction from the endpoint of the entire incident.

No observed signature change and a final unchanged message cannot establish physical persistence or a restoration time. A signature change can also be a parser omission or an instruction for a separate planned-work reminder. Record the exact reading and all message IDs.

This is one internal AI-assisted reading of exposed January–May 2026 texts. Demand counts, model errors and candidate confirmation periods are withheld. These annotations do not train or tune a forecasting model in this audit.
