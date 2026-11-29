# Revised study of operational updates and mobility forecasts

**Decision, 29 November 2026.** The fixed NYC revision pilot and completed manuscript report descriptive train-feed clock ordering and mixed forecasting evidence. The registered May role comparison remains closed. The pilot gives no basis for a Nature Communications claim of superior demand forecasting or useful passenger-warning time. [Pilot results](early_warning/pilot50/README.md) · [Completed manuscript](../../../paper/nyc_alert_forecasting.pdf)

Started 29 November 2026. January–May 2026 NYC, previously inspected August 2026 NYC and May 2025 Boston are development data. The completed transfer and May role studies keep their recorded outcomes.

## Hypothesis

At an hourly forecast origin, a representation of the most recently reported operational state, its expected persistence and the stations on affected service segments improves next-hour subway-entry and nearby bike-departure forecasts beyond numerical histories, current native alert fields, elapsed time and full-text baselines.

Expected persistence discounts instructions likely to expire before or during the target hour. Dated route topology projects an explicitly described segment onto affected stations, allowing unmentioned stations to receive context. Directions, exceptions and uncertainty need explicit handling. A learned model estimates demand responses for each mode. The predictive contribution of persistence and topology remains untested.

## Measured diagnosis

All four original boosted heads were refitted and matched the published predictions. Each contained 1,400 internal tree splits and selected zero Qwen-name or Qwen-role splits. Every Qwen column retained two bins. Operator training had 1,693 locally assigned rows out of 190,606 (0.888%). May had 390 out of 46,621 (0.837%). Lag-free training had 1,317 out of 146,434.

The added columns existed and varied, while the trees ignored them. This diagnosis alone cannot identify whether extraction quality, sparsity, redundancy or conditional interactions caused the lack of use. [Models](diagnosis/models.csv) · [Feature prevalence, bins and splits](diagnosis/features.csv)

## First development replay

At each existing target-hour start, select the latest message timestamped at or before that origin, including exact-boundary messages. Keep current native fields, issue age, update age and revision count common to both arms. Train a full-text model on earlier current-message snapshots, then pass original and updated texts through that same fitted head. Fit TF-IDF and the 16-component SVD only on training incidents. Retain existing chronology, purges, histories and paired station keys.

This introduces an hourly decision time. The completed May study issued forecasts at the first notice. Latest-update information belongs to the new origin.

The builder recovered 7,973 paired notice origins across January–May. In May, 1,020 of 1,593 had a revision available, 1,019 changed text, and 760 changed text while retaining the same native route and status. This inclusive rule differs from the earlier strictly-between timing audit. [Source hashes and counts](development_updates/summary.json)

| Development forecast | Subway MAE | Bike MAE |
|---|---:|---:|
| Weekly seasonal | 84.380687 | 7.851440 |
| Current native fields and age | 84.660867 | 7.749444 |
| Updated text with shared current native fields and age | 84.675707 | 7.748643 |
| Original text through the same updated-text head | 84.808143 | 7.746658 |

Updated text changed 29,744 subway and 16,515 bike predictions. Subway MAE improved about 0.156% against stale text; bike MAE worsened about 0.026%. Weekly seasonal still had lower subway error. This exploratory replay establishes no practical improvement. Confirmation outcomes remain unopened. [Scores](pilot_results/scores.csv) · [Forecast hashes](pilot_results/forecast_receipt.json)

## Sparse-response diagnostic and label feasibility

A follow-up direct correction can use sparse role features, but its three rolling development folds produced negligible or harmful changes against weekly seasonal. The operational-state ledger identified 2,692 native transitions and 2,222 rule-signature transitions across 9,050 initial notices. These candidates need review before fitting a persistence model. [Direct correction results](sparse_correction/README.md) · [Reported-state supervision](persistence/README.md)

## Next development experiment

1. Audit a prespecified sample of current-message operational states from exposed periods. Compare Qwen, rules and an internal reference. Require source spans for segment boundaries and restoration, with an explicit unknown state.
2. Fit a discrete-time survival model for remaining instruction persistence. Train labels may use later versions of training incidents. Prediction features stop at the origin. Distinguish reported restoration from physical service restoration. Censor cases without reliable closing reports.
3. Build dated route-segment features from GTFS available at the origin. Check branches, directions and intermediate stops. Use the fixed 500 m station-to-dock rule with preperiod mapping.
4. Fit a pooled regularized response model with station and mode effects. Use an additive event correction to a strong numeric baseline so sparse features have a direct response path. Match tuning access across controls.
5. Compare numeric-only, current native/age, current text, rules with topology, Qwen without topology, topology without persistence and the complete model. Include station-name and role-exchange controls. Select the practical comparator on development validation.
6. Evaluate rolling chronological development folds. Report every arm, extraction failures, incident support and ordinary-hour performance. Establish a development gain before allocating a larger LLM campaign.

Duration and demand heads are separate fitted components. Out-of-fold duration predictions must supply demand-model training features. Inference uses estimated remaining duration. Realized future duration cannot enter forecasting features.

## Fresh evidence and decision rule

Candidate independent blocks are NYC September–October 2026 and Boston September–October 2025. These are provisional reservations pending the full exposure-ledger and data-availability checks. Neither texts nor outcomes were retrieved for this revision. Check coverage and release dates before finalizing the blocks. Settle definitions, model choice and sample-size needs on development data.

Before opening confirmation outcomes, lock the model, strongest eligible comparator, hourly origins, incident groups, mapping vintages, missing-data rules, source receipts and analysis script. Purge linked incidents across splits. Preserve each hourly network and both modes together in paired time-block resampling. Select block length and precision needs from development dependence diagnostics. Timestamped prospective captures are preferable where historical public vintages cannot reconstruct available inputs.

The provisional planning target is at least **3% equal-mode MAE reduction** on the fixed disruption-exposed population against the strongest development-selected comparator, with a paired 95% interval above zero. Report every city and mode, and ordinary-hour risk. A provisional 1% ordinary-hour MAE deterioration limit is a guardrail to assess with uncertainty. These are chosen planning thresholds. Freeze the final minimum useful effect and precision target before confirmation. Insufficient incident support leads to a feasibility conclusion.

A Nature Communications decision requires replicated improvement, a demonstrated contribution of persistence/topology beyond current text and structured fields, credible origin-time inputs and a substantial transport finding. A successful benchmark still needs a separate editorial assessment.

## Closest prior work

- Fang, Zha and Di study incident-duration prediction from transit alert sequences with language models. Duration forecasting itself is established. https://doi.org/10.1016/j.trc.2026.105802
- Zhang and Soriguera describe text-derived spatial perturbation fields for Barcelona bike demand. Semantic spatial propagation itself is established. https://arxiv.org/abs/2610.03834
- Tan et al. motivate matched simpler and randomly initialized controls for pretrained-language-model claims. https://papers.nips.cc/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html
- GTFS guidance distinguishes communication and impact periods. https://gtfs.org/resources/mobilitydata-recommendations/gtfs-realtime-service-alerts/guidelines/

The contribution to evaluate is calibrated persistence and timestamped network state for multi-mode demand forecasts under successive updates. Priority and novelty require further comparison.

## Reproduce

From the repository root with the existing source caches.

~~~bash
root=research/alert_study/revised_hypothesis
python "$root/diagnose_head.py" "$CACHE" "$NOTICE_CACHE" "$root/diagnosis"
python "$root/build_updates.py" "$CACHE" "$root/development_updates"
python "$root/pilot.py" "$CACHE" "$root/development_updates/snapshots.jsonl" "$root/pilot_results"
~~~

Full snapshots and pilot predictions are reproducible local outputs. This checkpoint publishes source receipts, diagnostic tables, scores and code.

## Persistence-label review checkpoint

A fixed internal reading of 32 development events showed why first state changes cannot automatically stand for instruction end times. Six of 24 change-flagged sample cases explicitly ended at least one instruction; eleven introduced new instructions. The proposed next target is instruction-specific reported restoration, with explicit ambiguity and censoring treatment. [Reviewed source messages](persistence/review/README.md) · [Supervision specification](persistence/INSTRUCTION_LABELS.md)

## Early-warning feasibility

Four raw train-feed snapshots bracket two published NYC endpoint revisions. This enables a development comparison of when new stopping instructions appear in each source and whether those instructions help forecast hour-ahead rail and bike volumes. [Evidence, research alternatives and recommended pilot](early_warning/README.md)
