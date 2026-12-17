# Can incident messages support early motorway warnings?

Dutch motorway development study | Final review, 17 December 2026

## Decision

Keep submission on hold and reserve new roads and dates. All three models cleared the data requirement for fitting. At equal workload, every policy exceeded both limits. Gradient boosting caught one more slowdown than the named section on calibration, at a cost of 116 false warnings for four hits. The only qualifying score cutoff had one closed warning, which the named control also got right.

## What the feeds could support

Nine afternoons on A1, A2, A4 and A12 yielded 1,391 distinct eligible situations. Only two carried a traffic-control-centre confirmation, too few to assess that subgroup. Independent loop speeds supplied 219,528 valid section-minutes and 152 new slowdowns. Sixteen lacked a complete 45-minute bulletin history. Of the remaining 136, 56 (41.2%) had an eligible bulletin 15–45 minutes earlier on the named or either of two upstream sections. This measures warning opportunity at first receipt.

All nine archived summaries reproduced. Each hosted date entered once. We excluded the overlapping local pilot, unverified HPC windows, 10 December without a hosted session, the cancelled 11 December capture and time between windows. Pending warnings lacked follow-up to minute 47. Closed warnings with incomplete verification count against the unverified limit.

## Original comparisons across nine dates

| Policy | Issued | Hits | False | Unverified | Pending | Lead (min) |
| --- | --- | --- | --- | --- | --- | --- |
| Named | 930 | 21 | 475 | 113 | 321 | 27.6 |
| Named plus upstream | 1,432 | 33 | 738 | 183 | 478 | 28.9 |
| Named, paired | 745 | 14 | 377 | 88 | 266 | 27.4 |
| Upstream, paired | 745 | 19 | 360 | 100 | 266 | 32.6 |

Adding the upstream location produced 12 more hits and 263 more false warnings across 502 extra warnings. The primary policies shared 19 directed onsets. Lead times matched for 18, with one 10-minute gain for the extension. Lead is the median time from receipt to onset among hits.

Each original paired arm closed 479 warnings. Named and upstream had 26.9 and 18.9 false warnings per hit and 18.4% and 20.9% unverified, respectively. Upstream hit yield increased by 1.04 percentage points (exploratory 95% date jackknife interval −1.09 to +3.18). Only two onsets were common. Upstream warned 10.0 minutes earlier on A4 on 8 December and 7.0 minutes later on A12 on 9 December.

## Model comparison on calibration dates

## Audited support and candidate scores

The 2–9 December fitting period yielded 38 road-verified positive situation IDs, reduced to 34 after linking possible repeats. The 10–16 December calibration period yielded 18 IDs and 17 after the same audit. Both passed the required 30 and 10. The 16 December session added eight audited positives, 158 eligible situations, zero confirmations and six reachable slowdowns among 16 with full histories out of 19 observed.

We fitted preprocessing and models on 972 verified candidate rows from the fitting period. The 2 December archive lacked road codes. Across 14–16 December we scored all 1,146 candidates from 441 road-verified situations, including 427 pending and 119 unverified. Only the 600 verified rows (19 positive) entered ranking metrics. Several rows can describe the same situation or onset.

| Model | ROC AUC | Average precision | Upstream choices |
| --- | --- | --- | --- |
| Logistic regression | 0.795 | 0.179 | 0/210 |
| Gradient boosting | 0.796 | 0.159 | 91/210 |
| Neural network | 0.817 | 0.118 | 64/210 |

The neural network reached its specified 400-iteration limit without convergence. We retained that run. Ranking includes the second upstream candidate. The routing comparison below uses only the named and first upstream sections.

## Exploratory routing at equal workload

We specified routing and cutoffs on 15 December after viewing eight windows. In receipt order we reserved both locations for 60 minutes, choosing the higher score with ties going to the named section. Masking outcomes reproduced the selected actions. Each policy issued 210 warnings on the same issues, with 136 closed and 74 pending. The limits were four verified false warnings per hit and 10% unverified among closed warnings.

| Policy | Hits | False | Unverified | False/hit | Unverified % | Lead (min) |
| --- | --- | --- | --- | --- | --- | --- |
| Named | 3 | 114 | 19 | 38 | 14.0 | 28.9 |
| Upstream | 2 | 112 | 22 | 56 | 16.2 | 41.1 |
| Logistic regression | 3 | 114 | 19 | 38 | 14.0 | 28.9 |
| Gradient boosting | 4 | 116 | 16 | 29 | 11.8 | 33.1 |
| Neural network | 2 | 114 | 20 | 57 | 14.7 | 26.0 |

Relative to named, boosting gained 0.74 percentage points in hits per closed warning (exploratory 95% date jackknife interval −5.30 to +6.77). The neural difference was −0.74 points (−3.90 to +2.43). Three dates give fragile intervals. Logistic regression always chose named. Leads matched exactly on the three, two and two onsets shared with named by logistic regression, boosting and the neural network, respectively.

## Cutoffs and independent validation

## One completed warning determined the cutoff

We swept distinct maximum scores on the shared calibration schedule, retaining ties. Eligible cutoffs required a hit and both burden limits. We maximized hits, then minimized false and unverified warnings, then preferred the higher cutoff. Gradient boosting and the neural network had no qualifying cutoff.

The logistic score threshold of 0.9402977720837333 retained three of 210 issues. The two highest scores were pending. The sole closed warning on A4 on 16 December preceded the 14:22 UTC onset by 15.94 minutes. Logistic and named each recorded one hit, zero false and zero unverified. Upstream recorded one false and no hits on the same closed issue. Each control had the same two pending cases. A single calibration-selected outcome cannot establish either a stable burden rate or incremental benefit.

## How much independent exposure would be needed?

For a boundary sensitivity, we required full bulletin history and at least 32 minutes after onset so a warning issued 15 minutes before onset could mature. The original named and upstream arms caught 11 and 14 of 93 slowdowns. One was shared and 23 were discordant. The upstream difference was +3.23 percentage points (exploratory 95% interval −8.09 to +14.54). Intervals delete one date at a time and use a t multiplier with one fewer degree of freedom than dates.

For a 95% interval with a five-percentage-point half-width, the paired variance estimate 23/93 minus (3/93) squared gives 379 independent onsets. The 93 events came from 12 partially observed corridor-weeks. At that intensity the planning estimate is 49 comparable corridor-weeks under independence, or 74 and 98 with variance multipliers of 1.5 and 2. These scenarios use the original controls. Recalculate discordance, event yield, clustering and burden precision for any selected model before setting the test size.

## Conditions for a future test

No model or cutoff is ready to lock. First demonstrate a reproducible operating point across development dates with enough closed warnings to estimate both limits. Before accessing untouched roads and later dates, freeze the fitted pipeline, features, model weights, cutoff, tie handling, comparator, warning budget, cooldown and missing-data rules.

Prespecify paired event capture at matched workload, minimum exposure, an effect target and a stopping rule. Use paired corridor-week blocks with dependence across repeated roads and shared weeks accounted for. Lock a 95% interval procedure, upper confidence bounds for both burden limits and shared-onset lead comparisons. Evaluate once on reserved data.

## Replay record

[Updated manuscript](evidence/49805593311/Dutch_Motorway_Pilot_updated.pdf) · [Daily counts](evidence/49805593311/days.csv) · [Inputs](evidence/49805593311/inputs.csv) · [Audit](evidence/49805593311/learning_gate.json) · [Paired controls](evidence/49805593311/paired_validation.json) · [Calibration metrics and thresholds](evidence/49805593311/calibration_report.json) · [Scored candidates](evidence/49805593311/calibration_all.csv) · [Actions](evidence/49805593311/calibration_actions.csv)

Follow the [final development replay](README.md#final-development-replay) in a fresh directory. Python 3.12.16, pandas 2.2.3 and scikit-learn 1.8.0 were used with one OpenMP and OpenBLAS thread. The model intervals apply the paired difference function in paired_validation.py to daily closed counts and hits in calibration_actions.csv, using named as the reference. The daily closed counts were 41, 49 and 46. Named and logistic hits were 1, 0 and 2. Boosting hits were 0, 1 and 3. Neural hits were 1, 0 and 1.

Source data were distributed by [NDW](https://opendata.ndw.nu/). The final [workflow](https://github.com/rtqayyum/nature-llm/actions/runs/49805593311) completed successfully. The [exposure record](EXPOSURE.md) documents observation boundaries and archive integrity.
