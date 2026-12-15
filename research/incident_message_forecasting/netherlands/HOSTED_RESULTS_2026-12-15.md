# Dutch motorway feasibility through 15 December 2026

The 2–9 December fitting period supplied 34 independent positive situations against the minimum of 30. The two usable calibration dates, 14 and 15 December, supplied ten positive situation IDs. One possible repeat reduced the independent count to nine. Fitting requires one more independent calibration positive by 16 December. Submission remains on hold.

On 15 December, 162 new eligible situations included both confirmed reports. Of 17 observed slowdowns, 14 had complete histories and seven were reachable. Requiring the bulletin road code to agree with the map retained 155 situations and five reachable slowdowns. The new window contributed five independent calibration positives after checking for repeated reports.

The eight hosted windows on A1, A2, A4 and A12 contained 1,233 distinct eligible situations. Two carried a traffic-control-centre confirmation, too few for a confirmed subgroup analysis. Across 193,542 valid section-minutes, speed measurements identified 133 new slowdowns. After excluding 13 with incomplete bulletin histories, 50 of 120 (41.7%) had a potentially usable report 15–45 minutes before onset. This measures opportunity to warn across the named and two upstream sections.

## Warning performance

| Policy | Issued | Hits | False | Unverified | Pending |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named section | 818 | 18 | 418 | 103 | 279 |
| Named plus upstream | 1261 | 29 | 646 | 169 | 417 |
| Named, paired | 649 | 12 | 331 | 79 | 227 |
| Upstream, paired | 649 | 18 | 310 | 94 | 227 |

Adding a second warning yielded 11 more hits and 228 more verified false warnings across 443 extra warnings. In the separate equal-workload comparison, each policy issued 649 warnings. Of these, 422 closed and 227 were still pending when collection ended. The named section produced 27.6 verified false warnings per hit and 79/422 (18.7%) unverified. Upstream produced 17.2 false per hit and 94/422 (22.3%) unverified. Both exceeded the limits of four false per hit and 10% unverified.

Median first-receipt-to-onset delays were 27.4 minutes for the 12 named-section hits and 32.1 minutes for the 18 upstream hits. Only two directed section-onsets were common to both policies. Upstream warned 10.0 minutes earlier on A4 on 8 December and 7.0 minutes later on A12 on 9 December. The different sets of hits preclude inferring a consistent timing gain from the two medians.

Verified hits per closed warning were 12/422 (2.84%) and 18/422 (4.27%). The upstream difference was +1.42 percentage points. An exploratory 95% interval from deleting one capture date at a time spans −0.92 to +3.76 points. This describes eight dates on four recurring roads. The interval includes zero and each arm has substantial missing verification.

## Requirements for independent validation

For a separate sensitivity analysis, require full bulletin history and at least 32 minutes of follow-up after onset so even a warning 15 minutes before onset could mature. Among 81 such slowdowns the named policy caught nine and upstream caught 13. One was common and 20 were caught by exactly one policy. The difference was +4.94 percentage points (exploratory date jackknife 95% interval −7.68 to +17.56).

For planning only, suppose a future paired comparison targets a 95% interval with a half-width of five percentage points. Using the observed paired variance of 20/81 minus (4/81) squared gives approximately 376 independent onsets. The 81 eligible onsets came from 12 partially sampled motorway-weeks. At that sampling intensity, the estimate is 56 comparable motorway-weeks under independence, or 84 and 112 assuming variance multipliers of 1.5 and 2. Recalculate using the selected policy and observed clustering before opening new geography.

After the independent-positive requirements are met, fit logistic regression, gradient boosting and a neural network on fitting dates only. Score all eligible road-verified calibration candidates, including cases with incomplete outcomes. Compare warning counts, hits and burden on identical issues. The additional routing and threshold analyses were designed after observing these development windows. Performance at a calibration-selected threshold remains exploratory.

Before independent testing, lock the model, preprocessing, threshold, comparator, workload, cooldown, uncertainty method and exposure target. Evaluate once on untouched corridors and later dates. Report paired event-level differences and both burden limits. Keep new roads reserved while feasibility is unresolved.

The overlapping local pilot, unverified HPC windows, 10 December without a hosted run, the failed 11 December capture and time between windows contribute no observations. All eight archived daily summaries reproduced from receipts and speed extracts.

[Evidence, updated manuscript and analysis tables](evidence/49548652156/) · [Replay and calibration procedure](README.md#final-development-replay)
