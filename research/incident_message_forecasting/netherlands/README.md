# Dutch motorway warning study

Start with PROTOCOL.md for the target and the exposure boundaries. These scripts use public NDW files. Prediction inputs are a first-observed accident or vehicle-obstruction report and a static directional map. Independent loop-derived travel times verify the outcome.

A bounded collector, with Python 3.11 or later, needs numpy, scipy and lxml. The graphics script additionally needs matplotlib. From this directory run:

    python capture.py --minutes 150 --interval 60
    python network.py
    python extract.py
    python score.py
    python report.py
    python bundle.py

The one-minute snapshots and receipts are stored locally. Each file is keyed by the SHA-256 of the downloaded bytes; exact receive time is logged in UTC. Only matched v2/v3 loop metadata with consistent route lengths can enter the section network. Start a new acquisition in a clean directory for each independent session. Retaining earlier raw files permits a repeat extraction.

The compact evidence archive retains the selected network, version/receipt history, independently derived section speeds and their source digests. Run score.py against its verified/ data and receipts.jsonl to replay event identification, exposure checks, cooldowns and warning adjudication offline. The score tables explicitly distinguish pending horizons from incomplete outcomes. Each exposure window is a development sample; time outside the window is unobserved. Roadside observations under the NDW feed can be automatically distributed or operator-confirmed. The confirmed flag is carried through the analysis. Public feed names and original documents: https://opendata.ndw.nu/ and https://docs.ndw.nu/producten/situatieberichten-v3/actueel-beeld/ . Source: Nationaal Dataportaal Wegverkeer (NDW); data are filtered, spatially matched and aggregated.

For multiple overlapping archives use python cohort.py archive1.zip archive2.zip --output pooled in a fresh output directory. It verifies manifests, combines earliest receipts, rebuilds each UTC date and reports each onset once. Run python learning.py pooled to apply the independent-positive gate. Candidate features are limited to time of receipt, report and geometry. For the planned December collection, 2–9 December are fitting dates and 10–16 December are calibration dates. Check confirmation and possible repeated incident reports before interpreting scores. The check script validates event and receipt ordering and common workloads. Raw protocol and outcome semantics are identical across dates. The learning step requires pandas and scikit-learn 1.3 or later.

For a complete capture run python finalize.py. This adds the official VILD road-number check, an independently replayed road-agreement sensitivity, a PDF and source diagnostics. It requires reportlab and Matplotlib 3.9 or newer. A source ID distributed in Actueel beeld can be marked unknown to the traffic control centre. Data marked that way are described as publicly distributed rather than confirmed. The Dutch archive is separate from the original Finnish development study.

## Final development replay

Use a fresh directory for each pooled replay. Include each completed hosted ZIP once, including the newest artifact if it has not been archived here yet. The commands below assume all completed sessions have been placed in their evidence folders. Use Python 3.11+, pandas 2+, NumPy, SciPy, lxml and scikit-learn 1.3+.

    python cohort.py evidence/*/Dutch_Motorway_Evidence.zip --output pooled
    python paired_validation.py pooled
    python learning.py pooled

Inspect `days.csv` and `learning_gate.json` first. Training uses 2–9 December 2026 and calibration uses 10–16 December. Positive support requires official road agreement, a timely positive, distinct situation IDs and the source audit's conservative repeat collapse. Ten qualifying calibration IDs on 14–15 December represent nine independent positives. The 30/10 minimum applies after this audit. The learning script stops before fitting when either minimum is missed. It uses the original predictors and three model specifications. Only the training split supplies fitted preprocessing parameters.

### Calibration diagnostics added 15 December

The evaluation below is exploratory. We specified it after reviewing the first eight development windows and before receiving the final window. The original protocol, two primary policies and original paired comparison retain their definitions. Keep every other corridor and future date outside this replay.

* `calibration_scores.csv` preserves the labeled candidate output. `calibration_all.csv` includes pending and unverified candidates, which also receive scores. `calibration_report.json` gives candidate-level ROC AUC and average precision on verified outcomes across ranks 0–2. Multiple candidates can refer to one situation or slowdown. Count hits and warning burden from actions.
* For a common workload, consider road-verified issues with a named and first upstream section, in receipt order and then situation ID order. Reserve both locations for 60 minutes when accepting an issue. This conservative shared schedule keeps the cooldown valid even when a model switches between locations. All five policies issue one warning per accepted issue. Each model chooses the higher-scored location, favoring the named section for a tie. `calibration_actions.csv` records the selected locations and outcomes. Group by directed section and onset to audit hits. This schedule is stricter than the two-arm descriptive pairing.
* For a separate abstention analysis, sweep distinct maximum scores on that fixed schedule, including ties. A threshold needs at least one hit, at most four verified false warnings per hit and at most 10% unverified among closed warnings. Exclude pending horizons from the closed count. Maximize hits, then minimize false and unverified counts, then prefer the higher cutoff. A null cutoff means no qualifying operating point. The two controls at each selected cutoff use precisely the same issues. A cutoff selected on calibration can overfit even a single hit. Report the absolute workload and hold any claim for independent testing.
* `paired_validation.json` reports the two original paired policies. The date jackknife deletes one date at a time and uses a t multiplier with dates minus one degrees of freedom. The exploratory event sensitivity requires full bulletin lookback and at least 32 minutes from onset to window end, allowing the latest eligible issue to reach its +47 minute verification horizon. The planning scenarios assume a 95% interval with a five percentage point half-width and use observed paired discordance. Re-estimate for a frozen model and real corridor-week dependence before any confirmatory study.
