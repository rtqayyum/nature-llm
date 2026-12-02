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
