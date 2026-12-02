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
