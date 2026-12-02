# Finland motorway incident-message experiment

Replay a developmental, chronologically split study. Two 5 km road stretches in each of three metropolitan areas were chosen from station coverage and static road geometry. Each stretch contributes two directed units. Public texts and positions drive the warning policies. All vehicle speeds are reserved for historical outcome construction. All scientific tables correspond to real archived observations.

## Offline reconstruction

Extract the evidence archive and run the following in its Finland directory using Python 3.11+, pandas, numpy, scipy, scikit-learn and matplotlib. The frozen aggregate files, official archive responses and routed axes supplied in the archive permit this replay without network access.

    python features.py
    python provenance.py
    python evaluate.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python models.py
    python diagnostics.py
    python endpoint_audit.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development_models.py
    python traces.py
    python check.py
    python figures.py

The report and figure captions describe units and exclusions. source_receipts.csv.gz gives the URL and SHA-256 of each decompressed provider vehicle file. Each agg/ file records its original row count and the median and valid vehicle count for every five-minute bin, direction and station. Missing station-days are unobserved. The independence table counts unique situations separately from repeated decisions. The candidate and warning tables contain observation outcomes for audit; the models explicitly whitelist historical inputs and exclude these outcome columns from inference.

## Acquisition and scope

acquire.py retrieves weekly bulletin search results. histories.py, recover.py and nationwide.py obtain archived public versions for those situation IDs, with the bundled initial regional screen and a second nationwide retrieval. Version numbers in the returned public history can be nonconsecutive. We preserve the returned version times. A release timestamp is a provider record and can precede receipt by an individual subscriber. No causal connection is inferred between a bulletin and a detector event merely because their times overlap.

inventory.py records detector locations and headings. geometry.py builds the routed axes and verifies route numbers. Two official TMC tables were downloaded from the location catalogue at https://tie.digitraffic.fi/api/traffic-message/v2/locations using the version parameter (1.11.44 and 1.11.45). collect_speed.py reproduces aggregates from the public raw vehicle files. The replay archive includes archived derivatives; provider revisions can change future downloads. Static geometry was retrieved in December 2026. Station-day data are Finland local time. Archived message times include UTC offsets.

## Attribution

Source: Fintraffic / digitraffic.fi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original traffic data and documentation](https://www.digitraffic.fi/en/road-traffic/) and [terms](https://www.digitraffic.fi/en/terms-of-service/). Modifications include spatial matching, five-minute aggregation, filtering, labels and warning statistics. Road geometry © OpenStreetMap contributors, [ODbL and attribution](https://www.openstreetmap.org/copyright), routed with OSRM via routing.openstreetmap.de. See the original providers' terms and warranties.

## Exposure

The protocol was committed to rtqayyum/nature-llm before the first Finnish label analysis (de9eaf5). Study dates, outcomes, candidate construction and algorithms are developmental. Test weeks are now exposed; future independent testing needs fresh dates or geography. California development captures belong to a separate exposure record. The UK transfer, alert extraction and UK motorway results retain their existing records.

The release also includes the post-exposure endpoint diagnostic and fitted-model stress test described in EXPOSURE.md. After the main analysis, run endpoint_audit.py, development_models.py, traces.py and check.py before figures.py, then render_report.py to rebuild the PDF (reportlab and pillow required). Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for model replay. Publication-contact fields are omitted from the bundled bulletin JSON. All analysis inputs are retained. Data tables report development and test splits separately.

For a fresh GitHub checkout, run python rebuild_online.py from the Finland directory. It downloads the historical vehicle files and bulletin histories and performs the analysis. The published result tables and protocol are the dated reference; changes in source data or routing may affect a fresh online run.
