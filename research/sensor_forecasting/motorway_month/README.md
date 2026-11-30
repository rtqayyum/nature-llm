# A month of sustained motorway slowdowns in three regions

The subsequent external test on the M4, M25 and M40 is complete. [Slough warning study and manuscript](../external_warning/README.md)

**1 December 2026.** The three development months contain 638 spatially corroborated episodes across seven named motorways. All three regions met the predeclared planning criteria to proceed to a fresh regional forecasting test. Event counts are measures of data availability.

| Region and census month | Eligible / sampled sites | Directional sections with events / sampled | Corroborated episodes | Counts in the four full weeks | Final partial week | Largest section share |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Madrid, Aug 2024 | 76 / 85 | 12 / 14 | 112 | 27, 25, 18, 32 | 10 | 25.9% |
| Greater Manchester, Sep 2025 | 56 / 85 | 14 / 18 | 213 | 42, 51, 57, 47 | 16 | 22.5% |
| West Midlands, Sep 2025 | 49 / 89 | 18 / 18 | 313 | 63, 77, 77, 69 | 27 | 15.7% |

Madrid covers the two carriageways of the M-30. Greater Manchester covers the M56, M60 and M62. The West Midlands covers the M5, M6 and M42. Sectors are directional five-kilometre bands. England used a map-only sample drawn from the contemporary active-site catalogue, which can favour surviving equipment. Named roads and sectors have different levels of independence. Each region represents one month in its own season.

A slowdown started after two clear quarters when a detector recorded at least two quarters at or below 60% of its previous week's nighttime reference speed. The primary count joined overlapping or nearby runs on the same carriageway, required corroboration by two detectors separated during map selection, and counted the connected episode once. Of the 638 episodes, 256 crossed a section boundary. Counts use source-clock times. Physical causes and exact vehicle delays are unobserved.

At 50% of reference speed, the corresponding regional counts were 76, 177 and 276. At 70%, they were 133, 272 and 375. Admitting reported zero speeds with positive flow produced the same primary counts. Coverage was uneven. Two adjacent eligible monitors reported together during 99.8%, 77.0% and 87.7% of sampled section-quarters, respectively. The planning criteria concern event support. The numbers do not establish a forecasting improvement.

An independent onset and graph calculation reproduced the complete composition of all 1,429 components, including those at a single site, and all 3,065 local runs. Direct inspection of both source formats reproduced four speeds and confirmed positive flow at each of six example detectors.

[Registered design](PROTOCOL.md) · [Regional results](regional_results.json) · [Section by week](section_week.csv) · [Detector coverage](site_coverage.csv) · [Sensitivity](sensitivity.csv) · [Examples traced to original sources](verified_examples.csv) · [Independent audit](audit_receipt.json) · [Separate exposure record](EXPOSURE.md)

## Reproduction

The [normalized observations](observations) include reported speed in km/h, original flow units, record presence and quality flags. English flow is vehicles per quarter and Madrid reports an hourly-equivalent intensity. Only the presence of positive flow enters the census. The [observation manifest](observation_manifest.json) gives the dates, carriageways and SHA-256 hashes. Use Python with NumPy, pandas and SciPy. Run in a working copy from this directory. A replay with just the archived observations takes these commands.

```bash
python archive.py restore /tmp/motorway-census
python census.py /tmp/motorway-census
```

To rebuild from source, download the municipal monthly archives named in [the catalogue manifest](catalogue_sources.json) into a separate cache. Run `python acquire.py "$CACHE" --frozen-map` to download the 174 English site reports at the published locations. Run `python panels.py "$CACHE"`, `python census.py "$CACHE"` and `python audit.py "$CACHE"`. Each English download is recorded with its site, URL, byte count and raw SHA-256. The original July site map and the UK catalogue snapshot matching the manifest enable exact map selection with `acquire.py` without the frozen-map flag. [Site inventory](inventory.csv) · [WebTRIS request receipts](webtris_sources.csv) · [All event components](all_components.csv.gz) · [Individual site runs and speeds](site_run_trace.csv.gz)

Data sources are Ayuntamiento de Madrid, CC BY 4.0, and National Highways, WebTRIS open traffic flow data. The analysis selects mainline locations, harmonizes speed units and constructs the reported events. [Madrid data and terms](https://datos.madrid.es/pages/condiciones-de-uso) · [WebTRIS dataset and open access terms](https://findtransportdata.dft.gov.uk/dataset/webtris-traffic-flow-api)
