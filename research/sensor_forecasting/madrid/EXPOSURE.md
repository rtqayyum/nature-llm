# Madrid sensor study exposure record

This record applies to the new sensor study only.

| Stage | Permitted access and recorded action |
| --- | --- |
| Protocol commit 5d19ae9 | Inspected July monitor geography, municipal field definitions, archive headers, source hashes and released MMTD shapes. Selected the August 2024 municipal archive, threshold, splits and comparisons before using urban outcomes for model development or evaluation. |
| Map and fitting | Used July locations. An initial map split the street prefix “PºCastellana” from “Pº Castellana”. Map review found the alias before any calibration accuracy was reviewed or holdout outcomes scored. Rebuilt geography, panel, all predictions and comparisons. The corrected catalogue contains 1,565 candidate donor sites and 48 designated streets. The provisional fit is superseded. |
| Calibration and forecast lock | Fitted using August 1–14 on 24 fitting streets. Compared designs using August 15–21 on eight other streets. Chose learned placement at 157 sites. Saved a SHA-256 digest of each of nine forecast archives and the calibration table before scoring August 22–31 on 16 held-out streets. Constructing the raw quality-controlled panel involved all dates. The forecasting code read held-out donor inputs and generated scores without accessing held-out target labels. |

Municipal data attribution is in sources.json. The six-domain transfer and NYC alert studies have separate exposure and review records.
