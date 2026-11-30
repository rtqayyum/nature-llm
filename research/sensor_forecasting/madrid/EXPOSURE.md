# Madrid sensor study exposure record

This record applies to the new sensor study only.

| Stage | Permitted access and recorded action |
| --- | --- |
| Protocol commit 5d19ae9 | Inspected July monitor geography, municipal field definitions, archive headers, source hashes and released MMTD shapes. Selected the August 2024 municipal archive, threshold, splits and comparisons before using urban outcomes for model development or evaluation. |
| Map and fitting | Used July locations. An initial map split the street prefix “PºCastellana” from “Pº Castellana”. Map review found the alias before any calibration accuracy was reviewed or holdout outcomes scored. Rebuilt geography, panel, all predictions and comparisons. The corrected catalogue contains 1,565 candidate donor sites and 48 designated streets. The provisional fit is superseded. |
| Calibration and forecast lock | Fitted using August 1–14 on 24 fitting streets. Compared designs using August 15–21 on eight other streets. Chose learned placement at 157 sites. Saved a SHA-256 digest of each of nine forecast archives and the calibration table before scoring August 22–31 on 16 held-out streets. Constructing the raw quality-controlled panel involved all dates. The forecasting code read held-out donor inputs and generated scores without accessing held-out target labels. |
| Evaluation and audit | After forecast commit 37c4671 was visible on main, scored all nine designs on August 22–31. The calibration winner had zero recall improvement at 5% FPR. An independent calculation from the municipal CSV verified 55,497 rows, 30 onsets, seven sustained onsets and the alert counts. These streets and dates are now exposed for future hypotheses. The pilot publication decision is to defer a Nature Communications investment claim. |
| Follow-on source access | Measured coverage of speed and flow on Madrid category C30/M30 on August 1, 2024 and eight sites on each of two English motorways on October 1, 2025. The initial Manchester demonstration and a Birmingham sample were inspected for fields and coverage. Treat these site-dates as development. No forecast was scored using these speed records. [Coverage and endpoints](../source_check/README.md) |

Municipal data attribution is in sources.json. The six-domain transfer and NYC alert studies have separate exposure and review records.
