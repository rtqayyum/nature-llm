# Madrid sensor pilot

**Publication decision, 1 December 2026.** Defer a Nature Communications paper claiming that a larger model, extra road sensors or learned sensor locations improve congestion warnings. The Madrid pilot tested a choice a transport agency might make and measured its false-warning burden. The completed working paper and its evidence are available below.

[Download the pilot manuscript](madrid_sensor_pilot.pdf) · [Editable manuscript](manuscript.md) · [Protocol](PROTOCOL.md) · [Exposure record](EXPOSURE.md)

## Findings

At a common 5% false-positive rate, the reference forecast detected 1 of 30 new high-load episodes. Choosing different locations for the same 157 sensors detected 1. Using 313 sensors, a larger model, or the larger model with frozen Chronos each detected 0. The strongest observed control was logistic regression using the same 157 reference sensors. It detected 5. The descriptive interval for its gain over the reference reached zero. The six sites that supplied all the onsets were concentrated on five streets.

With its threshold carried over from calibration, the selected placement caught two episodes and issued 6,173 false warnings. The reference caught two with 4,485 false warnings. These counts refer to individual site-quarters. A public warning system could group successive warnings into incidents, which would require an operating rule and a separate evaluation. [Test metrics](heldout_metrics.csv) · [Paired uncertainty](paired_intervals.csv) · [Eligibility and events by site](target_support.csv) · [Daily support](day_support.csv)

## Audit trail

| Artifact | What can be checked |
| --- | --- |
| [Protocol freeze](https://github.com/rtqayyum/nature-llm/commit/5d19ae9601e7994d391ca7cd2652ac065112b49f) | Hypothesis, endpoint, dates, road split, controls and selection rule before urban outcome access |
| [Forecast freeze](https://github.com/rtqayyum/nature-llm/commit/37c4671d1abac0d4f1e0181e4898264b15143fee) | Choice of learned placement, calibration table and all nine SHA-256 identities before evaluation scoring |
| [Frozen forecast arrays](forecasts) | Float32 arrays by split, ascending target monitor ID and issue time |
| [Monitor inventory](inventory.csv) and [selected donors](placements.csv) | Source IDs, street, coordinates, group, site budgets and placement order |
| [Raw event trace](onset_trace.csv) and [independent replay](raw_audit.json) | Original municipal values and calibration-threshold warning indicators for every onset |
| [Model runs](model_runs.json) and [frozen model execution](chronos_run.json) | Measured model sizes and local CPU runtimes |
| [Next network source check](../source_check/README.md) | Speed and flow actually recovered in Madrid, Greater Manchester and the West Midlands |

The calibration-selected arrangement and the reference shared 139 sites. The geometric placements are nested. The underlying city map uses Spanish street names and some original descriptions end in whitespace. Their bytes are preserved for the inventory hash. August and July site maps matched byte-for-byte. The municipal archive had 13,214,710 source records. After the map and quality restrictions, 4,719,852 site-quarters remained, with zero conflicting duplicates.

## Reproduce

Use a separate cache directory. Download the two files named `records-2024-08.zip` and `sites-2024-07.csv` from [the source manifest](sources.json) into it. Download the complete `amazon/chronos-bolt-tiny` repository at the revision in [the model identity](chronos_identity.json) into a subdirectory named `chronos-bolt-tiny`. The two model files used are verified by SHA-256. The other source files in the manifest document the preliminary MMTD check and are optional for reproduction. The analysis used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, CPU PyTorch 2.8.0, transformers 4.48.3 and chronos-forecasting 1.5.3.

From this directory in a working copy, set `CACHE` to that data directory. The scripts place regenerated artifacts beside the scripts. To replay the independent audit against the published forecasts, run only the first, fifth and sixth commands.

```bash
python prepare.py "$CACHE"
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python fit.py "$CACHE"
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python chronos_features.py "$CACHE"
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python fit.py "$CACHE" --supplement
python score.py "$CACHE"
python audit.py "$CACHE"
```

Municipal source attribution is Ayuntamiento de Madrid, CC BY 4.0. The municipal load index is calculated from flow and occupancy. This study used a researcher-selected threshold of 70. [Municipal definition](https://datos.madrid.es/dataset/208223-0-trafico-intensidad-tramas/information)
