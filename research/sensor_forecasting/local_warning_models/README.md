# When and where to warn of motorway slowdowns

A warning counts as a hit if a new, sustained slowdown starts on the chosen motorway section 15–45 minutes later. The first experiment asked where to send each warning. The second allowed the model to choose when to send it, under the same daily quota. We froze each experiment’s predictions before scoring its external outcomes. [Working paper (PDF)](motorway_llm_comparison.pdf) · [Manuscript and figure](manuscript.md) · [Exposure and decision record](EXPOSURE.md)

## Where to warn

Kent and Sheffield supplied 112 observable slowdowns across April and May 2026. Each method sent 350 warnings at identical times. The local schedule estimated when each section usually experiences a slowdown. The numerical method combined the schedule with the 72 most similar earlier traffic situations on that section. The hybrid added a risk adjustment from the frozen Qwen2.5-1.5B-Instruct checkpoint, using a short description of remote speed, trend, volume and historical risk.

| Method | Slowdowns warned | Verified false alerts | Unverified alerts |
| --- | ---: | ---: | ---: |
| Local time-of-week schedule | 27 | 322 | 1 |
| Numerical analogues | 26 | 271 | 53 |
| Numerical analogues + Qwen | 27 | 269 | 54 |
| Logistic regression | 12 | 311 | 27 |
| Gradient-boosted trees | 12 | 323 | 15 |
| Qwen alone | 7 | 309 | 34 |
| Remote-speed persistence | 7 | 209 | 134 |

The hybrid and the schedule warned of the same 27 events, all in Sheffield. The hybrid gained one over the numerical method. Its difference from the schedule in verified false alerts was entirely offset by unverified outcomes. Only 33 of the 350 issue times could reach an observable event at any location. [Full results by region and policy](regional_results.csv) · [Paired differences](paired_differences.csv) · [Timing ceiling by month](workload_ceiling.csv)

In a separate, prespecified comparison that allowed the models to warn at any time, the numerical method and the schedule each caught 22. The numerical method issued 39 verified false and zero unverified alerts. The schedule issued 54 verified false and one unverified alert. This was a 27.8% reduction in verified false alerts at the same hit count, with a median lead of 45 minutes for both. The hybrid caught 17 with 66 verified false and zero unverified alerts. The false-alert allowance used to select thresholds on the earlier regions was 0.25 per observable section-day. [Registered operating rules](PROTOCOL.md) · [All operating points](regional_results.csv)

## When to warn

Leicester and Preston supplied 203 observable slowdowns across March and April 2026. Each method issued 288 warnings. The adaptive rule compared current risk with the estimated value of saving a warning for later that day. This value was learned from earlier January observations. [Timing protocol](timing/PROTOCOL.md) · [Policy implementation](timing_policy.py)

| Risk score | Fixed-time hits | Adaptive-time hits | Fixed false / unverified | Adaptive false / unverified |
| --- | ---: | ---: | ---: | ---: |
| Local schedule | 47 | 31 | 237 / 4 | 218 / 39 |
| Numerical analogues | 47 | 33 | 224 / 17 | 194 / 61 |
| Numerical analogues + Qwen | 40 | 26 | 231 / 17 | 207 / 55 |

Moving the numerical model’s alerts gained five events and lost 19 relative to the fixed local schedule. The median lead for hits rose from 30 to 45 minutes. The recall difference was −6.9 percentage points, with a paired 95% interval of −17.9 to +1.5. Defer a Nature Communications submission claiming a transferable LLM or adaptive-timing advantage. [All regional results](timing/regional_results.csv) · [Paired differences](timing/paired_differences.csv) · [Event opportunities by timing rule](timing/timing_comparison.csv) · [Decision](timing/decision.json)

## Reproduce the comparison

From the repository root, run the following command in a working copy. It restores archived monthly observations, refits the local models, reconstructs the warning-time policies, scores both experiments and verifies 30 output hashes. The evaluator writes results under this study directory. The reported run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and SciPy 1.17.0.

```sh
python research/sensor_forecasting/local_warning_models/reproduce.py /tmp/motorway_warning_replay --full
```

The default replay uses the archived Qwen logits. To regenerate the logits, supply the GGUF file recorded in the receipt to `qwen_states.py` with `llama-cpp-python==0.3.19`. Both answer orderings were evaluated for all 196 feasible summaries. The script verifies the weights before inference. [Receipt and example prompt](qwen_receipt.json) · [Measured logits](qwen_state_scores.csv) · [Model and feature code](methods.py) · [Reproduction checksums](reproduction/checksums.json)

The event and issue files retain the cohort, section and quarter for individual comparisons. The source examples link individual alerts and onset times to detector readings and raw-response hashes. Source manifests and normalized observations are archived for each experiment. [First event ledger](events.csv.gz) · [First issue ledger](issued.csv.gz) · [First detector traces](trace_examples.csv) · [Second event ledger](timing/events.csv.gz) · [Second issue ledger](timing/issued.csv.gz) · [Second detector traces](timing/source_examples.csv) · [National Highways WebTRIS data](https://webtris.nationalhighways.co.uk/api/swagger/ui/index)
