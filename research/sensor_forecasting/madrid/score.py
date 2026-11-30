"""Verify the frozen forecast identities, score common held-out cases, and resample streets and dates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from design import issue_slots, outcome
from metrics import summarize
from prepare import HERE


def prediction_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class WeightedROC:
    """Combine tied predictions before interpolating recall at a common false-positive rate."""
    def __init__(self, y, scores):
        order = np.argsort(-scores, kind="stable")
        self.order = order
        self.y = y[order]
        self.ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order)-1]

    def recall(self, weight):
        w = weight[self.order]
        pos = np.cumsum(w*self.y)[self.ends]
        neg = np.cumsum(w*(~self.y))[self.ends]
        if not pos[-1] or not neg[-1]:
            return np.nan
        return np.interp(.05*neg[-1], np.r_[0,neg], np.r_[0,pos])/pos[-1]


def bootstrap(models, y, rr, dd, nroads, ndays, replicates):
    rocs = {arm: WeightedROC(y, scores) for arm, scores in models.items()}
    rng = np.random.default_rng(20240831)
    samples = []
    for _ in range(replicates):
        road = np.bincount(rng.integers(nroads, size=nroads), minlength=nroads)
        starts = rng.integers(ndays, size=(ndays+1)//2)
        days = np.stack([starts, (starts+1)%ndays], axis=1).ravel()[:ndays]
        dw = np.bincount(days, minlength=ndays)
        w = road[rr] * dw[dd]
        samples.append({arm: fn.recall(w) for arm, fn in rocs.items()})
    return pd.DataFrame(samples)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    receipt = json.loads((HERE / "forecast_receipt.json").read_text())
    cal = pd.read_csv(HERE / "calibration.csv").set_index("arm")
    for name, key in [("inventory.csv","inventory_sha256"), ("placements.csv","placements_sha256"),
                      ("calibration.csv","calibration_sha256")]:
        assert prediction_sha(HERE / name) == receipt[key]
    forecasts = {}
    for arm, sha in receipt["sha256"].items():
        path = HERE / "forecasts" / f"{arm}.npz"
        assert prediction_sha(path) == sha
        forecasts[arm] = np.load(path)["test"]
    sites = pd.read_csv(HERE / "inventory.csv")
    panel = np.load(args.cache / "panel.npz")
    assert np.array_equal(panel["ids"], sites.id)
    targets = sites[sites.split=="test"]
    slots = issue_slots("test")
    primary = outcome(panel["load"][targets.index], slots)
    sustained = outcome(panel["load"][targets.index], slots, sustained=True, stop=31*96)
    valid = np.isfinite(primary)
    rows, times = np.where(valid)
    y = primary[valid].astype(bool)
    road, names = pd.factorize(targets.street.to_numpy()[rows], sort=True)
    days = slots[times]//96 - 21
    nroads, ndays = len(names), 10
    metrics = []
    for arm, p in forecasts.items():
        assert p.shape == valid.shape and np.isfinite(p).all()
        for endpoint, truth in [("onset", primary), ("sustained", sustained)]:
            pool = np.isfinite(truth)
            metrics.append({"arm": arm, "endpoint": endpoint,
                            **summarize(truth[pool], p[pool], float(cal.loc[arm,"threshold"]))})
    table = pd.DataFrame(metrics)
    table.to_csv(HERE / "heldout_metrics.csv", index=False)
    observed = table.query("endpoint == 'onset'").set_index("arm")
    simple_weights = np.ones(len(y), dtype=int)
    for arm, p in forecasts.items():
        assert np.isclose(WeightedROC(y, p[valid]).recall(simple_weights), observed.loc[arm, "r05"])
    reps = 500
    replicates = bootstrap({k:v[valid] for k,v in forecasts.items()}, y, road, days, nroads, ndays, reps)
    comparisons = [(arm, "geo10_small") for arm in forecasts if arm != "geo10_small"]
    comparisons += [("geo10_large_chronos","geo10_large"), ("learn10_small","geo20_small"),
                    ("learn10_small","geo10_large"), ("geo20_small","geo10_large")]
    diffs = []
    for candidate, reference in comparisons:
        v = 100*(replicates[candidate]-replicates[reference])
        lo, hi = np.nanpercentile(v, [2.5,97.5])
        diffs.append({"candidate": candidate, "reference": reference,
                      "recall_difference_pp": 100*(observed.loc[candidate,"r05"]-observed.loc[reference,"r05"]),
                      "lower_pp": lo, "upper_pp": hi, "finite_replicates": int(v.notna().sum())})
    pd.DataFrame(diffs).to_csv(HERE / "paired_intervals.csv", index=False)
    outcomes = pd.DataFrame({"id": targets.id, "street": targets.street,
                             "eligible": valid.sum(axis=1), "onsets": np.nansum(primary,axis=1).astype(int),
                             "sustained_eligible": np.isfinite(sustained).sum(axis=1),
                             "sustained_onsets": np.nansum(sustained,axis=1).astype(int)})
    outcomes.to_csv(HERE / "target_support.csv", index=False)
    by_day = [{"date": f"2024-08-{22+i}", "eligible": int((days==i).sum()),
               "onsets": int(y[days==i].sum())} for i in range(10)]
    pd.DataFrame(by_day).to_csv(HERE / "day_support.csv", index=False)
    support = {"planned_roads": targets.street.nunique(), "scored_roads": nroads,
               "planned_sites": len(targets), "scored_sites": int((outcomes.eligible>0).sum()),
               "sites_with_onsets": int((outcomes.onsets>0).sum()),
               "roads_with_onsets": int(outcomes.groupby("street").onsets.sum().gt(0).sum()),
               "days": ndays, "days_with_onsets": len(set(days[y].tolist())), "eligible": len(y),
               "site_onsets": int(y.sum()), "prevalence": y.mean(), "sustained_eligible": int(np.isfinite(sustained).sum()),
               "sustained_site_onsets": int(np.nansum(sustained)), "bootstrap_replicates": reps,
               "largest_site_share_of_onsets": outcomes.onsets.max()/y.sum()}
    (HERE / "heldout_support.json").write_text(json.dumps(support, indent=2) + "\n")
    print(support, flush=True)


if __name__ == "__main__":
    main()
