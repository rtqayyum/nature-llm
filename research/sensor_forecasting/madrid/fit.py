"""Train on fitting streets, compare investments on calibration streets, and freeze test forecasts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from design import issue_slots, outcome, place
from features import graph_features
from metrics import summarize
from prepare import HERE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def booster(large):
    return HistGradientBoostingClassifier(max_iter=120 if large else 35, max_leaf_nodes=31 if large else 7,
        learning_rate=.075 if large else .10, min_samples_leaf=40, l2_regularization=2.,
        early_stopping=False, random_state=20240801)


def calendar_features(slots, n):
    index = ((slots//96 + 3) % 7)*96 + slots%96
    return np.broadcast_to(index, (n, len(slots)))


def save_arm(arm, cal, test, folder, summary, elapsed, models):
    path = folder / f"{arm}.npz"
    np.savez_compressed(path, cal=cal.astype(np.float32), test=test.astype(np.float32))
    summary.append({"arm": arm, **models, "cpu_wall_seconds": round(elapsed, 3),
                    "sha256": digest(path)})


def features_by_split(sites, donors, load, forecasts=None):
    return {s: graph_features(sites[sites.split == s], sites.loc[donors], load, issue_slots(s), forecasts)
            for s in ("fit", "cal", "test")}


def fit_graph(arm, kind, features, labels, folder, summary, n):
    start = time.monotonic()
    valid = np.isfinite(labels)
    y = labels[valid].astype(int)
    train = features["fit"][valid]
    if kind == "logistic":
        # Keep missingness visible. Scaling and imputation constants use fitting data only.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=350, random_state=20240801))
        median = np.nan_to_num(np.nanmedian(train, axis=0))
        def transform(x):
            return np.concatenate([np.where(np.isfinite(x), x, median), ~np.isfinite(x)], axis=1)
    else:
        model = booster(kind == "large")
        def transform(x):
            return x
    model.fit(transform(train), y)
    outputs = []
    for split in ("cal", "test"):
        xx = features[split]
        scores = model.predict_proba(transform(xx.reshape(-1, xx.shape[-1])))[:,1]
        outputs.append(scores.reshape(xx.shape[:2]))
    if kind == "logistic":
        size, unit = int(model[-1].coef_.size + 1), "coefficients_with_intercept"
    else:
        size = sum(len(tree[0].nodes) for tree in model._predictors)
        unit = "fitted_tree_nodes"
    save_arm(arm, *outputs, folder, summary, time.monotonic()-start,
             {"sites": n, "size": size, "size_unit": unit, "features": train.shape[1]})
    print(arm, size, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--supplement", action="store_true")
    args = cli.parse_args()
    sites = pd.read_csv(HERE / "inventory.csv")
    panel = np.load(args.cache / "panel.npz")
    assert np.array_equal(panel["ids"], sites.id)
    load = panel["load"]
    folder = HERE / "forecasts"
    folder.mkdir(exist_ok=True)
    summary = []
    labels = {s: outcome(load[sites.index[sites.split == s]], issue_slots(s)) for s in ("fit", "cal")}
    if args.supplement:
        placement = pd.read_csv(HERE / "placements.csv")
        ids = placement.loc[placement.design=="geo10", "id"]
        indices = sites.set_index("id", drop=False).index.get_indexer(ids)
        features = features_by_split(sites, indices, load, np.load(args.cache / "chronos.npy", mmap_mode="r"))
        fit_graph("geo10_large_chronos", "large", features, labels["fit"], folder, summary, len(ids))
        old = json.loads((HERE / "model_runs.json").read_text())
        summary = [row for row in old if row["arm"] != "geo10_large_chronos"] + summary
    else:
        designs, weights = place(sites, load)
        weights.to_csv(HERE / "learned_weights.csv", index=False)
        rows = [{"design": k, "rank": i+1, "id": int(sites.id.iloc[p])}
                for k, v in designs.items() for i,p in enumerate(v)]
        pd.DataFrame(rows).to_csv(HERE / "placements.csv", index=False)
        start = time.monotonic()
        y = labels["fit"]
        valid = np.isfinite(y)
        clock = calendar_features(issue_slots("fit"), len(y))[valid]
        # Empirical time-of-week per quarter, with 20 global-rate pseudocounts.
        rates = ((np.bincount(clock, weights=y[valid], minlength=672) + 20*y[valid].mean())
                 / (np.bincount(clock, minlength=672)+20))
        probs = [rates[calendar_features(issue_slots(s), int((sites.split==s).sum()))] for s in ("cal", "test")]
        save_arm("calendar", *probs, folder, summary, time.monotonic()-start,
                 {"sites": 0, "size": 672, "size_unit": "quarter_of_week_rates", "features": 1})
        for design, donor_indices in designs.items():
            features = features_by_split(sites, donor_indices, load)
            fit_graph(design+"_small", "small", features, y, folder, summary, len(donor_indices))
            if design == "geo10":
                for kind in ("logistic", "large"):
                    fit_graph(design+"_"+kind, kind, features, y, folder, summary, len(donor_indices))
            del features
    (HERE / "model_runs.json").write_text(json.dumps(summary, indent=2) + "\n")
    results = []
    mask = np.isfinite(labels["cal"])
    for model in summary:
        arm = model["arm"]
        scores = np.load(folder / f"{arm}.npz")["cal"]
        results.append({"arm": arm, **summarize(labels["cal"][mask], scores[mask])})
    table = pd.DataFrame(results).set_index("arm")
    table.to_csv(HERE / "calibration.csv")
    investments = ["geo10_large", "learn10_small", "geo20_small"]
    choice = table.loc[investments, "r05"].idxmax()
    receipt = {"choice": choice, "calibration_metric": "r05", "forecast_order": "inventory id, ascending issue slot",
               "calibration_rows": int(mask.sum()), "calibration_events": int(np.nansum(labels["cal"])),
               "fit_rows": int(np.isfinite(labels["fit"]).sum()), "fit_events": int(np.nansum(labels["fit"])),
               "sklearn": sklearn.__version__, "numpy": np.__version__,
               "sha256": {m["arm"]: m["sha256"] for m in summary},
               "inventory_sha256": digest(HERE / "inventory.csv"),
               "placements_sha256": digest(HERE / "placements.csv"),
               "calibration_sha256": digest(HERE / "calibration.csv")}
    (HERE / "forecast_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Calibration selection:", choice, "using", receipt["calibration_events"], "onsets", flush=True)


if __name__ == "__main__":
    main()
