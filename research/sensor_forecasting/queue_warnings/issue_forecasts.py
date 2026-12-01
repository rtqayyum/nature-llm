"""Lock actions before outcome scoring; fit all local parameters only on commissioning."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from study_data import DEVELOPMENT, EVALUATION, EXTERNAL, HERE, PANELS, RECEIPTS, S3, arrays, commission, sha
from methods import analogues, fit_profile, logits, lookup, make_packet, qwen_evidence, xmatrix
from warning_policy import decisions, reservations

QUOTAS = {"q125": .125, "q250": .25, "q500": .5}
CLASSICAL = ("logistic", "boosted")


def train(area):
    short = make_packet(commission(area, 14), truth=True)
    long = make_packet(commission(area, 56), truth=True)
    fits = [fit_profile(p["cases"], p["clock"]) for p in (short, long)]
    n, t = len(long["sections"]), len(long["clock"])
    prior, background = np.empty((n, t)), np.empty((n, t))
    # Fit seasonal training features on the other seven weeks with a forecast-window embargo.
    for start in range(0, t, 7 * 96):
        end = start + 7 * 96
        keep = np.ones(t, bool)
        keep[max(0, start - 3):min(t, end + 3)] = False
        cases = [{**c, "mask": c["mask"] & keep} for c in long["cases"]]
        profile = fit_profile(cases, long["clock"])
        prior[:, start:end], background[:, start:end] = lookup(profile, long["clock"][start:end])
    mask = np.stack([c["mask"] for c in long["cases"]])
    y = np.stack([c["y"] for c in long["cases"]])[mask]
    models = {}
    for name in CLASSICAL:
        if len(np.unique(y)) < 2:
            models[name] = float((y.sum() + 1) / (len(y) + 2))
            continue
        x = xmatrix(long, prior, background, name)[mask]
        if name == "logistic":
            model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler(), LogisticRegression(C=.1, max_iter=600, random_state=1201))
        else:
            model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=9, min_samples_leaf=50,
                    learning_rate=.07, l2_regularization=7., early_stopping=False, random_state=1201)
        models[name] = model.fit(x, y)
    return short, long, fits, models


def risks(packet, trained):
    short, long, fits, models = trained
    result = {}
    for length, history, profile in zip(("14", "56"), (short, long), fits, strict=True):
        prior, bg = lookup(profile, packet["clock"])
        result["season" + length] = prior.astype(np.float32)
        num = analogues(history, packet, prior)["analog_72_high"]
        _, correction = qwen_evidence(packet, prior)
        signals = {"analogue": num, "qwen": expit(logits(num) + .5 * correction)}
        if length == "56":
            for name, model in models.items():
                x = xmatrix(packet, prior, bg, name)
                signals[name] = (np.full(prior.shape, model) if isinstance(model, float) else
                                 model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(prior.shape))
        for name, val in signals.items():
            result[name + length] = (val if length == "14" else expit(.5 * (logits(prior) + logits(val)))).astype(np.float32)
    return result


def issue(scores):
    output = {}
    for qname, quota in QUOTAS.items():
        for length in ("14", "56"):
            prior = scores["season" + length]
            daily = reservations(prior, quota, 1)
            weekly = reservations(prior, quota, 7)
            for tag, booked in (("daily", daily), ("weekly", weekly)):
                output["season" + length + "_" + tag + "__" + qname] = decisions(prior, prior, booked, False)
            if length == "14":
                for model in ("analogue", "qwen"):
                    output["s2_" + model + "__" + qname] = decisions(prior, scores[model + length], daily, False)
            else:
                output["fixed_analogue__" + qname] = decisions(prior, scores["analogue56"], weekly, False)
                for model in ("analogue", "qwen", *CLASSICAL):
                    output["guard_" + model + "__" + qname] = decisions(prior, scores[model + length], weekly, True)
    return output


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def freeze(group):
    areas = DEVELOPMENT if group == "development" else EXTERNAL
    inputs = S3 / "observations" if group == "development" else PANELS
    dest = HERE / ("forecasts_" + group)
    dest.mkdir(exist_ok=True)
    record = {"group": group, "cohorts": {}, "training": {}, "files": {},
              "qwen_state_sha256": sha((S3.parent / "local_warning_models" / "qwen_state_scores.csv").read_bytes())}
    for name in ("study_data.py", "warning_policy.py", "issue_forecasts.py", "PROTOCOL.md"):
        record["files"][name] = sha((HERE / name).read_bytes())
    for area in areas:
        trained = train(area)
        record["training"][area] = {m: sha((inputs / (area + "_" + m + ".npz")).read_bytes()) for m in ("jan", "feb")}
        for month in EVALUATION:
            key = area + "_" + month
            packet = make_packet(arrays(area, month), truth=False)
            scores = risks(packet, trained)
            warnings = issue(scores)
            dest_file = dest / (key + ".npz")
            np.savez_compressed(dest_file, sections=packet["sections"], **warnings)
            record["cohorts"][key] = {"actions": sha(dest_file.read_bytes()),
                    "inputs": sha((inputs / (key + ".npz")).read_bytes()),
                    "scores": {arm: digest(v) for arm, v in scores.items()},
                    "primary_warnings": len(warnings["season14_daily__q250"])}
            print(group, key, "warnings frozen", len(warnings["season14_daily__q250"]), flush=True)
    (HERE / ("lock_" + group + ".json")).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["development", "external"])
    with threadpool_limits(limits=1):
        freeze(parser.parse_args().group)
