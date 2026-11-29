"""Fit direct sparse corrections on rolling exposed March, April and May folds."""
import argparse
import gzip
import io
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "may_validation"
sys.path.insert(0, str(BASE))
from collect_text import inputs
from freeze_controls import get_split, KEY, sha
from freeze_qwen import station_roles, indicators, exchange_indices
from infer import LABELS
from read_extractions import read


def run(cache, notices, output):
    cases = inputs(notices, cache / "may_notices.json")
    mapping, extraction = read(cases, cache / "stations", BASE / "parser_shards")
    train, may, _, original_splits = get_split(cache)
    history = train["operator"]
    targets = pd.read_csv(BASE / "panel/primary.csv.gz").dropna(
        subset=["rail", "bike", "weekly_rail", "weekly_bike"])
    may = may.merge(targets[KEY + ["rail", "bike"]], on=KEY, validate="one_to_one")
    if len(may) != len(targets):
        raise ValueError("May paired keys differ")
    vocab = list(LABELS)
    predictions, coefficients, receipt = [], [], {
        "alpha": 0.01, "quantile": 0.5, "original_splits": original_splits,
        "extraction": extraction, "folds": {}, "files": {}}
    for month in ("2026-03", "2026-04", "2026-05"):
        evaluation = may.copy() if month.endswith("05") else history.loc[
            history.hour.str.startswith(month)].copy()
        cutoff = pd.Timestamp(month + "-01", tz="America/New_York")
        fitting = history.loc[history.end.le(cutoff) &
                              ~history.episode.isin(evaluation.episode)].copy()
        if fitting.empty or fitting.end.max() > cutoff:
            raise ValueError("Invalid chronological fit")
        tags = station_roles(fitting, mapping)
        evaluation_tags = station_roles(evaluation, mapping)
        named = np.array(list(map(bool, tags)))
        evaluation_named = np.array(list(map(bool, evaluation_tags)))
        roles = indicators(tags, vocab)
        evaluation_roles = indicators(evaluation_tags, vocab)
        pairs = exchange_indices(evaluation, evaluation_tags)
        pair_rows, swapped_rows = pairs.ravel(), pairs[:, ::-1].ravel()
        receipt["folds"][month] = {
            "training_rows": len(fitting), "training_named": int(named.sum()),
            "evaluation_rows": len(evaluation), "evaluation_named": int(evaluation_named.sum()),
            "exchange_incidents": len(pairs)}
        for mode in ("rail", "bike"):
            baseline = evaluation["weekly_" + mode].to_numpy()
            scale = 1 + fitting.loc[named, "weekly_" + mode].to_numpy()
            residual = (fitting.loc[named, mode].to_numpy() -
                        fitting.loc[named, "weekly_" + mode].to_numpy()) / scale
            weight = scale / scale.mean()
            result = evaluation[KEY].copy()
            result["fold"] = month
            result["mode"] = mode
            result["named"] = evaluation_named.astype(int)
            result["exchange"] = 0
            result.iloc[pair_rows, result.columns.get_loc("exchange")] = 1
            result["target"] = evaluation[mode].to_numpy()
            result["weekly"] = baseline
            for arm, use_roles in (("names", False), ("roles", True)):
                x = np.ones((int(named.sum()), 1))
                v = evaluation_named[:, None].astype(float)
                feature_names = ["named"]
                if use_roles:
                    x = np.column_stack((x, roles[named]))
                    v = np.column_stack((v, evaluation_roles))
                    feature_names += vocab
                model = QuantileRegressor(quantile=0.5, alpha=0.01,
                                          fit_intercept=False, solver="highs")
                model.fit(x, residual, sample_weight=weight)
                correction = model.predict(v)
                result[arm] = np.maximum(0, baseline + (1 + baseline) * correction)
                for feature, value in zip(feature_names, model.coef_):
                    coefficients.append(dict(fold=month, mode=mode, arm=arm,
                                             feature=feature, coefficient=value))
                if use_roles:
                    exchanged = v[pair_rows].copy()
                    exchanged[:, 1:] = evaluation_roles[swapped_rows]
                    result["exchanged"] = np.nan
                    result.iloc[pair_rows, result.columns.get_loc("exchanged")] = np.maximum(
                        0, baseline[pair_rows] + (1 + baseline[pair_rows]) *
                        model.predict(exchanged))
            predictions.append(result)
    output.mkdir(exist_ok=True, parents=True)
    all_predictions = pd.concat(predictions, ignore_index=True)
    path = output / "predictions.csv.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf8", newline="") as dst:
            all_predictions.to_csv(dst, index=False, float_format="%.10f", lineterminator="\n")
    pd.DataFrame(coefficients).to_csv(output / "coefficients.csv", index=False)
    receipt["files"][path.name] = sha(path)
    receipt["files"]["coefficients.csv"] = sha(output / "coefficients.csv")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    # Predictions and coefficients are frozen before aggregate errors are opened.
    frozen = pd.read_csv(path)
    scores = []
    for (fold, mode), frame in frozen.groupby(["fold", "mode"], sort=False):
        for subset, selected in (("network", frame), ("named", frame.loc[frame.named.eq(1)]),
                                 ("exchange", frame.loc[frame.exchange.eq(1)])):
            for arm in ("weekly", "names", "roles", "exchanged"):
                if arm == "exchanged" and subset != "exchange":
                    continue
                scores.append(dict(fold=fold, mode=mode, subset=subset, arm=arm,
                                   rows=len(selected), incidents=selected.event_id.nunique(),
                                   mae=float(np.abs(selected.target - selected[arm]).mean())))
    table = pd.DataFrame(scores)
    table.to_csv(output / "scores.csv", index=False)
    print(table.loc[table.subset.eq("network")].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("notices", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache, args.notices, args.output)
