"""Select operating points on development and freeze external score arrays before evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from sources import AREAS, CENTRES, CONFIRM, COHORTS, FRESH, HERE, PRIOR, REGIONS, panel, sha
from predictors import COMBINATIONS, apply_profile, commissioning, fit, make_packet, predict
from operating import BUDGETS, settings, trim
import models as legacy

ARMS = ["speed", "pressure", "schedule", *COMBINATIONS]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def development(cache):
    packs, profiles = {}, {}
    for region in REGIONS:
        arrays = panel(cache, region)
        packs[region] = make_packet(arrays, truth=True)
        profiles[region] = commissioning(arrays)
    validation = {a: [] for a in ARMS}
    cases = []
    cut = 14*96
    for held in REGIONS:
        training = [p for k, p in packs.items() if k != held]
        packet = packs[held]
        scores = {a: predict(fit(training, a), packet, a) for a in ("speed", "pressure")}
        scores.update(apply_profile(profiles[held], packet["clock"], scores["pressure"]))
        for a, s in scores.items():
            validation[a].extend(s[:, cut:])
        cases.extend(trim(packet["cases"], cut))
        print("Predicted held-out development region", held, flush=True)
    rules = {}
    rows = []
    for a in ARMS:
        rules[a] = {str(b): v for b, v in settings(cases, validation[a]).items()}
        rows.extend(dict(arm=a, budget=float(b), **m) for b,m in rules[a].items())
    def rank(a):
        m = rules[a]["0.25"]
        return (m["hits"], -m["false_alerts"], -m["unverified"], -int(m["reset"]), -ARMS.index(a))
    history = max(["schedule", *COMBINATIONS], key=rank)
    previous = json.loads((PRIOR / "development_lock.json").read_text())
    models = cache / "warning_models"
    models.mkdir(exist_ok=True)
    files = {}
    feb = make_packet(panel(cache, "slough_history"))
    reconstruction = {}
    for a in ("speed", "pressure", "reference", "larger"):
        if a in ("reference", "larger"):
            model = legacy.train(a, list(packs.values()))
            pred = legacy.predict(model, a, feb)
            with np.load(PRIOR / "forecasts" / f"{a}.npz") as old:
                np.testing.assert_array_equal(pred, old["scores"])
                np.testing.assert_array_equal(feb["sections"], old["sections"])
            reconstruction[a] = {"values_reproduced_exactly": int(pred.size), "threshold": previous["rules"][a]["threshold"]}
        else:
            model = fit(list(packs.values()), a)
        path = models / f"{a}.joblib"
        joblib.dump(model, path, compress=3)
        files[a] = sha(path.read_bytes())
    pd.DataFrame(rows).to_csv(HERE / "development.csv", index=False)
    lock = dict(historical_choice=history, live_history_comparison=max(COMBINATIONS, key=rank),
                blind_choice="pressure", rules=rules, models=files,
                february_controls=reconstruction, development_sha256=sha((HERE / "development.csv").read_bytes()))
    dump(HERE / "development_lock.json", lock)
    print(pd.DataFrame(rows).query("budget == .25")[["arm","hits","events","false_alerts","unverified"]].to_string(index=False), flush=True)
    print("Historical selection", history, flush=True)


def external(cache, confirmation=False):
    lock = json.loads((HERE / "development_lock.json").read_text())
    output = CONFIRM if confirmation else HERE
    areas, cohorts = (CENTRES, FRESH) if confirmation else (AREAS, COHORTS)
    models = {}
    for a, digest in lock["models"].items():
        fp = cache / "warning_models" / f"{a}.joblib"
        assert sha(fp.read_bytes()) == digest
        models[a] = joblib.load(fp)
    forecasts = output / "forecasts"
    forecasts.mkdir(exist_ok=True)
    receipts = {}
    histories = {area: commissioning(panel(cache, area+"_history"), recent=True) for area in areas}
    for key in cohorts:
        area = key.split("_")[0]
        p = make_packet(panel(cache, key), truth=False)
        scores = {a: (legacy.predict(m, a, p) if a in ("reference","larger") else predict(m, p, a)) for a,m in models.items()}
        scores.update(apply_profile(histories[area], p["clock"], scores["pressure"]))
        for s in scores.values():
            assert s.shape == scores["reference"].shape and np.isfinite(s).all()
        p["allocation"].query("design == 'reference'").to_csv(output / "sources" / f"allocation_{key}.csv", index=False)
        path = forecasts / f"{key}.npz"
        np.savez_compressed(path, sections=p["sections"], **scores)
        hist = "slough_area" if area=="slough" else area+"_history"
        receipts[key] = {"file_sha256": sha(path.read_bytes()), "panel_sha256": sha((cache/f"road_panel_{key}.npz").read_bytes()),
                         "commissioning_panel_sha256": sha((cache/f"road_panel_{hist}.npz").read_bytes()),
                         "scores_sha256": {a: hashlib.sha256(s.tobytes()).hexdigest() for a,s in scores.items()},
                         "shape": list(scores["reference"].shape), "source_sha256": sha((output/"sources"/f"{key}.csv").read_bytes())}
    dump(output / "forecast_lock.json", {"development_sha256": sha((HERE/"development_lock.json").read_bytes()), "cohorts": receipts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["develop","predict"])
    cli.add_argument("cache", type=Path)
    cli.add_argument("--confirmation", action="store_true")
    a = cli.parse_args()
    with threadpool_limits(limits=2):
        if a.stage == "develop":
            development(a.cache)
        else:
            external(a.cache, a.confirmation)
