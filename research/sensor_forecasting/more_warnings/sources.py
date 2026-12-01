"""Rebuild the fixed-map, 15-minute English cohorts from National Highways records."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "external_warning"
sys.path.insert(0, str(PRIOR))
from common import MONTHLY, REGIONS, sha
from acquire import SOURCES, fetch_report, select_inventory, store_receipts
from panels import calendar, save_panel, short, uk_records

AREAS = {"bristol": "Bristol area", "slough": "Slough area"}
COHORTS = [f"{area}_{month}" for area in AREAS for month in ("may", "june")]
MONTH = {"may": "2026-05-01", "june": "2026-06-01", "history": "2026-02-01"}


def inventory(area):
    file = HERE / "bristol_inventory.csv" if area == "bristol" else PRIOR / "external_inventory.csv"
    return pd.read_csv(file).sort_values("id").reset_index(drop=True)


def dates(key):
    first = pd.Timestamp(MONTH[key.split("_")[-1]])
    return pd.date_range(first - pd.Timedelta(days=7), first + pd.offsets.MonthBegin(1),
                         freq="15min", inclusive="left")


def panel(cache, key):
    if key in REGIONS:
        sites = pd.read_csv(MONTHLY / "inventory.csv").query("region == @key").sort_values("id").reset_index(drop=True)
        clock, name = calendar(key), short(key)
    else:
        sites, clock = inventory(key.split("_")[0]), dates(key)
        name = "slough_area" if key == "slough_history" else key
    path = cache / f"road_panel_{name}.npz"
    with np.load(path) as data:
        assert np.array_equal(data["ids"], sites.id)
        speed, flow = data["speed"], data["flow"]
        valid = data["quality"] & (speed > 0) & (speed <= 160) & (flow > 0)
    assert speed.shape == (len(sites), len(clock))
    return sites, clock, speed, flow, valid


def acquire(cache, workers):
    assert sha((cache / "uk-sites.json").read_bytes()) == SOURCES["uk-sites.json"]
    sites, _ = select_inventory(cache, {"Bristol area": (51.4545, -2.5879, ("M4", "M5", "M32"))}, include_madrid=False)
    sites.to_csv(HERE / "bristol_inventory.csv", index=False)
    past = pd.concat([pd.read_csv(PRIOR / "external_inventory.csv"),
                      pd.read_csv(MONTHLY / "inventory.csv").query("region != 'Madrid'")])
    assert not set(past.id) & set(sites.id)
    receipt = HERE / "sources"
    receipt.mkdir(exist_ok=True)
    for key in ["bristol_history", *COHORTS]:
        sites, clock = inventory(key.split("_")[0]), dates(key)
        folder = "raw_" + key
        (cache / folder).mkdir(parents=True, exist_ok=True)
        start, end = (date.strftime("%d%m%Y") for date in (clock[0], clock[-1]))
        def fetch(row):
            return fetch_report(row, cache, start, end, folder)
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(fetch, sites.itertuples()))
        failed = [r for r in results if "error" in r]
        if failed:
            raise RuntimeError(str(failed[:2]))
        file = receipt / f"{key}.csv"
        store_receipts(pd.DataFrame(results), file, cache, file.exists())
        records = uk_records(cache, sites, clock, file, folder)
        save_panel(cache, key, sites, clock, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    acquire(args.cache, args.workers)
