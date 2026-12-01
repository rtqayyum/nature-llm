"""Map selection and monthly source acquisition for the historical external replication."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
S3 = HERE.parent / "advance_notices"
sys.path.insert(0, str(S3))
from data import CENTRES as DEVELOPMENT, SOURCES, arrays as old_arrays
from acquire import fetch_report, select_inventory, sha
from panels import save_panel, uk_records

EXTERNAL = {
    "northampton": (52.24, -.91, ("M1",)),
    "reading": (51.42, -.98, ("M4",)),
    "taunton": (51.02, -3.10, ("M5",)),
    "gatwick": (51.15, -.16, ("M23",)),
}
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun")
EVALUATION = MONTHS[2:]
RECEIPTS = HERE / "sources"
PANELS = HERE / "observations"


def period(month, year):
    first = pd.Timestamp(year, MONTHS.index(month) + 1, 1)
    return pd.date_range(first - pd.Timedelta(days=7), first + pd.offsets.MonthBegin(1),
                         inclusive="left", freq="15min")


def acquire(catalogue, cache):
    RECEIPTS.mkdir(exist_ok=True)
    PANELS.mkdir(exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    assert sha((catalogue / "uk-sites.json").read_bytes()) == SOURCES["uk-sites.json"]
    sites, _ = select_inventory(catalogue, EXTERNAL, include_madrid=False)
    old = set()
    for f in HERE.parent.rglob("*inventory.csv"):
        if HERE in f.parents:
            continue
        frame = pd.read_csv(f)
        if "region" in frame:
            frame = frame[frame.region != "Madrid"]
        if "family" in frame:
            frame = frame[frame.family == "WebTRIS"]
        old.update(frame.id)
    assert len(sites) == 118 and sites.id.is_unique and not (old & set(sites.id))
    sites.to_csv(RECEIPTS / "inventory.csv", index=False)
    for month in MONTHS:
        clock = period(month, 2025)
        first, last = [x.strftime("%d%m%Y") for x in (clock[0], clock[-1])]
        for area in EXTERNAL:
            key = area + "_" + month
            subset = sites[sites.region == area].sort_values("id").reset_index(drop=True)
            folder = "raw_" + key
            (cache / folder).mkdir(exist_ok=True)
            def fetch(site):
                return fetch_report(site, cache, first, last, folder)
            with ThreadPoolExecutor(10) as pool:
                frame = pd.DataFrame(pool.map(fetch, subset.itertuples()))
            if "error" in frame and frame.error.notna().any():
                raise RuntimeError(frame.loc[frame.error.notna(), ["id", "error"]].to_dict("records"))
            receipt = RECEIPTS / (key + ".csv")
            frame.to_csv(receipt, index=False)
            records = uk_records(cache, subset, clock, receipt, folder)
            save_panel(cache, key, subset, clock, records)
            (PANELS / (key + ".npz")).write_bytes((cache / ("road_panel_" + key + ".npz")).read_bytes())
            print(key, "source rows", int(frame.returned_rows.sum()), flush=True)


def arrays(area, month):
    if area in DEVELOPMENT:
        return old_arrays(area + "_" + month)
    sites = pd.read_csv(RECEIPTS / "inventory.csv").query("region == @area").sort_values("id").reset_index(drop=True)
    with np.load(PANELS / (area + "_" + month + ".npz")) as z:
        np.testing.assert_array_equal(sites.id, z["ids"])
        speed, flow = z["speed"], z["flow"]
        valid = z["quality"] & (speed > 0) & (speed <= 160) & (flow > 0)
    return sites, period(month, 2025), speed, flow, valid


def commission(area, days):
    a, b = arrays(area, "jan"), arrays(area, "feb")
    sites, clock = a[:2]
    np.testing.assert_array_equal(sites.id, b[0].id)
    # Each panel includes a seven-day warm-up. Use only the new dates from February.
    new = b[1] > clock[-1]
    index = clock.append(b[1][new])
    assert ((index[1:] - index[:-1]) == pd.Timedelta(minutes=15)).all()
    length = (days + 7) * 96
    joined = [np.concatenate([left, right[:, new]], axis=1)[:, -length:]
              for left, right in zip(a[2:], b[2:], strict=True)]
    return sites, index[-length:], *joined


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    acquire(args.catalogue, args.cache)
