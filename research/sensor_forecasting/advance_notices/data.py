"""Acquire immutable roadworks snapshots and WebTRIS detector panels for S3."""
import argparse
import gzip
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from lxml import etree, html

HERE = Path(__file__).resolve().parent
S2 = HERE.parent / "local_warning_models"
sys.path.insert(0, str(S2))
from cohorts import FOLLOW
from acquire import SOURCES, fetch_report, select_inventory, sha
from panels import save_panel, uk_records

CENTRES = {"surrey": (51.26, -.22, ("M25",)), "essex": (51.60, .26, ("M25",)),
           "cheshire": (53.14, -2.35, ("M6",)), "mersey": (53.41, -2.62, ("M62",))}
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun")
COHORTS = [f"{area}_{month}" for area in CENTRES for month in MONTHS]
CATALOGUE = "https://www.data.gov.uk/dataset/5b3267d8-4307-4eef-a9af-3a4c28224694/highways_agency_planned_roadworks"
RECORDS = HERE / "sources"
PANELS = HERE / "observations"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def period(key):
    month = key.split("_")[1]
    if month == "history":
        return pd.date_range("2025-12-08", "2025-12-29", freq="15min", inclusive="left")
    first = pd.Timestamp(2026, MONTHS.index(month) + 1, 1)
    return pd.date_range(first - pd.Timedelta(days=7), first + pd.offsets.MonthBegin(1),
                         freq="15min", inclusive="left")


def with_grid(sites, catalogue):
    official = {int(v["Id"]): v for v in catalogue["sites"]}
    g = sites.copy()
    xy, direct = [], []
    for site in g.itertuples():
        desc = official[int(site.id)]["Description"]
        match = re.search(r"GPS Ref:\s*(\d+)\s*;\s*(\d+)", desc, flags=re.I)
        if not match:
            raise ValueError((site.id, desc))
        xy.append([int(match[1]),int(match[2])])
        suffix = desc.rsplit(";", 1)[-1].strip().lower().replace("-", "")
        direct.append(suffix)
    g[["easting","northing"]] = xy
    g["direction"] = direct
    return g


def acquire_panels(cache, source_cache):
    RECORDS.mkdir(exist_ok=True)
    PANELS.mkdir(exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    data = (source_cache / "uk-sites.json").read_bytes()
    assert sha(data) == SOURCES["uk-sites.json"]
    lookup = json.loads(data)
    allsites, _ = select_inventory(source_cache, CENTRES, include_madrid=False)
    allsites = with_grid(allsites, lookup)
    earlier = []
    for file in (HERE.parent).rglob("*inventory.csv"):
        if HERE in file.parents or file.parent.name == "madrid":
            continue
        table = pd.read_csv(file)
        if "family" in table:
            table = table[table.family == "WebTRIS"]
        elif "region" in table:
            table = table[table.region != "Madrid"]
        earlier.extend(table.id.tolist())
    assert len(allsites) == 116 and not set(allsites.id).intersection(earlier)
    assert not allsites.id.duplicated().any()
    allsites.to_csv(RECORDS / "inventory.csv", index=False)
    for month in ("history", *MONTHS):
        for area in CENTRES:
            key = f"{area}_{month}"
            sites = allsites[allsites.region == area].sort_values("id").reset_index(drop=True)
            clock = period(key)
            folder = "raw_" + key
            (cache / folder).mkdir(exist_ok=True)
            first, last = clock[0].strftime("%d%m%Y"), clock[-1].strftime("%d%m%Y")
            def fetch(site):
                return fetch_report(site, cache, first, last, folder)
            with ThreadPoolExecutor(8) as pool:
                rows = list(pool.map(fetch, sites.itertuples()))
            if any("error" in row for row in rows):
                raise ValueError([row for row in rows if "error" in row][:2])
            file = RECORDS / f"{key}.csv"
            frame = pd.DataFrame(rows)
            frame.to_csv(file, index=False)
            data = uk_records(cache, sites, clock, file, folder)
            save_panel(cache, key, sites, clock, data)
            (PANELS / f"{key}.npz").write_bytes((cache / f"road_panel_{key}.npz").read_bytes())
            print(key, "sites", len(sites), "reported rows", frame.returned_rows.sum(), flush=True)


def arrays(key):
    area = key.split("_")[0]
    g = pd.read_csv(RECORDS / "inventory.csv").query("region == @area").sort_values("id").reset_index(drop=True)
    with np.load(PANELS / f"{key}.npz") as z:
        assert np.array_equal(g.id, z["ids"])
        speed, flow = z["speed"], z["flow"]
        valid = z["quality"] & (speed > 0) & (speed <= 160) & (flow > 0)
    return g, period(key), speed, flow, valid


def retrieve(url):
    for i in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "nature-llm academic traffic study"}), timeout=40) as response:
                return response.read(), response.headers.get("Last-Modified"), response.geturl()
        except OSError:
            if i == 2:
                raise
            time.sleep(i+1)


def acquire_works(cache):
    RECORDS.mkdir(exist_ok=True)
    dest = cache / "weekly"
    dest.mkdir(parents=True, exist_ok=True)
    raw, _, _ = retrieve(CATALOGUE)
    (cache / "catalogue.html").write_bytes(raw)
    selected = []
    for tr in html.fromstring(raw).xpath("//tr[td/a]"):
        cells = tr.xpath("td")
        stamp = pd.to_datetime(cells[-1].text_content().strip(), dayfirst=True, errors="coerce")
        if pd.isna(stamp) or not pd.Timestamp("2025-12-15") <= stamp <= pd.Timestamp("2026-06-30"):
            continue
        link = cells[0].xpath("a")[0]
        selected.append((stamp, link.get("href").replace("http://","https://"), link.text_content().strip()))
    selected.sort()
    def fetch(row):
        date, url, label = row
        file = dest / (date.strftime("%Y%m%d") + "_" + sha(url.encode())[:8] + ".xml.gz")
        meta = file.with_suffix(".json")
        if file.exists() and meta.exists():
            record = json.loads(meta.read_text())
            assert sha(gzip.decompress(file.read_bytes())) == record["sha256"]
            return record
        payload, modified, resolved = retrieve(url)
        root = etree.fromstring(payload)
        n = len(root.findall(".//{*}HE_PLANNED_WORKS"))
        if not n or not modified:
            raise ValueError((date, n, modified))
        mod = pd.Timestamp(parsedate_to_datetime(modified)).tz_convert("UTC")
        day_end = (date + pd.Timedelta(days=1)).tz_localize("Europe/London").tz_convert("UTC")
        record = dict(date=str(date.date()), label=label, url=resolved, last_modified_utc=mod.isoformat(),
                      available_utc=max(mod,day_end).isoformat(), sha256=sha(payload), bytes=len(payload),
                      rows=n, file=file.name)
        file.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
        save_json(meta, record)
        return record
    with ThreadPoolExecutor(6) as pool:
        records = list(pool.map(fetch, selected))
    frame = pd.DataFrame(records).sort_values(["available_utc","date"])
    assert frame.url.is_unique and len(frame) >= 25
    frame.to_csv(RECORDS / "weekly_snapshots.csv", index=False)
    print("Weekly snapshots", len(frame), "roadwork entries", frame.rows.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("panels","works"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("--site-cache", type=Path)
    args = parser.parse_args()
    if args.stage == "works":
        acquire_works(args.cache)
    else:
        acquire_panels(args.cache, args.site_cache)
