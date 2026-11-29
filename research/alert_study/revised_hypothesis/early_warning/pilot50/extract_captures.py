"""Keep the last archived raw route feed in each pilot minute."""
import argparse
import csv
import hashlib
import json
import os
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import libarchive
from select_sample import HERE, NY

FEEDS = {route: feed for feed, routes in
         {"1234567": "1 2 3 4 5 5X 6 6X 7 7X", "ACE": "A C E",
          "BDFM": "B D F FX M", "G": "G", "JZ": "J Z",
          "L": "L", "NQRW": "N Q R W"}.items() for route in routes.split()}


def sample_windows():
    study = {r["event_id"]: r for r in csv.DictReader((HERE/"readings.csv").open())}
    windows = defaultdict(set)
    for row in csv.DictReader((HERE/"sample.csv").open()):
        t = datetime.fromisoformat(row["revision_utc"])
        routes = study[row["event_id"]]["affected_routes"].split() or row["routes"].split(" | ")
        for minute in range(-30, 31):
            instant = t + timedelta(minutes=minute)
            day = instant.astimezone(NY).date().isoformat()
            for feed in {FEEDS[r] for r in routes}:
                windows[day].add((feed,instant.strftime("%Y%m%dT%H%M")))
    return windows


def extract(task):
    day, windows, cache, out = task
    name = f"subwaydatanyc_{day}_gtfsrt.tar.xz"
    path = cache/name
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    destination = out/(day+".zip")
    selected = {}
    with libarchive.file_reader(str(path)) as archive:
        for entry in archive:
            member = entry.pathname
            if not member.endswith(".gtfsrt"):
                continue
            dataset, feed, stamp, _ = member.split("_",3)
            if dataset != "nycsubway":
                raise ValueError(f"Unexpected source member {member}")
            key = feed, stamp[:13]
            if key not in windows:
                continue
            if key not in selected or member > selected[key][0]:
                selected[key] = member, b"".join(entry.get_blocks())
    temp = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as output:
        for member, payload in sorted(selected.values()):
            output.writestr(member, payload)
        output.writestr("source.json", json.dumps(dict(name=name,sha256=digest,requested=len(windows),
                                                        captured=len(selected)),sort_keys=True))
    os.replace(temp,destination)
    return day, len(selected), len(windows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive_directory",type=Path)
    p.add_argument("minute_directory",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--dates",nargs="+")
    a=p.parse_args()
    a.minute_directory.mkdir(parents=True,exist_ok=True)
    work=[(day,windows,a.archive_directory,a.minute_directory)
          for day,windows in sorted(sample_windows().items()) if not a.dates or day in a.dates]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(extract,work):
            print(*result,flush=True)
