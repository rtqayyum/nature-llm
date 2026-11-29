"""Validate reviewed station spans against the frozen seasonal NYC GTFS paths."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from select_sample import HERE, NY, STUDY


def csv_rows(archive, name):
    with archive.open(name + ".txt") as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))


@lru_cache(maxsize=3)
def patterns(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed schedule source {path.name}")
    with zipfile.ZipFile(path) as archive:
        calendar = list(csv_rows(archive, "calendar"))
        exceptions = list(csv_rows(archive, "calendar_dates"))
        trips = {r["trip_id"]: (r["service_id"], r["route_id"])
                 for r in csv_rows(archive, "trips")}
        stops = defaultdict(list)
        for r in csv_rows(archive, "stop_times"):
            stops[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"]))
    paths = defaultdict(set)
    for trip, visits in stops.items():
        p = tuple(stop for _, stop in sorted(visits))
        paths[trips[trip]].add(p)
    return calendar, exceptions, paths


def active_paths(tables, day):
    calendar, exceptions, paths = tables
    stamp = day.strftime("%Y%m%d")
    active = {r["service_id"] for r in calendar
              if r["start_date"] <= stamp <= r["end_date"] and r[day.strftime("%A").lower()] == "1"}
    for row in exceptions:
        if row["date"] == stamp:
            if row["exception_type"] == "1":
                active.add(row["service_id"])
            else:
                active.discard(row["service_id"])
    return [(route, path) for (service, route), variants in paths.items()
            if service in active for path in variants]


def check(cache):
    manifest = {**json.loads((STUDY/"winter_spring/sources.json").read_text()),
                **json.loads((STUDY/"may_validation/panel/sources.json").read_text())}
    sample = {r["event_id"]: r for r in csv.DictReader((HERE/"sample.csv").open())}
    results = []
    for row in csv.DictReader((HERE/"readings.csv").open()):
        if not row["action"]:
            continue
        day = datetime.fromisoformat(sample[row["event_id"]]["revision_utc"]).astimezone(NY).date()
        name = ("20260225205519.zip" if day < date(2026,3,1) else
                "20260227082256.zip" if day < date(2026,5,17) else "may-base.zip")
        tables = patterns(cache/name, manifest[name]["sha256"])
        markers = row["interior_markers"].split()
        qualifying = set()
        for route, stops in active_paths(tables, day):
            ids = [stop[:-1] for stop in stops]
            left = [i for i,x in enumerate(ids) if x in row["upstream_stations"].split()]
            right = [i for i,x in enumerate(ids) if x in row["downstream_stations"].split()]
            if len(left) != 1 or len(right) != 1 or left[0] >= right[0]:
                continue
            interior = ids[left[0]+1:right[0]]
            if [s for s in interior if s in markers] != markers:
                continue
            qualifying.add((route, stops[left[0]][-1], stops[right[0]][-1]))
        pairs = sorted({a+b for _,a,b in qualifying})
        results.append(dict(event_id=row["event_id"],local_date=day.isoformat(),schedule=name,
                            source_sha256=manifest[name]["sha256"],
                            anchor_suffix_pairs=" ".join(pairs),
                            scheduled_reference_routes=" ".join(sorted({r for r,_,_ in qualifying}))))
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule_directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=check(args.schedule_directory)
    with args.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
