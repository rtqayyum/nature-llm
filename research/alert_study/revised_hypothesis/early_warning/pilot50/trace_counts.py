"""Recount the earliest witnessed revision's target hour from fare rows and trip starts."""
import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

from select_sample import HERE, STUDY
sys.path.insert(0, str(STUDY))
from build_sample import api, inputs, write_csv


def trace(cache, out):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with (HERE/"timing.csv").open() as stream:
        events = [r for r in csv.DictReader(stream) if int(r["compatible_edits"])]
    e = min(events, key=lambda r: r["revision_utc"])["event_id"]
    with (HERE/"marker_hours.csv").open() as stream:
        panel = {r["complex_id"]: r for r in csv.DictReader(stream) if r["event_id"] == e}
    hour, = {r["hour"][:19] for r in panel.values()}
    ids = {d: cid for cid, r in panel.items() for d in r["dock_ids"].split()}
    month = hour[:7].replace("-", "") + ".zip"
    manifest = {}
    pinned = json.loads((STUDY/"winter_spring/sources.json").read_text())[month]
    path = inputs(cache, manifest, month, pinned["url"])
    if manifest[month] != pinned:
        raise ValueError("Changed trip source")
    counts = Counter()
    seen = {}
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if member.startswith("__MACOSX/") or not member.endswith(".csv"):
                continue
            with archive.open(member) as raw:
                records = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
                header = next(records)
                idx, t, dock = [header.index(k) for k in ("ride_id", "started_at", "start_station_id")]
                for row in records:
                    if row[t][:13].replace(" ", "T") != hour[:13] or row[dock] not in ids:
                        continue
                    ride, signature = row[idx], (row[t], row[dock])
                    if not ride or (ride in seen and seen[ride] != signature):
                        raise ValueError("Conflicting ride")
                    if ride not in seen:
                        counts[row[dock]] += 1
                        seen[ride] = signature
    results = []
    for cid, r in sorted(panel.items()):
        query = dict(transit_mode="subway", station_complex_id=cid, transit_timestamp=hour,
                     **{"$order":"payment_method,fare_class_category", "$limit":1000})
        name = f"trace-{e}-fare-{cid}.json"
        raw = inputs(cache, manifest, name, api("5wq4-mkjj", **query)).read_bytes()
        fare = json.loads(raw)
        if not 0 < len(fare) < 1000 or any(v["station_complex_id"] != cid for v in fare):
            raise ValueError("Missing or ambiguous fare records")
        rail = sum(Decimal(v["ridership"]) for v in fare)
        bike = sum(counts[d] for d in r["dock_ids"].split())
        if (rail, bike) != (int(r["rail"]), int(r["bike"])):
            raise ValueError(f"Disagrees with paired panel at {cid}")
        (out/name).write_bytes(raw)
        results.append(dict(event_id=e, previous_alert_id=r["previous_alert_id"], revised_alert_id=r["revised_alert_id"],
                            hour=r["hour"], complex_id=cid, station=r["station"], fare_records=len(fare),
                            rail_entries=int(rail), assigned_docks=len(r["dock_ids"].split()), bike_starts=bike))
    write_csv(out/"stations.csv", results)
    write_csv(out/"docks.csv", [dict(complex_id=cid, dock_id=d, bike_starts=counts[d]) for d,cid in sorted(ids.items())])
    frozen = HERE/"trace/sources.json"
    if frozen.exists() and json.loads(frozen.read_text()) != manifest:
        raise ValueError("Changed trace source")
    (out/"sources.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    trace(a.cache, a.output)
