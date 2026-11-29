"""Retrieve all witnessed edits independently from the original daily archive bytes."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import libarchive
from google.transit import gtfs_realtime_pb2 as gtfs

HERE = Path(__file__).resolve().parent


def read(root, name):
    with (gzip.open(root/name, "rt") if name.endswith(".gz") else (root/name).open()) as stream:
        return list(csv.DictReader(stream))


def verify(raw_dir, root):
    edits = read(root, "edits.csv")
    station = {r["event_id"]: r for r in read(HERE, "readings.csv")}
    geom = {r["event_id"]: r for r in read(HERE, "geometry.csv")}
    archive_rows = {r["date"]: r for r in read(root, "archive_sources.csv")}
    captures = {(r["event_id"], r["download_utc"], r["member_sha256"]): r["member"]
                for r in read(root, "captures.csv.gz")}
    by_day = defaultdict(lambda: defaultdict(list))
    for edit in edits:
        e = edit["event_id"]
        for phase, markers in (("prior", "old"), ("revised", "new")):
            t, sha = edit[phase+"_utc"], edit[phase+"_sha256"]
            member = captures[e, t, sha]
            by_day[geom[e]["local_date"]][member].append((edit, t, sha, edit[markers+"_markers"].split()))
    checked = 0
    hashes = set()
    for day, members in sorted(by_day.items()):
        source = archive_rows[day]
        path = raw_dir/source["name"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
                raise ValueError(f"Daily archive digest mismatch {day}")
        found = set()
        with libarchive.file_reader(str(path)) as archive:
            for item in archive:
                if item.pathname not in members:
                    continue
                raw = b"".join(item.get_blocks())
                digest = hashlib.sha256(raw).hexdigest()
                packet = gtfs.FeedMessage.FromString(raw)
                for edit, timestamp, expected, markers in members[item.pathname]:
                    if digest != expected:
                        raise ValueError("Member digest mismatch")
                    t = datetime.fromisoformat(timestamp).timestamp()
                    if not 0 <= t-packet.header.timestamp <= 120:
                        raise ValueError("Stale packet")
                    e = edit["event_id"]
                    r = station[e]
                    trip_key = tuple(edit[k] for k in ("route", "trip_id", "start_date", "start_time"))
                    matches = [x.trip_update for x in packet.entity if x.HasField("trip_update")
                               and (x.trip_update.trip.route_id, x.trip_update.trip.trip_id,
                                    x.trip_update.trip.start_date, x.trip_update.trip.start_time) == trip_key]
                    if len(matches) != 1:
                        raise ValueError("Ambiguous trip")
                    visits = list(matches[0].stop_time_update)
                    start, = [i for i,v in enumerate(visits) if v.stop_id[:-1] in r["upstream_stations"].split()]
                    end, = [i for i,v in enumerate(visits) if v.stop_id[:-1] in r["downstream_stations"].split()]
                    suffix = visits[start].stop_id[-1] + visits[end].stop_id[-1]
                    if start >= end or suffix not in geom[e]["anchor_suffix_pairs"].split():
                        raise ValueError("Wrong direction or anchors")
                    observed = []
                    for v in visits[start:end+1]:
                        if v.schedule_relationship == gtfs.TripUpdate.StopTimeUpdate.SKIPPED:
                            continue
                        times = [getattr(v,k).time for k in ("arrival","departure")
                                 if v.HasField(k) and getattr(v,k).HasField("time")]
                        if not times or min(times) <= t or v.schedule_relationship != 0:
                            raise ValueError("Unusable future stop")
                        if v.stop_id[:-1] in r["interior_markers"].split():
                            observed.append(v.stop_id[:-1])
                    if observed != markers:
                        raise ValueError(f"Marker mismatch {e} {timestamp}")
                    checked += 1
                    hashes.add(digest)
                found.add(item.pathname)
        if found != set(members):
            raise ValueError("Original archive missing a recorded member")
    if checked != len(edits)*2:
        raise ValueError("Incomplete edit audit")
    return dict(verified_daily_archives=len(by_day), direct_edits=len(edits),
                verified_trip_endpoint_observations=checked, distinct_raw_members=len(hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive_directory", type=Path)
    p.add_argument("--evidence-directory", type=Path, default=HERE)
    a = p.parse_args()
    print(json.dumps(verify(a.archive_directory, a.evidence_directory), indent=2, sort_keys=True))
