"""Replay the train-feed coverage check for two previously reviewed NYC revisions."""

import argparse
import csv
import gzip
import hashlib
import json
import lzma
import tarfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from google.transit import gtfs_realtime_pb2


HERE = Path(__file__).resolve().parent
VERSIONS = HERE.parents[1] / "may_validation" / "panel" / "versions.csv.gz"
# Adjacent versions in the two endpoint changes with both endpoint outcomes.
CASES = [
    ("511148", "511150", "ACE", ("A",),
     "d455bf67443848059d83b3a19694587b60d2d2d5e23acca5205d3ab6495a0c9d"),
    ("515715", "515738", "1234567", ("1", "2"),
     "bb2823fcf9d77014e665e66012b2c2e086ca0d4b64816673eed246ec499481d3"),
]


def snapshot(name, payload, routes):
    feed = gtfs_realtime_pb2.FeedMessage.FromString(payload)
    if not feed.IsInitialized() or not feed.header.HasField("timestamp"):
        raise ValueError(f"Incomplete GTFS-RT header in {name}")
    updates = Counter(
        item.trip_update.trip.route_id for item in feed.entity
        if item.HasField("trip_update") and item.trip_update.stop_time_update
    )
    if any(updates[route] == 0 for route in routes):
        raise ValueError(f"No forward stop list for a selected route in {name}")
    downloaded = datetime.strptime(name.split("_")[2], "%Y%m%dT%H%M%S.%fZ")
    return {
        "member": name,
        "member_sha256": hashlib.sha256(payload).hexdigest(),
        "download_utc": downloaded.replace(tzinfo=timezone.utc).isoformat(),
        "producer_utc": datetime.fromtimestamp(feed.header.timestamp, timezone.utc).isoformat(),
        "trip_updates_with_stop_lists": {route: updates[route] for route in routes},
    }


def bracket(archive, feed_id, minute, routes):
    # The alert archive reports these revisions to the minute. Exclude that entire minute.
    windows = {
        (minute - timedelta(minutes=1)).strftime("%Y%m%dT%H%M"): "before",
        (minute + timedelta(minutes=1)).strftime("%Y%m%dT%H%M"): "after",
    }
    prefix = f"nycsubway_{feed_id}_"
    selected = {}
    with lzma.open(archive, "rb") as source:
        with tarfile.open(fileobj=source, mode="r|", bufsize=512 * 1024) as members:
            for member in members:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                stamp = member.name.split("_")[2]
                side = windows.get(stamp[:13])
                if side is None:
                    continue
                key = (stamp, member.name)
                if side in selected:
                    best = selected[side][0]
                    if (side == "before" and key <= best) or (side == "after" and key >= best):
                        continue
                selected[side] = (key, members.extractfile(member).read())
    if set(selected) != {"before", "after"}:
        raise ValueError(f"Missing bracketing feed observations for {minute}")
    return {side: snapshot(key[1], data, routes) for side, (key, data) in selected.items()}


def report(cache):
    with gzip.open(VERSIONS, "rt") as source:
        versions = {row["alert_id"]: row for row in csv.DictReader(source)}
    cases = []
    for previous_id, alert_id, feed_id, routes, digest in CASES:
        previous, current = versions[previous_id], versions[alert_id]
        if (previous["event_id"] != current["event_id"] or
                int(previous["update_number"]) + 1 != int(current["update_number"])):
            raise ValueError(f"Alert pair {previous_id}, {alert_id} is not consecutive")
        minute = datetime.fromisoformat(current["published_utc"].replace("Z", "+00:00"))
        if minute.second or minute.microsecond:
            raise ValueError(f"Unexpected timestamp precision for {alert_id}")
        archive = cache / f"subwaydatanyc_{minute.date()}_gtfsrt.tar.xz"
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Archive digest mismatch for {archive.name}")
        cases.append({
            "event_id": current["event_id"], "previous_alert_id": previous_id,
            "revised_alert_id": alert_id, "revision_minute_utc": minute.isoformat(),
            "archive_url": f"https://subwaydata.nyc/data/{archive.name}",
            "archive_sha256": digest, "feed": feed_id,
            "snapshots": bracket(archive, feed_id, minute, routes),
        })
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.archive_directory), indent=2, sort_keys=True))
