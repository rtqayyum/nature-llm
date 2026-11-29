"""Select a fixed, stratified NYC alert sample without using demand magnitudes."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[2]
NY = ZoneInfo("America/New_York")
WORKED = {"249986", "251909"}


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)


def wording(row):
    return row["header"] + "\n" + row.get("description", "")


def normalized(value):
    return " ".join(value.lower().split())


def patterns(row):
    current = re.split(r"\b(?:reminder|planned (?:work|service change))\s*:", wording(row),
                       maxsplit=1, flags=re.I)[0]
    clauses = re.split(r"[.\n;]+", current)
    return {normalized(re.split(r"\b(?:while|because|as we)\b", clause, maxsplit=1, flags=re.I)[0])
            for clause in clauses if re.search(r"\b(?:express|local)\b.*?\b(?:from|between)\b",
                                                clause, re.I)}


def sources(cache):
    manifests = {}
    histories = defaultdict(list)
    for manifest in [STUDY/"winter_spring/sources.json", STUDY/"may_validation/panel/sources.json"]:
        manifests.update(json.loads(manifest.read_text()))
    for month in range(1, 6):
        name = f"versions-2026-{month:02}.json"
        raw = (cache/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifests[name]["sha256"]:
            raise ValueError(f"Unexpected source digest for {name}")
        for row in json.loads(raw):
            histories[row["event_id"]].append(row)
    for versions in histories.values():
        versions.sort(key=lambda row: (stamp(row["date"]), int(row["update_number"])))
    return histories


def paired_hours():
    hours = {}
    paths = sorted((STUDY/"winter_spring").glob("2026-??.csv.gz"))
    paths.append(STUDY/"may_validation/panel/primary.csv.gz")
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for row in csv.DictReader(stream):
                if all(row[key] != "" for key in ("rail", "bike", "weekly_rail", "weekly_bike")):
                    hour = row["hour"]
                    if hours.setdefault(row["event_id"], hour) != hour:
                        raise ValueError("Multiple first target hours")
    if len(hours) != 7973:
        raise ValueError("Paired population changed")
    return hours


def groups(histories):
    previous, first_id, result = {}, {}, {}
    firsts = sorted((rows[0] for rows in histories.values() if rows[0]["update_number"] == "0"),
                    key=lambda row: (row["date"], int(row["event_id"])))
    for row in firsts:
        event = row["event_id"]
        key = row.get("affected", ""), normalized(row["header"])
        now = stamp(row["date"])
        if key not in previous or now - previous[key] > timedelta(days=1):
            first_id[key] = event
        previous[key], result[event] = now, first_id[key]
    return result


def candidate(event, history, hour, group):
    first_wording = None
    for old, new in zip(history, history[1:]):
        clock = stamp(new["date"])
        if (clock >= datetime.fromisoformat(hour) or stamp(old["date"]) >= clock or
                int(new["update_number"]) != int(old["update_number"]) + 1):
            continue
        if normalized(wording(old)) == normalized(wording(new)):
            continue
        before, after = patterns(old), patterns(new)
        new_pattern = bool(after - before)
        same_native = all(old.get(k) == new.get(k) for k in ("affected", "status_label"))
        if not new_pattern and not (before == after and same_native):
            continue
        row = dict(month=clock.astimezone(NY).strftime("%Y-%m"),
                   stratum="stopping_candidate" if new_pattern else "comparison",
                   event_id=event, recurrence_group=group, previous_alert_id=old["alert_id"],
                   revised_alert_id=new["alert_id"], revision_utc=clock.isoformat(), target_hour=hour,
                   routes=new.get("affected", ""), selection_hash=hashlib.sha256(
                       f"nyc-warning-pilot-v1/{event}".encode()).hexdigest())
        if new_pattern:
            return row
        if first_wording is None:
            first_wording = row
    return first_wording


def select(cache, output):
    histories = sources(cache)
    recurrence = groups(histories)
    excluded = {recurrence[event] for event in WORKED}
    candidates = []
    for event, hour in paired_hours().items():
        if recurrence[event] not in excluded:
            row = candidate(event, histories[event], hour, recurrence[event])
            if row:
                candidates.append(row)
    candidates.sort(key=lambda r: (r["selection_hash"], int(r["event_id"])))
    used, selected = set(), []
    quotas = Counter()
    for row in candidates:
        key = row["month"], row["stratum"]
        limit = 8 if row["stratum"] == "stopping_candidate" else 2
        if row["recurrence_group"] not in used and quotas[key] < limit:
            selected.append(row)
            quotas[key] += 1
            used.add(row["recurrence_group"])
    if len(selected) != 50 or len(quotas) != 10:
        raise ValueError(f"Insufficient independent groups for quotas {quotas}")
    selected.sort(key=lambda r: r["revision_utc"])
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    counts = Counter((r["month"], r["stratum"]) for r in candidates)
    for key in sorted(counts):
        print(*key, counts[key], quotas[key])
    print("SHA-256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    select(args.cache, args.output)
