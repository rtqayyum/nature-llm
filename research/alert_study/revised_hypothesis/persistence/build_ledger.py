"""Audit observed changes in reported operational state on exposed archives."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY / "may_parser"))
from extract_alert_roles import StationDictionary
from score import resolve, rule_output


def clock(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def state(row, dictionary):
    routes = row.get("affected", "")
    case = dict(routes=routes, header=row["header"], description=row.get("description", ""))
    roles = set()
    for station, role in rule_output(case, dictionary):
        complex_id = resolve(station, set(routes.split(" | ")), dictionary)
        if complex_id:
            roles.add((complex_id, role))
    native = tuple(sorted(routes.split(" | "))), tuple(sorted(row["status_label"].split(" | ")))
    return native, tuple(sorted(roles))


def run(cache, output):
    base = STUDY / "may_validation"
    manifest = {**json.loads((STUDY / "winter_spring/sources.json").read_text()),
                **json.loads((base / "panel/sources.json").read_text())}
    station_bytes = (cache / "stations").read_bytes()
    if hashlib.sha256(station_bytes).hexdigest() != manifest["stations"]["sha256"]:
        raise ValueError("Station directory changed")
    dictionary = StationDictionary(json.loads(station_bytes))
    events = defaultdict(list)
    hashes = {}
    for month in range(1, 6):
        name = f"versions-2026-{month:02}.json"
        raw = (cache / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if hashes[name] != manifest[name]["sha256"]:
            raise ValueError("Changed version archive")
        for row in json.loads(raw):
            events[row["event_id"]].append(row)
    ledger = []
    for event, versions in sorted(events.items(), key=lambda pair: int(pair[0])):
        versions.sort(key=lambda row: (clock(row["date"]), int(row["update_number"])))
        first = versions[0]
        if int(first["update_number"]) != 0:
            continue
        if len({row["update_number"] for row in versions}) != len(versions):
            raise ValueError("Repeated version index")
        initial_native, initial_roles = state(first, dictionary)
        native_change = role_change = None
        for row in versions[1:]:
            native, roles = state(row, dictionary)
            if native_change is None and native != initial_native:
                native_change = row
            if role_change is None and roles != initial_roles:
                role_change = row
        record = dict(event_id=event, first_alert_id=first["alert_id"], issue=first["date"],
                      versions=len(versions), initial_role_pairs=len(initial_roles),
                      final_record=versions[-1]["date"])
        for label, changed in (("native", native_change), ("rule_roles", role_change)):
            record[label + "_changed"] = int(changed is not None)
            record[label + "_alert_id"] = changed["alert_id"] if changed else ""
            record[label + "_minutes"] = (
                (clock(changed["date"]) - clock(first["date"])).total_seconds() / 60
                if changed else "")
        ledger.append(record)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    summary = dict(events=len(ledger), version_rows=sum(r["versions"] for r in ledger),
                   native_changes=sum(r["native_changed"] for r in ledger),
                   rule_role_changes=sum(r["rule_roles_changed"] for r in ledger),
                   initially_role_named=sum(r["initial_role_pairs"] > 0 for r in ledger),
                   initial_roles_later_changed=sum(
                       r["initial_role_pairs"] > 0 and r["rule_roles_changed"] for r in ledger),
                   source_sha256=hashes)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
