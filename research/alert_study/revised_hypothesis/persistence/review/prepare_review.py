"""Replay the fixed internal transition-label review sample and its source messages."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERSISTENCE = HERE.parent


def prepare(cache, output):
    ledger = PERSISTENCE / "ledger"
    with (ledger / "events.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        group = f"native{row['native_changed']}_roles{row['rule_roles_changed']}"
        groups.setdefault(group, []).append(row)
    chosen = []
    for group, records in sorted(groups.items()):
        records.sort(key=lambda r: (
            hashlib.sha256(("persistence-transition-review-v1/" + r["event_id"]).encode()).hexdigest(),
            int(r["event_id"])))
        chosen.extend(dict(stratum=group, **row) for row in records[:8])
    selected_ids = {row["event_id"] for row in chosen}
    hashes = json.loads((ledger / "summary.json").read_text())["source_sha256"]
    history = {}
    for name, digest in hashes.items():
        raw = (cache / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Changed version source " + name)
        for row in json.loads(raw):
            if row["event_id"] in selected_ids:
                history.setdefault(row["event_id"], []).append(row)
    if set(history) != selected_ids or len(chosen) != 32:
        raise ValueError("Incomplete review population")
    output.mkdir(exist_ok=True, parents=True)
    with (output / "sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chosen[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)
    with (output / "cases.jsonl").open("w") as stream:
        for row in chosen:
            versions = sorted(history[row["event_id"]], key=lambda v: int(v["update_number"]))
            selected = row["native_alert_id"] or row["rule_roles_alert_id"] or versions[-1]["alert_id"]
            by_id = {v["alert_id"]: v for v in versions}
            record = dict(event_id=row["event_id"], stratum=row["stratum"],
                          first=versions[0], chosen=by_id[selected], final=versions[-1])
            if record["first"]["alert_id"] != row["first_alert_id"]:
                raise ValueError("Initial alert identity differs")
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.cache, args.output)
