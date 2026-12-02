"""Recover the exact +45 minute reading for the independently road-verified pilot case."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SECTION = "A12-r-0121hrr0764ra0"
GROUP = "NDW06_220b5961-50f0-4b22-8bc7-c1410aa57182"
RECEIVED = "2026-12-02T13:30:34.282739+00:00"
TARGET = "2026-12-02T14:16:00+00:00"

def read_checked(archive, manifest, name):
    payload = archive.read(name)
    if hashlib.sha256(payload).hexdigest() != manifest[name]:
        raise ValueError("Evidence checksum mismatch for " + name)
    return payload

def recover(path):
    with zipfile.ZipFile(path) as archive:
        manifest = {parts[1]: parts[0] for line in archive.read("SHA256SUMS.txt").decode().splitlines()
                    if len(parts := line.split("  ", 1)) == 2}
        raw = read_checked(archive, manifest, "section_minutes.csv.gz")
        speeds = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
        rows = [row for row in speeds if row["section"] == SECTION]
        lookup = {datetime.fromisoformat(r["minute_utc"]): r for r in rows}
        if len(lookup) != len(rows):
            raise ValueError("Duplicate section-minute in evidence")
        target = datetime.fromisoformat(TARGET)
        item = lookup.get(target)
        result = {"group": GROUP, "section": SECTION, "bulletin_receipt": RECEIVED,
                  "target_measurement_minute": TARGET, "loop_kmh": None,
                  "unavailable_reason": "Exact measurement minute unavailable",
                  "outcome_attribution": "independently observed loop speed; no causal attribution"}
        if item:
            h = item["source_sha256"]
            raw_receipts = read_checked(archive, manifest, "receipts.jsonl").decode().splitlines()
            receipts = [json.loads(r) for r in raw_receipts]
            if not any(r.get("feed") == "time" and r.get("sha256") == h for r in receipts):
                raise ValueError("Measurement snapshot has no source receipt")
            derived = json.loads(gzip.decompress(read_checked(archive, manifest, "verified/time/" + h + ".gz")))
            minute = str(int(target.timestamp() // 60))
            speed = float(item["speed_kmh"])
            if speed != float(derived[minute][SECTION]):
                raise ValueError("Minute table disagrees with source-linked observation")
            result.update(loop_kmh=speed, source_sha256=h, unavailable_reason=None)
        # Replay the same minute bounds as score.py. A fractional receipt makes
        # the +45 landmark one minute later than the final eligible onset.
        received = datetime.fromisoformat(RECEIVED).timestamp()
        first = math.ceil((received + 15 * 60) / 60)
        last = math.floor((received + 45 * 60) / 60)
        required = range(first - 10, last + 3)
        def iso_minute(m):
            return datetime.fromtimestamp(m * 60, timezone.utc).isoformat()
        missing = [iso_minute(m) for m in required
                   if datetime.fromtimestamp(m * 60, timezone.utc) not in lookup]
        onset_data = read_checked(archive, manifest, "onsets.csv").decode()
        recorded = []
        for row in csv.DictReader(io.StringIO(onset_data)):
            if row["section"] != SECTION:
                continue
            minute = datetime.fromisoformat(row["onset"]).timestamp() / 60
            if first <= minute <= last:
                recorded.append(row["onset"])
        result["complete_verification_window_in_this_archive"] = not missing
        result["section_window"] = {
            "first_eligible_onset": iso_minute(first),
            "last_eligible_onset": iso_minute(last),
            "required_section_minutes": len(required),
            "observed_required_section_minutes": len(required) - len(missing),
            "missing_minutes": missing,
            "recorded_onsets_in_window": sorted(set(recorded)),
            "outcome": "hit" if recorded else "unverified" if missing else "false",
            "scope": "one road-verified bulletin on its named section; no policy gain estimate",
        }
        return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.dumps(recover(args.archive), indent=2)
    if args.out:
        args.out.write_text(data + "\n")
    print(data)
