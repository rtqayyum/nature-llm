"""Score identical frozen station-hours and audit the capture-level train evidence."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("weekly", "train_native", "stale_text", "current_text", "current_rules", "current_qwen")


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def checked_index(rows, columns):
    index = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        if key in index:
            raise ValueError(f"Duplicate row {key}")
        index[key] = row
    return index


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(root):
    for name, expected in json.loads((root / "forecast_receipt.json").read_text()).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed forecast input {name}")
    columns = ("event_id", "hour", "complex_id")
    panel = checked_index(records(root / "marker_hours.csv"), columns)
    forecasts = checked_index(records(root / "predictions.csv"), (*columns, "mode"))
    keys = {key for key, row in panel.items() if row["month"] >= "2026-03"}
    if set(forecasts) != {(*k, mode) for k in keys for mode in ("rail", "bike")}:
        raise ValueError("Scoring requires every frozen row in both modes")
    scores = []
    for period in ("2026-03", "2026-04", "2026-05", "pooled"):
        keep = sorted(k for k in keys if period == "pooled" or panel[k]["month"] == period)
        for mode in ("rail", "bike"):
            truth = np.array([float(panel[k][mode]) for k in keep])
            pred = np.array([[float(forecasts[*k, mode][arm]) for arm in ARMS] for k in keep])
            if not np.isfinite(pred).all() or not np.isfinite(truth).all():
                raise ValueError("Non-finite paired value")
            if any(float(panel[k]["weekly_" + mode]) != v for k, v in zip(keep, pred[:, 0])):
                raise ValueError("Wrong seasonal baseline")
            for i, arm in enumerate(ARMS):
                scores.append(dict(period=period, mode=mode, arm=arm, station_hours=len(keep),
                                   incidents=len({k[0] for k in keep}), dates=len({k[1][:10] for k in keep}),
                                   mae=f"{np.mean(np.abs(pred[:, i] - truth)):.10f}",
                                   changed_vs_stale=int(np.sum(pred[:, i] != pred[:, 2])),
                                   changed_vs_current=int(np.sum(pred[:, i] != pred[:, 3]))))
    save_csv(root / "scores.csv", scores)
    # Descriptive sensitivity added after inspection of pooled pilot errors.
    sensitivity = []
    for mode in ("rail", "bike"):
        differences = defaultdict(list)
        for k in sorted(keys):
            truth = float(panel[k][mode])
            forecast = forecasts[*k, mode]
            change = abs(float(forecast["current_text"]) - truth) - abs(float(forecast["stale_text"]) - truth)
            differences[k[0]].append(change)
        total = sum(sum(v) for v in differences.values())
        n = sum(len(v) for v in differences.values())
        for event, values in sorted(differences.items()):
            sensitivity.append(dict(mode=mode, event_id=event, station_hours=len(values),
                                    within_incident_mae_change=f"{np.mean(values):.10f}",
                                    other_incidents_mae_change=f"{(total-sum(values))/(n-len(values)):.10f}"))
    save_csv(root / "incident_sensitivity.csv", sensitivity)


def timing(root):
    readings = {r["event_id"]: r for r in records(HERE / "readings.csv")}
    outcomes = {r["event_id"]: r for r in records(root / "timing.csv")}
    geom = {r["event_id"] for r in records(HERE / "geometry.csv") if r["anchor_suffix_pairs"]}
    hits = defaultdict(list)
    for r in records(root / "signatures.csv.gz"):
        e = r["event_id"]
        marker = set(r["present_markers"].split())
        target = set(readings[e]["interior_markers"].split()) if readings[e]["action"] == "local" else set()
        if marker == target:
            hits[e].append(int(r["offset"]))
    rows = []
    for e in sorted(geom):
        r = outcomes[e]
        first = min(hits[e]) if hits[e] else None
        if bool(int(r["complete_pattern_before"])) != (first is not None and first < 0):
            raise ValueError("Earlier signature disagrees with replay")
        side = "absent" if first is None else "before" if first < 0 else "after" if first > 0 else "during"
        rows.append(dict(event_id=e, reading=r["reading"], instruction="restoration" if r["reading"] in
                         ("restoration", "restored_track") else "new", first_signature=side,
                         first_offset=first if first is not None else "", earliest_edit=r["earliest_edit"]))
    save_csv(root / "first_patterns.csv", rows)
    caps = records(root / "captures.csv.gz")
    edits = records(root / "edits.csv")
    cases = defaultdict(list)
    for r in edits:
        e = r["event_id"]
        earlier, later, notice = (datetime.fromisoformat(v) for v in
            (r["prior_utc"], r["revised_utc"], outcomes[e]["revision_utc"]))
        lo, hi = (earlier-notice).total_seconds()/60, (later-notice).total_seconds()/60
        side = "before" if hi < 0 else "after" if lo >= 1 else "overlap"
        if side != r["relative"] or not 0 < hi - lo <= 1.5:
            raise ValueError("Edit bounds inconsistent")
        cases[e].append((hi, lo, side))
    for e, seq in cases.items():
        if min(seq)[2] != outcomes[e]["earliest_edit"]:
            raise ValueError("Earliest edit category differs")
    if sum(int(r["compatible_edits"]) for r in outcomes.values()) != len(edits):
        raise ValueError("Edit count differs")
    dates = {r["local_date"] for r in records(HERE / "geometry.csv") if r["event_id"] in geom}
    coverage = dict(sample=len(outcomes), scoped=len(geom), scoped_dates=len(dates),
                    requested=sum(int(r["feed_minutes_requested"]) for r in outcomes.values()),
                    captured=len(caps), fresh=sum(int(r["fresh"]) for r in caps),
                    consecutive_train_pairs=sum(int(r["consecutive_train_pairs"]) for r in outcomes.values()),
                    within_incident_distinct_compared_trains=sum(int(r["compared_trains"]) for r in outcomes.values()),
                    edits=len(edits), events_with_edit=len(cases),
                    at_left_boundary=sum(r["first_offset"] == -30 for r in rows),
                    first_by_instruction={group:dict(Counter(r["first_signature"] for r in rows
                                          if r["instruction"] == group)) for group in ("new", "restoration")})
    (root / "timing_summary.json").write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_directory", type=Path, nargs="?", default=HERE)
    args = parser.parse_args()
    score(args.evidence_directory)
    timing(args.evidence_directory)
