"""Construct development forecast-origin snapshots using only already issued messages."""
import argparse
import gzip
import hashlib
import json
import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"may_validation"


def stamp(s):
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def run(cache, out):
    manifests = {**json.loads((HERE.parent/"winter_spring/sources.json").read_text()),
                 **json.loads((BASE/"panel/sources.json").read_text())}
    history=defaultdict(list)
    sources={}
    for month in range(1,6):
        name=f"versions-2026-{month:02}.json"
        raw=(cache/name).read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if digest!=manifests[name]["sha256"]:
            raise ValueError("Changed version source "+name)
        sources[name]=digest
        for row in json.loads(raw):
            history[int(row["event_id"])].append(row)
    snapshots={}
    for month in range(1,6):
        path=HERE.parent/f"winter_spring/2026-{month:02}.csv.gz" if month<5 else BASE/"panel/primary.csv.gz"
        with gzip.open(path,"rt") as f:
            for row in csv.DictReader(f):
                # May keeps the existing paired evaluation population. Earlier months retain
                # their existing paired development populations.
                if not all(row[k] for k in ("rail","bike","weekly_rail","weekly_bike")):
                    continue
                key=int(row["event_id"]),row["hour"]
                snapshots[key]=None
    records=[]
    for event, hour in sorted(snapshots):
        origin=stamp(hour)
        available=[v for v in history[event] if stamp(v["date"])<=origin]
        available.sort(key=lambda v:(stamp(v["date"]),int(v["update_number"]),int(v["alert_id"])))
        if not available or int(available[0]["update_number"])!=0:
            raise ValueError("Missing first message at forecast origin")
        if len({v["update_number"] for v in available})!=len(available):
            raise ValueError("Duplicate archived version")
        first,last=available[0],available[-1]
        row=dict(event_id=event,forecast_origin=hour,first_alert_id=first["alert_id"],
                 latest_alert_id=last["alert_id"],first_published=first["date"],latest_published=last["date"],
                 elapsed_minutes=(origin-stamp(first["date"])).total_seconds()/60,
                 update_age_minutes=(origin-stamp(last["date"])).total_seconds()/60,
                 revisions_available=len(available)-1,
                 first_routes=first.get("affected",""),latest_routes=last.get("affected",""),
                 first_status=first["status_label"],latest_status=last["status_label"],
                 first_text=first["header"]+"\n"+first.get("description",""),
                 latest_text=last["header"]+"\n"+last.get("description",""))
        row["text_changed"]=row["first_text"]!=row["latest_text"]
        row["native_changed"]=(row["first_routes"],row["first_status"])!=(row["latest_routes"],row["latest_status"])
        records.append(row)
    out.mkdir(exist_ok=True,parents=True)
    with (out/"snapshots.jsonl").open("w") as f:
        for row in records:f.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n")
    summary={}
    for month in range(1,6):
        rows=[r for r in records if r["forecast_origin"][5:7]==f"{month:02}"]
        summary[f"2026-{month:02}"]=dict(origins=len(rows),
            revised=sum(r["revisions_available"]>0 for r in rows),
            text_changed=sum(r["text_changed"] for r in rows),
            same_native_text_changed=sum(r["text_changed"] and not r["native_changed"] for r in rows))
    (out/"summary.json").write_text(json.dumps(dict(source_sha256=sources,months=summary),indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.cache,a.output)
