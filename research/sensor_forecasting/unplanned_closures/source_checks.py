"""Summarise independently timed RSS receipts, a dated timeline and WebTRIS overlap probes."""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from lxml import html

from archive import HERE,sha
from acquire import fetch_report
from capture import extract

CASE="https://motorways.me/m1/crash-j15-j14-southbound-1-dec-2026-1svkje9"
PROBE_DAYS=("2026-06-03","2026-07-15","2026-08-15","2026-09-15","2026-10-15","2026-11-26","2026-12-01")


def live(cache):
    rows=[]; states={}; versions=[]
    for path in sorted((cache/"live"/"receipts").glob("*.json")):
        r=json.loads(path.read_text())
        if r["state"]!="ok":
            rows.append({k:r.get(k) for k in ("stream","received_at_utc","state","http_status")})
            states.pop(r["stream"],None)
            continue
        raw=gzip.decompress((cache/"live"/"objects"/(r["sha256"]+".xml.gz")).read_bytes())
        assert sha(raw)==r["sha256"]
        pub,items=extract(raw,"rss")
        assert items==r["item_versions"] and pub==r["publisher_clock"]
        last=states.get(r["stream"])
        cold=last is None
        rows.append({k:r[k] for k in ("stream","url","request_at_utc","received_at_utc","http_status","state","publisher_clock","sha256","bytes")}|
                    {"items":len(items),"cold_start":cold,"added":None if cold else len(items.keys()-last.keys()),
                     "changed":None if cold else sum(items[k]!=last[k] for k in items.keys()&last.keys()),
                     "removed":None if cold else len(last.keys()-items.keys())})
        versions.extend((r["stream"],r["received_at_utc"],identity,digest) for identity,digest in items.items())
        states[r["stream"]]=items
    pd.DataFrame(rows).to_csv(HERE/"live_receipts.csv",index=False)
    pd.DataFrame(versions,columns=["stream","received_at_utc","entry_id","entry_sha256"]).to_csv(
        HERE/"live_item_versions.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def timeline(cache):
    src=cache/"clock_example.html";meta=cache/"clock_example.json"
    if not src.exists() or not meta.exists():
        with urlopen(CASE,timeout=30) as r:
            b=r.read()
            src.write_bytes(b)
            meta.write_text(json.dumps({"source_url":CASE,"research_received_utc":datetime.now(timezone.utc).isoformat(),"sha256":sha(b)}))
    body=src.read_bytes();m=json.loads(meta.read_text());assert sha(body)==m["sha256"]
    doc=html.fromstring(body)
    events=[]
    for li in doc.xpath("//main//li[time]"):
        t=li.xpath("string(./time)").strip()
        msg=" ".join(" ".join(li.xpath("./text()")).split())
        if "M1 DELAYS FLITWICK" in msg and "no longer" not in msg: label="delay_sign_first_listed"
        elif msg.startswith("National Highways: 2 of 4 lanes closed"): label="two_lanes_closed"
        elif msg.startswith("National Highways: lane closure lifted"): label="lane_closure_lifted"
        else:continue
        events.append({**m,"case_date":"2026-12-01","road":"M1","direction":"southbound","junctions":"15 to 14","local_clock":t,"event":label})
    assert len(events)==3
    pd.DataFrame(events).to_csv(HERE/"timeline_example.csv",index=False)


def probes(cache):
    sites=pd.read_csv(HERE/"detectors.csv")
    with np.load(HERE/"detector_panel.npz") as z:
        available=dict(zip(z["ids"],np.isfinite(z["speed_kmh"]).sum(axis=1),strict=True))
    sites["historical_valid_quarters"]=sites.id.map(available)
    # Choose established reporting sites without using recent speeds or incident outcomes.
    selected=sites.sort_values(["road","historical_valid_quarters","id"],ascending=[True,False,True]).groupby("road").head(2)
    def query(x):
        site,day=x;tag=pd.Timestamp(day).strftime("%d%m%Y");folder="sentinel_"+tag
        (cache/folder).mkdir(parents=True,exist_ok=True)
        receipt=fetch_report(site,cache,tag,tag,folder)
        return {"road":site.road,"anchor_day":day,"historical_valid_quarters":site.historical_valid_quarters,**receipt}
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(query,[(s,d) for s in selected.itertuples() for d in PROBE_DAYS]))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"source_overlap_probes.csv",index=False)
    if "error" in out and out.error.notna().any():
        raise RuntimeError("Some availability queries failed; retry with the same cache.")
    print(out.groupby("anchor_day").returned_rows.sum().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);a=p.parse_args()
    live(a.cache);timeline(a.cache);probes(a.cache)
