"""Acquire and audit development archive rows, then freeze a detector-pair sample."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from lxml import html

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "motorway_month"))
from acquire import SOURCES, sha

URL = "https://www.traffic-update.co.uk/data/archive.asp"
ROADS = ("M1", "M4", "M6")
DATES = pd.date_range("2026-05-25", "2026-06-03", freq="D")
DIRECTION = re.compile(r"\b(northbound|southbound|eastbound|westbound)\b", re.I)


def get_query(spec, cache):
    road, day = spec
    args = dict(road=road, region="", date=str(day.date()), id="")
    name = road + "_" + args["date"]
    path, meta = cache / (name + ".html.gz"), cache / (name + ".json")
    for attempt in range(3):
        try:
            if path.exists() and meta.exists():
                raw = gzip.decompress(path.read_bytes())
                receipt = json.loads(meta.read_text())
                assert sha(raw) == receipt["sha256"]
            else:
                req = Request(URL, data=urlencode(args).encode(), headers={"Referer": "https://www.traffic-update.co.uk/archive/"})
                with urlopen(req, timeout=30) as response:
                    raw = response.read()
                    receipt = {"road": road, "query_day": args["date"], "http_status": response.status,
                               "research_retrieved_utc": datetime.now(timezone.utc).isoformat(),
                               "server_date": response.headers.get("Date"), "sha256": sha(raw), "bytes": len(raw)}
                path.write_bytes(gzip.compress(raw, mtime=0))
                meta.write_text(json.dumps(receipt))
            break
        except (OSError, ValueError) as err:
            if attempt == 2:
                return {"road":road, "query_day":args["date"], "state":"request_failed", "error":str(err)}, []
    doc = html.fromstring(raw)
    rows = []
    for node in doc.xpath('//*[contains(concat(" ",normalize-space(@class)," ")," natIncident ")]'):
        links = node.xpath('.//a[contains(@href,"/archive/#")]/@href')
        if not links:
            raise ValueError("missing incident permalink")
        identity = links[0].split("#")[-1]
        title = node.xpath("string(./h4/text()[1])").strip()
        text = " ".join(" ".join(node.xpath("./p/text()")).split())
        summary = node.xpath("string(./p/b)").strip()
        dates = node.xpath("./p/em/b/text()")
        reported = pd.to_datetime(" ".join(dates[:2]), format="%A, %d %B %Y %H:%M", errors="coerce")
        pin = re.search(r"/maps/(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)\.jpg", str(node.xpath("./img/@src")))
        def field(name):
            match = re.search(r"(?:^|\.\s*|\s{2})" + name + r"\s*:\s*(.*?)(?:\.(?:\s|$)|$)", text, re.I)
            return match.group(1).strip() if match else ""
        location, lanes, reason = field("Location"), field("Lane Closures?"), field("Reason")
        direction = DIRECTION.search(location or title)
        running = re.search(r"\blanes?\s+(?:number\s+)?\d+|\ball (?:running )?lanes\b", lanes, re.I)
        active = bool(re.search(r"\b(?:is|are) (?:currently )?(?:closed|blocked)\b", lanes, re.I))
        unplanned = bool(re.search(r"collision|accident|broken down|breakdown|obstruction|shed load|vehicle fire|spillage|debris|overturned|vehicle on fire",reason,re.I))
        mainline = not re.search(r"slip|entry ramp|exit ramp|link road|roundabout",location,re.I)
        correct = bool(re.search(r"\b" + road + r"\b",title,re.I))
        qualified = bool(correct and mainline and unplanned and running and active and direction and pin and pd.notna(reported))
        rows.append({"archive_id": identity, "road":road,"query_day":args["date"],
                     "local_report_clock":str(reported) if pd.notna(reported) else "",
                     "category": summary.removeprefix("Incident: "), "direction":direction[1].lower() if direction else "",
                     "lat":float(pin[1]) if pin else None,"lon":float(pin[2]) if pin else None,
                     "reason":reason,"lane_field":lanes,"mainline":mainline,"qualifies":qualified,
                     "has_previous_reason":bool(re.search(r"previous reason\s*:",text,re.I)),
                     "has_clear_time":len(dates)>=4,"body_sha256":sha(text.encode()),
                     "archive_response_sha256":receipt["sha256"]})
    state = "rows" if rows else ("date_rejected" if "crystal ball" in doc.text_content().lower() else "no_rows_returned")
    return {**receipt,"state":state,"rows":len(rows)}, rows


def inventory(catalogue):
    raw = catalogue.read_bytes()
    assert sha(raw) == SOURCES["uk-sites.json"]
    sites = []
    for rec in json.loads(raw)["sites"]:
        m = re.fullmatch(r"(M\d+)/(\d+)([AB])", rec["Name"].strip(),re.I)
        desc = rec["Description"]
        direction = DIRECTION.search(desc.replace("-", ""))
        if m and direction and m[1].upper() in ROADS and 'slip' not in desc.lower():
            sites.append(dict(id=int(rec["Id"]), site=rec["Name"], road=m[1].upper(),direction=direction[1].lower(),
                              marker_km=int(m[2])/10, lat=float(rec["Latitude"]), lon=float(rec["Longitude"]),region="s5"))
    return pd.DataFrame(sites)


def map_pair(row, sites):
    g=sites[(sites.road==row.road) & (sites.direction==row.direction)].copy()
    def distance(la,lo,lb,lob):
        return np.hypot(111.195*(la-lb), 111.195*np.cos(np.deg2rad((la+lb)/2))*(lo-lob))
    g["pin_km"]=distance(g.lat,g.lon,row.lat,row.lon)
    nearby=g[g.pin_km<=3].sort_values("id")
    choices=[]
    for a,b in itertools.combinations(nearby.itertuples(),2):
        sep=distance(a.lat,a.lon,b.lat,b.lon)
        if .35<=sep<=3 and .35-1e-7<=abs(a.marker_km-b.marker_km)<=3+1e-7:
            choices.append((max(a.pin_km,b.pin_km),a.id,b.id,sep))
    if choices:
        dist,first,second,sep=min(choices)
        return first,second,round(dist,4),round(sep,4)
    return None,None,None,None


def freeze(cache, catalogue):
    cache.mkdir(parents=True,exist_ok=True)
    jobs=list(itertools.product(ROADS,DATES))
    with ThreadPoolExecutor(3) as pool:
        result=list(pool.map(lambda spec:get_query(spec,cache),jobs))
    receipts=pd.DataFrame([receipt for receipt,_ in result])
    receipts.to_csv(HERE/"search_receipts.csv",index=False)
    allrows=pd.DataFrame([v for _,rows in result for v in rows])
    allrows=allrows.sort_values(["archive_id","query_day","road"])
    allrows.to_csv(HERE/"archive_index.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    # Keep one result per identity. The archive time and payload provenance remain unverified.
    first=allrows.drop_duplicates("archive_id")
    elig=first[first.qualifies].copy()
    elig["order_sha256"]=elig.archive_id.map(lambda x:sha(x.encode()))
    sampled=elig.sort_values("order_sha256").head(24).reset_index(drop=True)
    sites=inventory(catalogue)
    sampled[["site_a","site_b","max_pin_distance_km","pair_distance_km"]]=pd.DataFrame(
        [map_pair(row, sites) for row in sampled.itertuples()],index=sampled.index)
    sampled.to_csv(HERE/"sample.csv",index=False)
    subset=sites[sites.id.isin(set(sampled.site_a.dropna())|set(sampled.site_b.dropna()))].sort_values("id")
    subset.to_csv(HERE/"detectors.csv",index=False)
    stat={"searches":len(jobs),"query_states":receipts.state.value_counts().to_dict(),"archive_rows":len(allrows),
          "unique_ids":len(first),"qualifying":len(elig),"qualifying_with_previous_reason":int(elig.has_previous_reason.sum()),
          "sampled":len(sampled),"mapped":int(sampled.site_a.notna().sum()),"unique_detectors":len(subset),
          "sample_sha256":sha((HERE/"sample.csv").read_bytes()),"catalogue_sha256":SOURCES["uk-sites.json"]}
    (HERE/"sample_lock.json").write_text(json.dumps(stat,indent=2)+"\n")
    print(stat,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("catalogue",type=Path)
    a=p.parse_args()
    freeze(a.cache,a.catalogue)
