"""Verify speed field coverage on one development day per agency. No event rates or models."""
import argparse
import hashlib
import json
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = "https://webtris.nationalhighways.co.uk/api/v1.0/"
DAY = "01102025"


def download(url, out):
    if not out.exists():
        request = Request(url, headers={"User-Agent":"traffic source coverage research"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=25) as response:
                    data = response.read()
                json.loads(data)
                temporary = out.with_suffix(".tmp")
                temporary.write_bytes(data)
                temporary.replace(out)
                break
            except (URLError, TimeoutError) as error:
                if attempt == 2 or (isinstance(error, HTTPError) and error.code < 500):
                    raise
                time.sleep(1 + attempt)
    blob = out.read_bytes()
    return json.loads(blob), hashlib.sha256(blob).hexdigest()


def distance(site, lat, lon):
    return 111195*math.hypot(site["Latitude"]-lat, (site["Longitude"]-lon)*math.cos(math.radians(lat)))


def webtris(cache):
    metadata, digest = download(BASE+"sites", cache/"uk-sites.json")
    sites = metadata["sites"]
    probes, summary = [], []
    for city, lat, lon, road in [("Greater Manchester",53.4808,-2.2426,"M602"),
                                 ("West Midlands",52.4862,-1.8904,"M6")]:
        near = [r for r in sites if r.get("Latitude") and r.get("Longitude") and distance(r,lat,lon)<=25000]
        active = [r for r in near if r["Status"]=="Active"]
        mainline = sorted([s for s in active if re.fullmatch(road+r"/\d+[AB]",s["Name"])],
                          key=lambda s:(distance(s,lat,lon),int(s["Id"])))
        sample = mainline[:8]
        if city=="Greater Manchester" and not any(s["Id"]=="5688" for s in sample):
            sample += [next(s for s in sites if s["Id"]=="5688")]
        summary.append({"region":city,"radius_km":25,"catalogue_records":len(near),"listed_active":len(active),
                        "sample_road":road,"probed_sites":len(sample)})
        probes.extend([(city,r) for r in sample])
    def probe(pair):
        city, s = pair
        sid = s["Id"]
        url = BASE+f"reports/daily?sites={sid}&start_date={DAY}&end_date={DAY}&page=1&page_size=100"
        entry = {"region":city,"site_id":sid,"site_name":s["Name"],"url":url}
        try:
            report, sha = download(url,cache/f"uk-day-{sid}.json")
            rows = report.get("Rows",[])
            frame = pd.DataFrame(rows)
            speed = pd.to_numeric(frame.get("Avg mph",pd.Series(dtype=float)),errors="coerce")
            volume = pd.to_numeric(frame.get("Total Volume",pd.Series(dtype=float)),errors="coerce")
            entry.update(rows=len(rows), distinct_intervals=frame.get("Time Interval",pd.Series(dtype=str)).nunique(),
                         positive_speed_and_observed_volume=int(((speed>0)&(volume>=0)).sum()),sha256=sha)
        except (ValueError, HTTPError, URLError, TimeoutError) as e:
            entry["download_error"] = str(e)
        return entry
    with ThreadPoolExecutor(4) as pool:
        details = list(pool.map(probe,probes))
    return {"metadata_url":BASE+"sites","metadata_sha256":digest,"catalogue_rows":len(sites),
            "day":"2025-10-01","regions":summary,"samples":details}


def madrid(cache):
    archive = cache/"records-2024-08.zip"
    expected = json.loads((HERE.parent/"madrid"/"sources.json").read_text())[archive.name]["sha256"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    rows = []
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as f:
        fields=["id","fecha","tipo_elem","vmed","intensidad","periodo_integracion","error"]
        for chunk in pd.read_csv(f,sep=";",usecols=fields,chunksize=400_000):
            part = chunk[chunk.fecha.str.startswith("2024-08-01") & (chunk.tipo_elem!="URB") & (chunk.error=="N")]
            if len(part):
                rows.append(part)
    frame = pd.concat(rows,ignore_index=True)
    valid = ((pd.to_numeric(frame.vmed, errors="coerce")>0) & (pd.to_numeric(frame.intensidad, errors="coerce")>=0)
             & (pd.to_numeric(frame.periodo_integracion,errors="coerce")>0))
    measured = frame[valid].drop_duplicates(["tipo_elem","id","fecha"])
    return {"day":"2024-08-01","archive_sha256":expected,
            "categories":[{"type":str(k),"positive_speed_and_observed_flow_site_quarters":len(g),
                           "distinct_monitor_ids":g.id.nunique()} for k,g in measured.groupby("tipo_elem")]}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    result={"scope":"development source availability only", "england":webtris(args.cache),"madrid":madrid(args.cache)}
    (HERE/"speed_sources.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
