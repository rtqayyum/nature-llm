"""Select road sites by map and download complete National Highways site reports."""
import argparse
import gzip
import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = {
    "sites-2024-07.csv": "c00fdad36209df3be8c8a45dc01dd082af53b09d2b4aacf5b1c3038fc27df799",
    "records-2024-07.zip": "5afbd55fe1f23b46b3f8ec992aeb8a4e676d80763287b91a72f1378c68b6f20f",
    "records-2024-08.zip": "09179106e033820d627d1704314c0aa3208a597f1286f7f232b802595a7787be",
    "uk-sites.json": "ff358e67ab1383c302752907024f52cafb77a1950dd948ff1967d8094e007070",
}
CENTRES = {"Greater Manchester": (53.4808,-2.2426,("M60","M62","M56")),
           "West Midlands": (52.4862,-1.8904,("M6","M42","M5"))}
BASES = ["https://webtris.nationalhighways.co.uk/api/v1.0/",
         "https://apptris-a-uks.azurewebsites.net/api/v1.0/"]
GAP_KM = .350


def sha(data):
    return hashlib.sha256(data).hexdigest()


def xy_km(lat, lon, midlat):
    return 111.195*lon*math.cos(math.radians(midlat)), 111.195*lat


def item(region, route, way, mark, site_id, name, lat, lon, centre, family):
    x,y = xy_km(lat,lon,centre[0])
    cx,cy = xy_km(*centre,centre[0])
    band = int(math.floor((mark+1e-9)/5))*5
    return dict(region=region, road=route, way=way, band_km=band,
                section=f"{route} {way} {band:03d}-{band+5:03d}", id=int(site_id),
                site=name, marker_km=mark, lat=lat, lon=lon, x=x, y=y,
                centre_km=math.hypot(x-cx,y-cy), family=family)


def select_inventory(cache, centres=CENTRES, include_madrid=True):
    items = []
    m = pd.read_csv(cache/"sites-2024-07.csv",sep=";") if include_madrid else None
    madrid_sites = m.dropna(subset=["nombre","latitud","longitud"]).itertuples() if m is not None else ()
    for r in madrid_sites:
        pm = re.fullmatch(r"PM([12])(\d{3})1",str(r.nombre))
        tunnel = re.fullmatch(r"(\d{2})([NX])C(\d{2})PM\d{2}",str(r.nombre))
        if pm and r.tipo_elem=="M30":
            way, marker, family = {"1":"inner","2":"outer"}[pm[1]],int(pm[2])/10,"M30"
        elif tunnel and r.tipo_elem in ("other","C30"):
            way, marker, family = {"N":"inner","X":"outer"}[tunnel[2]],int(tunnel[1])+int(tunnel[3])/100,"C30"
        else:
            continue
        items.append(item("Madrid","M-30",way,marker,r.id,r.nombre,r.latitud,r.longitud,(40.4168,-3.7038),family))
    uk = json.loads((cache/"uk-sites.json").read_bytes())["sites"]
    for region,(lat,lon,routes) in centres.items():
        for r in uk:
            match = re.fullmatch(r"(M\d+)/(\d+)([AB])",str(r["Name"]))
            if not match or match[1] not in routes or r["Status"]!="Active" or not r.get("Latitude") or not r.get("Longitude"):
                continue
            site = item(region,match[1],match[3],int(match[2])/10,r["Id"],r["Name"],r["Latitude"],r["Longitude"],
                        (lat,lon),"WebTRIS")
            if site["centre_km"]<=25:
                items.append(site)
    candidates = pd.DataFrame(items).sort_values(["region","road","way","marker_km","id"])
    selected, statistics = [], []
    for (region,road,way),group in candidates.groupby(["region","road","way"],sort=True):
        keep = []
        for row in group.itertuples():
            if all(abs(row.marker_km-r.marker_km)>=GAP_KM and math.hypot(row.x-r.x,row.y-r.y)>=GAP_KM for r in keep):
                keep.append(row)
        unique = candidates.loc[[r.Index for r in keep]]
        if region=="Madrid":
            chosen = unique.index.tolist()
        else:
            eligible = unique.groupby("band_km").centre_km.agg(["size","median"])
            bands = eligible[eligible["size"]>=3].sort_values(["median","band_km"]).head(3).index
            chosen = []
            for band in bands:
                pts = unique[unique.band_km==band]
                marks = pts.marker_km.to_numpy()
                take = [int(np.argmin(abs(marks-(marks.min()+marks.max())/2)))]
                while len(take)<min(5,len(pts)):
                    take.append(int(np.argmax(np.min(abs(marks[:,None]-marks[take]),axis=1))))
                chosen.extend(pts.index.to_numpy()[take].tolist())
        selected.extend(chosen)
        statistics.append({"region":region,"road":road,"way":way,"map_candidates":len(group),
                           "separated_sites":len(unique),"selected":len(chosen)})
    sites = candidates.loc[selected].sort_values(["region","road","way","marker_km","id"]).reset_index(drop=True)
    assert not sites.duplicated(["region","id"]).any()
    return sites,pd.DataFrame(statistics)


def fetch_report(row, cache, start="25082025", end="30092025", folder="month_webtris"):
    """Use equivalent public hosts on transient failures; preserve original bytes and provenance."""
    suffix = f"reports/daily?sites={row.id}&start_date={start}&end_date={end}&page=1&page_size=4000"
    file = cache/folder/f"{row.id}.json.gz"
    sourcefile = file.with_suffix(".source.json")
    if file.exists() and sourcefile.exists():
        raw = gzip.decompress(file.read_bytes())
        source = json.loads(sourcefile.read_text())
        if sha(raw)!=source["sha256"] or not source["url"].endswith(suffix):
            raise ValueError(f"cached site hash mismatch: {row.id}")
    else:
        errors = []
        for try_id in range(4):
            url = BASES[try_id%len(BASES)] + suffix
            try:
                req = Request(url,headers={"User-Agent":"nature-llm public traffic research"})
                with urlopen(req,timeout=45) as response:
                    raw = response.read()
                    status = response.status
                if status==204:
                    raw = b""
                    rows = []
                else:
                    report = json.loads(raw)
                    rows = report["Rows"]
                    header = report["Header"]
                    if int(header["row_count"])!=len(rows) or len(rows)>4000 or header.get("links"):
                        raise ValueError("incomplete page")
                    if any(r["Site Name"]!=row.site for r in rows):
                        raise ValueError("site name mismatch")
                source = {"url":url,"http_status":status,"byte_count":len(raw),"sha256":sha(raw),"returned_rows":len(rows)}
                temp = file.with_suffix(".tmp")
                temp.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
                temp.replace(file)
                sourcefile.write_text(json.dumps(source))
                break
            except (HTTPError,URLError,TimeoutError,ValueError,KeyError,OSError) as err:
                errors.append(str(err))
                time.sleep(1+try_id)
        else:
            return {"region":row.region,"id":row.id,"site":row.site,"error":" | ".join(errors)}
    return {"region":row.region,"id":row.id,"site":row.site,**source}


def store_receipts(frame,path,cache,verify):
    if verify and path.exists():
        keys=["site","http_status","byte_count","sha256","returned_rows"]
        before=pd.read_csv(path).set_index("id").sort_index()[keys]
        after=frame.set_index("id").sort_index()[keys]
        if not before.equals(after):
            mismatch=cache/(path.parent.name+"-"+path.name)
            frame.to_csv(mismatch,index=False)
            raise ValueError(f"Source material changed. New receipts saved to {mismatch}")
        return
    frame.to_csv(path,index=False)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--workers",type=int,default=5)
    cli.add_argument("--frozen-map",action="store_true",help="Use the published detector inventory as the site list.")
    args=cli.parse_args()
    cache=args.cache
    if args.frozen_map:
        sites=pd.read_csv(HERE/"inventory.csv")
    else:
        for name in ("sites-2024-07.csv","uk-sites.json"):
            assert sha((cache/name).read_bytes())==SOURCES[name], name
        sites,stats=select_inventory(cache)
        sites.to_csv(HERE/"inventory.csv",index=False)
        stats.to_csv(HERE/"map_selection.csv",index=False)
    print(sites.groupby("region").agg(sites=("id","size"),sections=("section","nunique")),flush=True)
    folder=cache/"month_webtris"
    folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        requests=list(sites[sites.family=="WebTRIS"].itertuples())
        results=[]
        for i,value in enumerate(pool.map(lambda r:fetch_report(r,cache),requests),1):
            results.append(value)
            if i%25==0 or i==len(requests):
                print(f"{i}/{len(requests)} site reports checked",flush=True)
    table=pd.DataFrame(results)
    if any("error" in r for r in results):
        table.to_csv(cache/"incomplete_webtris_sources.csv",index=False)
        raise RuntimeError("one or more site reports could not be downloaded; retry the same sample")
    store_receipts(table,HERE/"webtris_sources.csv",cache,args.frozen_map)


if __name__=="__main__":
    main()
