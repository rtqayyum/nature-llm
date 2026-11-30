"""Read municipal and WebTRIS fields into their source-clock quarter grids."""
import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from acquire import HERE, SOURCES, sha

MONTHS = {"Madrid":"2024-08-01", "Greater Manchester":"2025-09-01", "West Midlands":"2025-09-01"}


def calendar(region):
    first = pd.Timestamp(MONTHS[region])
    return pd.date_range(first-pd.Timedelta(days=7),first+pd.offsets.MonthBegin(1),freq="15min",inclusive="left")


def short(region):
    return region.lower().replace(" ","_")


def madrid_records(cache, sites, clock):
    pieces=[]
    typ = sites.set_index("id").family
    for name in ["records-2024-07.zip","records-2024-08.zip"]:
        path=cache/name
        assert sha(path.read_bytes())==SOURCES[name]
        with zipfile.ZipFile(path) as archive,archive.open(archive.namelist()[0]) as source:
            fields=["id","fecha","tipo_elem","vmed","intensidad","error","periodo_integracion"]
            for part in pd.read_csv(source,sep=";",usecols=fields,chunksize=500_000):
                a=part[part.id.isin(typ.index) & (part.fecha>=clock[0].strftime("%Y-%m-%d"))].copy()
                if a.empty:
                    continue
                a=a[a.tipo_elem==a.id.map(typ)]
                t=pd.to_datetime(a.fecha,format="%Y-%m-%d %H:%M:%S")
                speed=pd.to_numeric(a.vmed,errors="coerce")
                flow=pd.to_numeric(a.intensidad,errors="coerce")
                quality=(a.error=="N") & (pd.to_numeric(a.periodo_integracion,errors="coerce")>0)
                pieces.append(pd.DataFrame({"id":a.id,"t":t,"speed":speed,"flow":flow,"quality":quality}))
    return pd.concat(pieces,ignore_index=True)


def uk_records(cache, sites, clock, receipts_path=HERE/"webtris_sources.csv", folder="month_webtris"):
    receipts=pd.read_csv(receipts_path).set_index("id")
    pieces=[]
    for r in sites.itertuples():
        receipt=receipts.loc[r.id]
        data=gzip.decompress((cache/folder/f"{r.id}.json.gz").read_bytes())
        assert sha(data)==receipt.sha256
        if not data or int(receipt.returned_rows)==0:
            continue
        rr=pd.DataFrame(json.loads(data)["Rows"])
        assert len(rr)==int(receipt.returned_rows) and (rr["Site Name"]==r.site).all()
        intervals=pd.to_numeric(rr["Time Interval"],errors="raise").astype(int)
        dates=pd.to_datetime(rr["Report Date"]).dt.normalize()
        ending=pd.to_timedelta(rr["Time Period Ending"])
        assert intervals.between(0,95).all() and (np.floor(ending.dt.total_seconds()/900)==intervals).all()
        a=pd.DataFrame({"id":r.id,"t":dates+pd.to_timedelta(intervals*15,unit="min"),
                        "speed":1.609344*pd.to_numeric(rr["Avg mph"],errors="coerce"),
                        "flow":pd.to_numeric(rr["Total Volume"],errors="coerce"),"quality":True})
        pieces.append(a)
    if not pieces:
        return pd.DataFrame(columns=["id","t","speed","flow","quality"])
    return pd.concat(pieces,ignore_index=True)


def build(cache, region):
    sites=pd.read_csv(HERE/"inventory.csv").query("region == @region").sort_values("id")
    clock=calendar(region)
    records=(madrid_records if region=="Madrid" else uk_records)(cache,sites,clock)
    save_panel(cache,region,sites,clock,records)


def save_panel(cache,region,sites,clock,records):
    pos=clock.get_indexer(records.t)
    if (pos<0).any():
        raise ValueError("Off-grid or out-of-window source timestamp")
    records["slot"]=pos
    month=records[records.slot>=7*96]
    counts=month.groupby("id").size()
    distinct=records.drop_duplicates(["id","slot","speed","flow","quality"])
    conflicting=distinct.duplicated(["id","slot"],keep=False)
    conflicts=distinct[conflicting & (distinct.slot>=7*96)].drop_duplicates(["id","slot"]).groupby("id").size()
    clean=distinct[~conflicting]
    where=(pd.Index(sites.id).get_indexer(clean.id),clean.slot.to_numpy(int))
    shape=(len(sites),len(clock))
    speed=np.full(shape,np.nan)
    flow=np.full(shape,np.nan)
    present=np.zeros(shape,bool)
    quality=np.zeros_like(present)
    present[where]=True
    quality[where]=clean.quality
    speed[where]=clean.speed
    flow[where]=clean.flow
    np.savez_compressed(cache/f"road_panel_{short(region)}.npz",ids=sites.id,speed=speed,flow=flow,
                        quality=quality,present=present)
    outcomes=[]
    for i,r in enumerate(sites.itertuples()):
        sp,fl,seen,ok=(m[i,7*96:] for m in [speed,flow,present,quality])
        nconf=int(conflicts.get(r.id,0))
        outcomes.append({"region":region,"id":r.id,"source_rows":int(counts.get(r.id,0)),
                         "expected_quarters":len(sp),"absent":int((~seen).sum())-nconf,"conflicts":nconf,
                         "quality_flag_excluded":int((seen & ~ok).sum()),"speed_blank":int((seen & ~np.isfinite(sp)).sum()),
                         "speed_negative":int((seen & (sp<0)).sum()),"speed_over_160":int((seen & (sp>160)).sum()),
                         "zero_speed_positive_flow":int((ok & (sp==0) & (fl>0)).sum()),
                         "zero_speed_without_positive_flow":int((ok & (sp==0) & ~(fl>0)).sum()),
                         "flow_blank":int((seen & ~np.isfinite(fl)).sum()),"flow_negative":int((seen & (fl<0)).sum()),
                         "flow_zero":int((seen & (fl==0)).sum())})
    pd.DataFrame(outcomes).to_csv(cache/f"quality_{short(region)}.csv",index=False)
    print(f"Built {region}: {shape[0]} detectors on {shape[1]} quarter-hours",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--region",choices=list(MONTHS))
    args=cli.parse_args()
    for r in ([args.region] if args.region else MONTHS):
        build(args.cache,r)
