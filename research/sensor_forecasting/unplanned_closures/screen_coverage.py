"""Identify historically reporting near-pin pairs using only the fixed April week."""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from archive import HERE, inventory, map_pair, sha
from acquire import fetch_report
from detector_audit import collect, score

OUTPUT=HERE/"coverage"


def screen(cache,catalogue):
    OUTPUT.mkdir(exist_ok=True)
    folder="april_coverage"
    (cache/folder).mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(HERE/"sample.csv")
    sites=inventory(catalogue)
    needed=set()
    for row in sample.itertuples():
        g=sites[(sites.road==row.road)&(sites.direction==row.direction)]
        dist=np.hypot(111.195*(g.lat-row.lat),111.195*np.cos(np.deg2rad((g.lat+row.lat)/2))*(g.lon-row.lon))
        needed.update(g.id[dist<=3])
    candidates=sites[sites.id.isin(needed)].sort_values("id")
    def inspect(row):
        r=fetch_report(row,cache,"13042026","19042026",folder)
        if "error" in r:
            return {**r,"qualified":False}
        raw=gzip.decompress((cache/folder/f"{row.id}.json.gz").read_bytes())
        assert sha(raw)==r["sha256"]
        n=nights=night_days=0
        if r["returned_rows"]:
            rr=pd.DataFrame(json.loads(raw)["Rows"])
            clock=pd.to_datetime(rr["Report Date"]).dt.normalize()+pd.to_timedelta(pd.to_numeric(rr["Time Interval"])*15,unit="min")
            assert clock.ge("2026-04-13").all() and clock.lt("2026-04-20").all()
            df=pd.DataFrame({"t":clock,"speed":pd.to_numeric(rr["Avg mph"],errors="coerce")*1.609344,
                             "flow":pd.to_numeric(rr["Total Volume"],errors="coerce")}).drop_duplicates()
            valid=df[~df.t.duplicated(keep=False)&df.speed.gt(0)&df.speed.le(160)&df.flow.gt(0)]
            n=len(valid);night=valid.t[valid.t.dt.hour<6];nights=len(night);night_days=night.dt.normalize().nunique()
        return {**r,"valid_quarters":n,"valid_night":nights,"valid_nights":night_days,
                "qualified":bool(n>=.8*672 and nights>=48 and night_days>=4)}
    with ThreadPoolExecutor(7) as pool:
        rows=list(pool.map(inspect,candidates.itertuples()))
    receipts=pd.DataFrame(rows)
    receipts.to_csv(OUTPUT/"april_receipts.csv",index=False)
    if "error" in receipts and receipts.error.notna().any():
        raise RuntimeError("Incomplete public source requests. Run screen again with the same cache.")
    ok=sites[sites.id.isin(receipts.loc[receipts.qualified,"id"])]
    sample[["site_a","site_b","max_pin_distance_km","pair_distance_km"]]=pd.DataFrame(
        [map_pair(row,ok) for row in sample.itertuples()],index=sample.index)
    sample.to_csv(OUTPUT/"sample.csv",index=False)
    ids=set(sample.site_a.dropna())|set(sample.site_b.dropna())
    ok[ok.id.isin(ids)].sort_values("id").to_csv(OUTPUT/"detectors.csv",index=False)
    lock={"sample_sha256":sha((OUTPUT/"sample.csv").read_bytes()),"candidate_sites":len(receipts),
          "april_qualified":int(receipts.qualified.sum()),"mapped":int(sample.site_a.notna().sum()),
          "detectors":len(ids),"april_receipts_sha256":sha((OUTPUT/"april_receipts.csv").read_bytes())}
    (OUTPUT/"sample_lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    print(lock,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["screen","collect","score"])
    p.add_argument("--cache",type=Path)
    p.add_argument("--catalogue",type=Path)
    a=p.parse_args()
    if a.action=="screen":
        screen(a.cache,a.catalogue)
    elif a.action=="collect":
        collect(a.cache,OUTPUT)
        score(OUTPUT)
    else:
        score(OUTPUT)
