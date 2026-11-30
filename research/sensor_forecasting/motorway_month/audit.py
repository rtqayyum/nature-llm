"""Replay primary phase membership with a different algorithm and recover example readings from original sources."""
import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from acquire import HERE, SOURCES, sha
from panels import MONTHS, calendar, short


def independent(region, cache, metadata, calendar_grid=None, within_section=False):
    panel=np.load(cache/f"road_panel_{short(region)}.npz")
    clock=calendar(region) if calendar_grid is None else calendar_grid
    assert np.array_equal(panel["ids"],metadata.id)
    rows=[]
    valid_by_site={}
    cut=7*96
    for idx,r in enumerate(metadata.itertuples()):
        s=pd.Series(panel["speed"][idx],index=clock)
        good=(panel["quality"][idx] & (panel["flow"][idx]>0) & s.gt(0) & s.le(160))
        baseline=s.iloc[:cut][good.iloc[:cut] & (clock[:cut].hour<6)]
        ref=baseline.quantile(.85)
        admitted=len(baseline)>=48 and baseline.index.normalize().nunique()>=4 and 40<=ref<=150 and good.iloc[cut:].mean()>=.75
        if bool(r.eligible)!=admitted:
            raise AssertionError("site eligibility mismatch")
        if not admitted:
            continue
        np.testing.assert_allclose(ref,r.reference_kmh)
        valid_by_site[r.id]=good.to_numpy()
        is_slow=(good & (s<=.6*ref)).to_numpy()
        changes=np.flatnonzero(np.diff(np.r_[False,is_slow,False].astype(int)))
        for start,after in changes.reshape(-1,2):
            if start<cut or after-start<2 or not good.iloc[start-2:start].all() or not (s.iloc[start-2:start]>.6*ref).all():
                continue
            rows.append((r.id,r.road,r.way,r.section,r.marker_km,r.x,r.y,start,after-1))
    phases=pd.DataFrame(rows,columns=["id","road","way","section","km","x","y","s","e"])
    edges=[]
    groups=["road","way","section"] if within_section else ["road","way"]
    for _,g in phases.groupby(groups):
        ordered=list(g.sort_values("s").itertuples())
        for i,a in enumerate(ordered):
            for b in ordered[i+1:]:
                if b.s>a.e+2:
                    break
                if a.id==b.id or abs(a.km-b.km)>3+1e-9 or np.hypot(a.x-b.x,a.y-b.y)>3:
                    continue
                if b.s==a.e+2 and valid_by_site[a.id][a.e+1] and valid_by_site[b.id][a.e+1]:
                    continue
                edges.append((a.Index,b.Index))
    ij=np.asarray(edges,dtype=int).reshape(-1,2)
    graph=coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(len(phases),len(phases)))
    _,phases["component"]=connected_components(graph,directed=False)
    return {frozenset((int(r.id),clock[r.s],clock[r.e]) for r in g.itertuples()) for _,g in phases.groupby("component")}


def raw_selected(cache, examples, region):
    sel=examples[examples.region==region]
    ids=set(sel.id)
    if region=="Madrid":
        records=[]
        archive=cache/"records-2024-08.zip"
        assert sha(archive.read_bytes())==SOURCES[archive.name]
        with zipfile.ZipFile(archive) as z,z.open(z.namelist()[0]) as f:
            for c in pd.read_csv(f,sep=";",chunksize=600000,usecols=["id","fecha","vmed","intensidad","error","periodo_integracion"]):
                a=c[c.id.isin(ids) & (c.error=="N") & (pd.to_numeric(c.periodo_integracion,errors="coerce")>0)].copy()
                records.append(pd.DataFrame({"id":a.id,"t":pd.to_datetime(a.fecha),
                    "speed":pd.to_numeric(a.vmed,errors="coerce"),"flow":pd.to_numeric(a.intensidad,errors="coerce")}))
        return pd.concat(records).drop_duplicates().set_index(["id","t"])
    rows=[]
    manifest=pd.read_csv(HERE/"webtris_sources.csv").set_index("id")
    for detector in ids:
        blob=gzip.decompress((cache/"month_webtris"/f"{detector}.json.gz").read_bytes())
        assert sha(blob)==manifest.loc[detector,"sha256"]
        parsed=pd.DataFrame(json.loads(blob)["Rows"])
        dating=pd.to_datetime(parsed["Report Date"]).dt.normalize()
        # Independent clock reconstruction from the report's end-of-period time.
        quarter=(pd.to_timedelta(parsed["Time Period Ending"]).dt.total_seconds()//900).astype(int)
        rows.append(pd.DataFrame({"id":detector,"t":dating+pd.to_timedelta(quarter*15,unit="m"),
                    "speed":pd.to_numeric(parsed["Avg mph"],errors="coerce")*1.609344,
                    "flow":pd.to_numeric(parsed["Total Volume"],errors="coerce")}))
    return pd.concat(rows).drop_duplicates().set_index(["id","t"])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    coverage=pd.read_csv(HERE/"site_coverage.csv")
    inv=pd.read_csv(HERE/"inventory.csv")
    ledger=pd.read_csv(HERE/"site_run_trace.csv.gz",parse_dates=["start_time","last_low_time"])
    saved=pd.read_csv(HERE/"all_components.csv.gz",parse_dates=["start_time"])
    result=[]
    examples=[]
    for region in MONTHS:
        m=coverage[coverage.region==region].merge(inv[["region","id","marker_km","x","y"]],
                    on=["region","id"],validate="one_to_one").sort_values("id")
        calculated=independent(region,args.cache,m)
        trace=ledger[ledger.region==region]
        archived={frozenset(zip(g.id,g.start_time,g.last_low_time)) for _,g in trace.groupby("event_id")}
        if calculated!=archived:
            raise AssertionError(f"component identity mismatch for {region}")
        event=saved[(saved.region==region)&(saved.detectors==2)].sort_values(["start_time","event_id"]).iloc[0]
        sample=trace[trace.event_id==event.event_id].sort_values(["start_time","id"]).drop_duplicates("id")
        raw=raw_selected(args.cache,sample,region)
        for r in sample.itertuples():
            times=[r.start_time+pd.Timedelta(minutes=v) for v in [-30,-15,0,15]]
            values=raw.loc[[(r.id,t) for t in times]]
            assert (values.flow>0).all()
            np.testing.assert_allclose(values.speed,[r.kmh_minus_30,r.kmh_minus_15,r.kmh_at_start,r.kmh_plus_15])
        examples.append(sample)
        result.append({"region":region,"sites_checked":len(m),"components_identical":len(archived),
                       "local_runs_identical":len(trace),"corroborated_identical":int((saved[saved.region==region].detectors>=2).sum()),
                       "example_event":event.event_id,"raw_speed_and_flow_pairs_checked":4*len(sample)})
    pd.concat(examples).to_csv(HERE/"verified_examples.csv",index=False)
    (HERE/"audit_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
