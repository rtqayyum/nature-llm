"""Trace one gained and one missed timing example per region back to original detector rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cohorts import HERE, TIMING, TIMING_TEST, arrays
from audit_new import read_raw
from census import site_eligibility
from episodes import WARMUP, link_runs, neighbors, site_runs


def run(cache):
    out=HERE/"timing"
    alerts=pd.read_csv(out/"issued.csv.gz")
    hits=alerts[alerts.outcome=="hit"]
    a,b="dynamic_analogue","static_schedule"
    chosen=[]
    for area in TIMING:
        g=hits[hits.cohort.str.startswith(area)]
        ids={arm:set(zip(part.cohort,part.section,part.onset_slot)) for arm,part in g.groupby("arm")}
        for arm,other in [(a,b),(b,a)]:
            only=g[g.arm==arm].sort_values(["cohort","issue_slot","section"])
            for r in only.itertuples():
                if (r.cohort,r.section,r.onset_slot) not in ids.get(other,set()):
                    chosen.append(r)
                    break
    traces=[]
    for r in chosen:
        sites,c,s,_,v=arrays(cache,r.cohort)
        ref,keep,_=site_eligibility(sites,c,s,v)
        ii=sites.index[keep&(sites.section==r.section)].to_numpy()
        pts=sites.iloc[ii].reset_index(drop=True)
        runs=site_runs(s[ii],v[ii],ref[ii],np.ones(len(ii),bool),.6)
        runs["component"]=link_runs(runs,neighbors(pts),v[ii])
        onset=int(r.onset_slot)+WARMUP
        g=next(g for _,g in runs.groupby("component") if g.i.nunique()>=2 and g.start.min()==onset)
        manifest=pd.read_csv(out/"sources"/f"{r.cohort}.csv").set_index("id")
        for z in g.sort_values(["start","i"]).drop_duplicates("i").head(2).itertuples():
            sid=int(pts.iloc[z.i].id)
            original=read_raw(cache,r.cohort,sid,manifest)
            night=original.reindex(c[:WARMUP][c[:WARMUP].hour<6])
            good=night.kmh.between(0,160,inclusive="right")&(night.volume>0)
            baseline=np.quantile(night.loc[good,"kmh"],.85)
            np.testing.assert_allclose(baseline,ref[ii[z.i]],rtol=0,atol=1e-10)
            values=original.reindex(c[z.start-2:z.start+2]).kmh.to_numpy()
            np.testing.assert_allclose(values,s[ii[z.i],z.start-2:z.start+2])
            assert (values[:2]>.6*baseline).all() and (values[2:]<=.6*baseline).all()
            traces.append(dict(cohort=r.cohort,only_caught_by=r.arm,section=r.section,issue_time=str(c[r.issue_slot+WARMUP]),
                               section_onset=str(c[onset]),site=pts.iloc[z.i].site,id=sid,detector_onset=str(c[z.start]),
                               reference_kmh=baseline,minus30_kmh=values[0],minus15_kmh=values[1],onset_kmh=values[2],plus15_kmh=values[3],
                               raw_sha256=manifest.loc[sid,"sha256"]))
    pd.DataFrame(traces).to_csv(out/"source_examples.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    run(p.parse_args().cache)
