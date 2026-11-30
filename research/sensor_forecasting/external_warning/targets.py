"""Retrospective labels and evaluable time windows for a fully hidden section."""
import numpy as np

from common import sections_of
from census import site_eligibility
from episodes import WARMUP, link_runs, neighbors, site_runs


def build_cases(sites,clock,speed,valid):
    _,keep,table=site_eligibility(sites,clock,speed,valid)
    ref=table.reference_kmh.to_numpy()
    sections=sections_of(sites)
    cases=[]
    for s in sections.itertuples():
        members=sites.index[(sites.section==s.section) & keep].to_numpy()
        points=sites.iloc[members].reset_index(drop=True)
        pairs=neighbors(points)
        obs=valid[members]
        runs=site_runs(speed[members],obs,ref[members],np.ones(len(points),bool),.6)
        runs["component"]=link_runs(runs,pairs,obs)
        starts=sorted(int(g.start.min())-WARMUP for _,g in runs.groupby("component") if g.i.nunique()>=2)
        good=np.zeros(len(clock),bool)
        for i,j in pairs:
            paired=obs[i]&obs[j]
            good[2:-1]|=paired[:-3]&paired[1:-2]&paired[2:-1]&paired[3:]
        observed=np.zeros(len(clock),bool)
        observed[:-3]=good[1:-2]&good[2:-1]&good[3:]
        mask=observed[WARMUP:]
        eligible=np.array([u for u in starts if u>0 and mask[max(0,u-3):u].any()],dtype=int)
        y=np.zeros(len(mask),bool)
        for u in eligible:
            y[max(0,u-3):u]=True
        cases.append({"region":s.region if hasattr(s,"region") else sites.region.iloc[0],"section":s.section,"mask":mask,
                      "y":y,"events":eligible,"all_observed_starts":len(starts),"label_sites":len(members)})
    return cases
