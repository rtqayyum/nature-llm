"""Find site slowdowns and their connected components on the same directional carriageway."""
import numpy as np
import pandas as pd

PREFIX = {"Madrid":"MAD", "Greater Manchester":"MAN", "West Midlands":"WMD"}
WARMUP = 7*96


def neighbors(sites):
    result = []
    for _, points in sites.groupby(["road","way"]):
        for i, first in enumerate(points.itertuples()):
            for second in points.iloc[i+1:].itertuples():
                if (abs(first.marker_km-second.marker_km)<=3.+1e-9 and
                    np.hypot(first.x-second.x,first.y-second.y)<=3.):
                    result.append((first.Index,second.Index))
    return result


def site_runs(speed, finite, ref, eligible, fraction):
    slow = finite & (speed <= fraction*ref[:,None])
    clear = finite & (speed > fraction*ref[:,None])
    rows=[]
    for i in np.flatnonzero(eligible):
        starts = np.flatnonzero(clear[i,:-3] & clear[i,1:-2] & slow[i,2:-1] & slow[i,3:]) + 2
        starts = starts[starts >= WARMUP]
        ends = np.flatnonzero(slow[i] & ~np.r_[slow[i,1:], False])
        for start,end in zip(starts,ends[np.searchsorted(ends,starts)]):
            rows.append((i,int(start),int(end)))
    return pd.DataFrame(rows,columns=["i","start","end"],dtype=int)


def link_runs(runs, pairs, valid):
    # Interval endpoints increase within each site because local runs cannot overlap.
    groups = {i:(g.index.to_numpy(),g.start.to_numpy(),g.end.to_numpy()) for i,g in runs.groupby("i")}
    parents=list(range(len(runs)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,j in pairs:
        if i not in groups or j not in groups:
            continue
        ai,astart,aend = groups[i]
        bi,bstart,bend = groups[j]
        for a,s,e in zip(ai,astart,aend):
            lo=np.searchsorted(bend,s-2)
            hi=np.searchsorted(bstart,e+2,side="right")
            for k in range(lo,hi):
                gap = e+1 if bstart[k]==e+2 else bend[k]+1 if s==bend[k]+2 else None
                if gap is not None and valid[i,gap] and valid[j,gap]:
                    continue
                u,v=root(a),root(bi[k])
                if u!=v:
                    parents[v]=u
    return np.array([root(i) for i in range(len(runs))],dtype=int)


EVENT_COLUMNS = ["region","event_id","road","way","section","start_time","last_low_time","week","detectors",
                 "local_runs","sections_touched","span_minutes","right_censored"]


def make_events(region, sites, speed, valid, ref, eligible, fraction, pairs, clock, with_trace=False):
    runs=site_runs(speed,valid,ref,eligible,fraction)
    runs["component"]=link_runs(runs,pairs,valid)
    detail=[]
    events=[]
    ids=sites.id.to_numpy()
    for _,g in runs.groupby("component"):
        ii=g.i.to_numpy()
        n=len(set(ii))
        starts, ends = g.start.to_numpy(),g.end.to_numpy()
        first=int(np.lexsort((ids[ii],starts))[0])
        origin=sites.iloc[ii[first]]
        start,end=int(starts.min()),int(ends.max())
        eid=f"{PREFIX[region]}-{clock[start]:%Y%m%dT%H%M}-{origin.id}"
        censored=end+1>=len(clock) or any(not valid[i,end+1] for i,e in zip(ii,ends) if e==end)
        events.append((region,eid,origin.road,origin.way,origin.section,clock[start],clock[end],
                       (start-WARMUP)//(7*96)+1,n,len(g),sites.section.iloc[ii].nunique(),15*(end-start+1),censored))
        if with_trace:
            for i,s,e in zip(ii,starts,ends):
                point=sites.iloc[i]
                detail.append({"region":region,"event_id":eid,"detectors_in_component":n,"id":int(point.id),
                               "site":point.site,"section":point.section,"marker_km":point.marker_km,
                               "start_time":clock[s],"last_low_time":clock[e],"reference_kmh":ref[i],
                               "kmh_minus_30":speed[i,s-2],"kmh_minus_15":speed[i,s-1],
                               "kmh_at_start":speed[i,s],"kmh_plus_15":speed[i,s+1]})
    return pd.DataFrame(events,columns=EVENT_COLUMNS),pd.DataFrame(detail)
