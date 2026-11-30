"""Carry warning thresholds forward with a one-hour cooldown and one alert per credited episode."""
import numpy as np


def replay(cases,scores,threshold,detail=False):
    hit=false=0
    alerts=[]; events=[]; lead=[]
    total=sum(len(c["events"]) for c in cases)
    quarters=sum(int(c["mask"].sum()) for c in cases)
    for c,p in zip(cases,scores):
        targets=c["events"]
        tmask=c["mask"]
        won=np.zeros(len(targets),bool)
        candidates=np.flatnonzero(tmask & (np.asarray(p,dtype=np.float64)>=threshold))
        next_issue=-1
        for t in candidates:
            if t<next_issue:
                continue
            next_issue=t+4
            start=np.searchsorted(targets,t+1)
            end=np.searchsorted(targets,t+3,side="right")
            match=next((j for j in range(start,end) if not won[j]),None)
            if match is None:
                false+=1
            else:
                won[match]=True
                hit+=1
                lead.append(int((targets[match]-t)*15))
            if detail:
                alerts.append({"region":c["region"],"section":c["section"],"issue_slot":int(t),
                               "matched_onset_slot":int(targets[match]) if match is not None else None})
        if detail:
            events.extend({"region":c["region"],"section":c["section"],"onset_slot":int(t),"onset_order":j,"hit":int(won[j])}
                          for j,t in enumerate(targets))
    days=quarters/96
    metrics={"events":total,"hits":hit,"false_alerts":false,"observable_issue_quarters":quarters,
             "observable_section_days":days,"recall":hit/total if total else np.nan,
             "precision":hit/(hit+false) if hit+false else 0.,"false_alerts_per_day":false/days if days else np.nan,
             "median_recorded_lead_minutes":float(np.median(lead)) if lead else None}
    return metrics,alerts,events


def calibrate(cases,scores):
    flat=np.concatenate([p[c["mask"]] for c,p in zip(cases,scores)])
    levels=np.unique(np.r_[np.quantile(flat,np.arange(201)/200),np.nextafter(float(flat.max()),np.inf)])
    total=sum(len(c["events"]) for c in cases)
    allowed=len(flat)/96*.25
    ordered=np.sort(flat.astype(float))
    best=None
    for threshold in levels:
        # Four or fewer above-threshold quarters can be suppressed per warning.
        # Even a hit for every event cannot rescue thresholds with too many raw flags.
        n=len(ordered)-np.searchsorted(ordered,threshold,side="left")
        if (n+3)//4>total+allowed:
            continue
        m,_,_=replay(cases,scores,threshold)
        key=(m["hits"],-m["false_alerts"],threshold)
        if m["false_alerts"]<=allowed and (best is None or key>best[0]):
            best=key,m
    assert best is not None
    return float(best[0][-1]),best[1]
