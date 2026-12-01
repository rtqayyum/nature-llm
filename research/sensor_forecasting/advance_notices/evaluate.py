"""Score only frozen S3 issue decisions and audit notice coverage and ranking."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from data import CENTRES, COHORTS, HERE, PANELS, RECORDS, S2, arrays, save_json, sha
from forecast import ARMS, CORE, QUOTAS, adjust, exposure, inputs
from notice_records import GZIP, OLD
from cohorts import arrays as earlier_arrays
from evaluate_new import EVENT_COLUMNS, ISSUE_COLUMNS, pooled_metrics
from operating import metrics, outcomes
from targets import build_cases

PAIRS=[("s3",key) for key in ("s1","s2_num","s2_llm","fields","rules","fixed_times","late")]
PAIRS += [(key,"s1") for key in ("fields","rules","s2_num","s2_llm","s2_s3")]
PAIRS += [("s2_s3","s2_llm"),("s2_s3","s3")]


def covered_events(key,clock,cases,look,witness,source,base_hits):
    result=[]
    for i,case in enumerate(cases):
        for j,u in enumerate(case["events"]):
            ids=[int(witness[h-1,i,u]) if u>=h and look[i][u-h]==u else -1 for h in (1,2,3)]
            best=next((x for x in ids if x>=0),-1)
            event_time=clock[u]
            info=dict(cohort=key,area=key.split("_")[0],section=case["section"],onset_slot=int(u),
                      onset_order=j,onset_time=str(event_time),s1_hit=int((case["section"],j) in base_hits),
                      covered15=ids[0]>=0,covered30=ids[1]>=0,covered45=ids[2]>=0,covered=best>=0,
                      record_id=best,ref="",version="",distance_m=None,source_age_hours=None)
            if best>=0:
                row=source.loc[best]
                local=event_time.tz_localize("Europe/London",ambiguous=False,nonexistent="shift_forward")
                age=(local.tz_convert("UTC")-row.first_seen).total_seconds()/3600
                assert age>=.25
                info.update(ref=row.ref,version=row.version,distance_m=row.distance_m,source_age_hours=age)
            result.append(info)
    return result


def archived_baseline_support(files,works,cache):
    results=[]
    indexed=works.set_index("record_id")
    for area,months in OLD.items():
        root=S2/"timing" if area in ("leicester","preston") else S2
        arm="static_schedule" if root.name=="timing" else "schedule"
        policy="matched_quota" if root.name=="timing" else "fixed"
        known=pd.read_csv(root/"events.csv.gz").query("arm == @arm and policy == @policy")
        for month in months:
            key=f"{area}_{month}"
            sites,clock,speed,_,valid=earlier_arrays(cache,key)
            cases=build_cases(sites,clock,speed,valid)
            clock=clock[7*96:]
            sec=[c["section"] for c in cases]
            lookup=outcomes(cases)
            witness=exposure(area,sec,clock,files,works)["onset_witness"]
            rows=known[known.cohort==key]
            hits=set(zip(rows[rows.hit==1].section,rows[rows.hit==1].onset_order))
            assert int(sum(len(c["events"]) for c in cases))==len(rows)
            results.extend(covered_events(key,clock,cases,lookup,witness,indexed,hits))
    pd.DataFrame(results).to_csv(HERE/"prior_coverage.csv.gz",index=False,compression=GZIP)


def paired(event,sections,days):
    selected=event[event.policy=="q250"]
    wide=selected.pivot(index=["cohort","section","onset_order","onset_slot"],columns="arm",values="hit").reset_index()
    rng=np.random.default_rng(20261201)
    reports=[]
    pooled=None
    point=None
    for area in CENTRES:
        names=sections[area]
        n=len(names)
        sec=rng.integers(n,size=(2000,n))
        cube_draws=np.zeros((2000,len(PAIRS)+1),dtype=np.int32)
        totals=np.zeros(len(PAIRS)+1,dtype=np.int32)
        for key in [c for c in COHORTS if c.startswith(area+"_")]:
            table=wide[wide.cohort==key]
            length=days[key]
            cube=np.zeros((n,length,len(PAIRS)+1),dtype=np.int16)
            si=names.get_indexer(table.section)
            di=table.onset_slot.to_numpy(dtype=int)//96
            np.add.at(cube[...,0],(si,di),1)
            for j,(arm,control) in enumerate(PAIRS,1):
                np.add.at(cube[...,j],(si,di),(table[arm]-table[control]).to_numpy(dtype=int))
            first=rng.integers(length,size=(2000,(length+1)//2))
            ds=np.stack((first,(first+1)%length),axis=-1).reshape(2000,-1)[:,:length]
            cube_draws+=cube[sec[:,:,None],ds[:,None,:]].sum(axis=(1,2),dtype=np.int32)
            totals+=cube.sum(axis=(0,1),dtype=np.int32)
        reports.append((area,cube_draws,totals))
        pooled=cube_draws.copy() if pooled is None else pooled+cube_draws
        point=totals.copy() if point is None else point+totals
    reports.append(("pooled",pooled,point))
    result=[]
    for area,draws,totals in reports:
        positive=draws[:,0]>0
        for j,(a,b) in enumerate(PAIRS,1):
            pct=100.*draws[positive,j]/draws[positive,0]
            lo,hi=np.quantile(pct,[.025,.975]) if len(pct) else (np.nan,np.nan)
            result.append(dict(area=area,arm=a,control=b,events=totals[0],net_hits=totals[j],
                               gain_pp=100.*totals[j]/totals[0] if totals[0] else np.nan,
                               lower_pp=lo,upper_pp=hi,replicates=int(positive.sum())))
    return wide,pd.DataFrame(result)


def ranking(groups):
    rows,curves=[],[]
    labels=np.concatenate(groups["truth"])
    for arm in CORE:
        scores=np.concatenate(groups[arm])
        prevalence=labels.mean()
        ap=average_precision_score(labels,scores)
        precision,recall,_=precision_recall_curve(labels,scores)
        # Monotone envelope at a fixed recall grid, used for presentation only.
        order=np.argsort(recall,kind="stable")
        rec,pr=recall[order],precision[order]
        prec=np.maximum.accumulate(pr[::-1])[::-1]
        for target in np.linspace(0,1,201):
            curves.append(dict(arm=arm,recall=target,interpolated_precision=prec[np.searchsorted(rec,target)]))
        rows.append(dict(arm=arm,observable_quarters=len(labels),positive_quarters=int(labels.sum()),
                         prevalence=prevalence,average_precision=ap))
    pd.DataFrame(rows).to_csv(HERE/"ranking.csv",index=False)
    pd.DataFrame(curves).to_csv(HERE/"precision_recall.csv",index=False)


def evaluate(cache):
    lock=json.loads((HERE/"forecast_lock.json").read_text())
    assert all(sha((HERE/k).read_bytes())==v for k,v in lock["inputs"].items())
    files,works=inputs()
    indexed=works.set_index("record_id")
    stats,issued,events,coverage,support=[],[],[],[],[]
    groups={a:[] for a in ("truth",*CORE)}
    sections,days={},{}
    for key,item in lock["cohorts"].items():
        path=HERE/"forecasts"/(key+".npz")
        assert sha(path.read_bytes())==item["sha256"] and sha((PANELS/(key+".npz")).read_bytes())==item["observations"]
        area=key.split("_")[0]
        sites,clock,speed,_,valid=arrays(key)
        cases=build_cases(sites,clock,speed,valid)
        clock=clock[7*96:]
        look=outcomes(cases)
        lookup=np.stack(look)
        with np.load(path) as z:
            names=z["sections"]
            assert list(names)==[c["section"] for c in cases]
            sections[area]=pd.Index(names)
            days[key]=len(clock)//96
            base_hits=set()
            for policy in QUOTAS:
                for arm in ARMS:
                    weight=arm+"__"+policy
                    if weight not in z:
                        continue
                    choices=z[weight]
                    slots=[choices[choices[:,0]==i,1] for i in range(len(names))]
                    m,aa,ee=metrics(cases,look,slots,detail=True)
                    v=lookup[choices[:,0],choices[:,1]]
                    assert (m["hits"],m["false_alerts"],m["unverified"])==((v>=0).sum(),(v==-1).sum(),(v==-2).sum())
                    assert m["total_issued"]==len(choices)
                    stats.append(dict(cohort=key,policy=policy,arm=arm,**m))
                    issued.extend((key,policy,arm,*row) for row in aa)
                    events.extend((key,policy,arm,*row) for row in ee)
                    if policy=="q250" and arm=="s1":
                        base_hits={(row[0],row[1]) for row in ee if row[3]}
            coverage.extend(covered_events(key,clock,cases,look,z["onset_witness"],indexed,base_hits))
            observed=lookup!=-2
            native=z["native"]>0
            groups["truth"].append((lookup>=0)[observed])
            for arm in CORE:
                model,field,strength,_=ARMS[arm]
                scores=adjust(z[model],z[field] if field else None,strength)
                groups[arm].append(scores[observed])
            support.append(dict(cohort=key,area=area,sites=len(sites),sections=len(names),events=sum(len(c["events"]) for c in cases),
                                calendar_quarters=observed.size,observed_quarters=int(observed.sum()),days=len(clock)//96,
                                native_event_free=int((native&(lookup==-1)).sum()),event_free=int((lookup==-1).sum()),
                                native_positive=int((native&(lookup>=0)).sum()),positive=int((lookup>=0).sum()),
                                archive_days=int((z["snapshot_dates"]!=-1).sum())))
    month=pd.DataFrame(stats)
    month.to_csv(HERE/"monthly_results.csv",index=False)
    af=pd.DataFrame(issued,columns=ISSUE_COLUMNS)
    af["onset_slot"]=af.onset_slot.astype("Int64")
    af.to_csv(HERE/"issued.csv.gz",index=False,compression=GZIP)
    ef=pd.DataFrame(events,columns=EVENT_COLUMNS)
    ef.to_csv(HERE/"events.csv.gz",index=False,compression=GZIP)
    reg=pooled_metrics(month,af,areas=CENTRES)
    reg.to_csv(HERE/"results.csv",index=False)
    cv=pd.DataFrame(coverage)
    cv.to_csv(HERE/"coverage.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(support).to_csv(HERE/"support.csv",index=False)
    wide,ci=paired(ef,sections,days)
    ci.to_csv(HERE/"paired.csv",index=False)
    overlaps=[]
    for group in [*CENTRES,"pooled"]:
        g=wide if group=="pooled" else wide[wide.cohort.str.startswith(group)]
        for a,b in PAIRS:
            counts=np.bincount((g[a]*2+g[b]).astype(int),minlength=4)
            overlaps.append(dict(area=group,arm=a,control=b,neither=counts[0],lost=counts[1],gained=counts[2],shared=counts[3]))
    pd.DataFrame(overlaps).to_csv(HERE/"overlap.csv",index=False)
    ranking(groups)
    archived_baseline_support(files,works,cache)
    diff=ci.query("arm=='s3' and control=='s1'").set_index("area")
    primary=reg.query("policy=='q250' and area=='pooled'").set_index("arm")
    decision=bool(diff.loc["pooled","gain_pp"]>=10 and diff.loc["pooled","lower_pp"]>0 and
                  (diff.loc[list(CENTRES),"gain_pp"]>0).all() and primary.loc["s3","false_alerts"]<=primary.loc["s1","false_alerts"] and
                  primary.loc["s3","unverified"]<=primary.loc["s1","unverified"])
    save_json(HERE/"decision.json",{"large_transferable_gain":decision,"primary":"s3","control":"s1",
              "cohorts":len(month.cohort.unique()),"quota_per_section_day":.25,"planned_notices_only":True})
    print(primary[["events","hits","false_alerts","unverified","total_issued","recall","median_lead_minutes"]].to_string(),flush=True)
    print(ci.query("area=='pooled'").to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("earlier_panel_cache",type=Path)
    evaluate(p.parse_args().earlier_panel_cache)
