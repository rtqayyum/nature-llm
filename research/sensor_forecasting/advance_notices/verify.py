"""Audit feature visibility, published versions, decisions and a raw paired-detector example."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from data import COHORTS, HERE, RECORDS, arrays, period, save_json, sha
from forecast import ARMS, CORE, QUOTAS, adjust, inputs
from notice_records import clean_text
from audit_new import read_raw, visibility
from census import site_eligibility
from episodes import WARMUP, link_runs, neighbors, site_runs


def select_traces(alerts,events,coverage,source):
    primary=alerts[alerts.arm.eq("s3") & alerts.outcome.eq("hit")].copy()
    baseline=events[events.arm.eq("s1")].groupby(["cohort","section","onset_slot"]).hit.max()
    choices=[]
    for r in primary.itertuples():
        u=int(r.onset_slot)
        with np.load(HERE/"forecasts"/(r.cohort+".npz")) as z:
            i=z["sections"].tolist().index(r.section)
            idx=int(z["issue_witness"][i,r.issue_slot])
        if idx<0:
            continue
        rec=source.loc[idx]
        c=period(r.cohort)[WARMUP:]
        if not rec.start<=c[u]<rec.end:
            continue
        choices.append(dict(cohort=r.cohort,area=r.cohort.split("_")[0],section=r.section,issue_slot=r.issue_slot,
                            onset_slot=u,record_id=idx,priority=int(baseline[r.cohort,r.section,u]),timestamp=str(c[u])))
    for r in coverage[coverage.covered].itertuples():
        choices.append(dict(cohort=r.cohort,area=r.area,section=r.section,issue_slot=-1,onset_slot=r.onset_slot,
                            record_id=r.record_id,priority=2,timestamp=r.onset_time))
    sort=pd.DataFrame(choices).sort_values(["priority","timestamp","section","record_id"])
    return sort.drop_duplicates("area").to_dict("records")


def trace(cache,select,source,snapshots):
    series,examples=[],[]
    for ex in select:
        key=ex["cohort"]
        s=source.loc[ex["record_id"]]
        receipt=snapshots.set_index("date").loc[s.snapshot]
        xml=gzip.decompress((cache/"weekly"/receipt.file).read_bytes())
        assert sha(xml)==receipt.sha256
        found=next(node for node in etree.fromstring(xml).findall(".//{*}HE_PLANNED_WORKS")
                   if node.get("NEW_EVENT_NUMBER")==s.ref and sha(etree.tostring(node))==s.version)
        sites,clock,speed,_,valid=arrays(key)
        ref,keep,_=site_eligibility(sites,clock,speed,valid)
        ids=sites.index[keep&(sites.section==ex["section"])].to_numpy()
        subset=sites.iloc[ids].reset_index(drop=True)
        runs=site_runs(speed[ids],valid[ids],ref[ids],np.ones(len(ids),bool),.6)
        runs["component"]=link_runs(runs,neighbors(subset),valid[ids])
        onset=ex["onset_slot"]+WARMUP
        g=next(g for _,g in runs.groupby("component") if g.i.nunique()>=2 and g.start.min()==onset)
        manifest=pd.read_csv(RECORDS/(key+".csv")).set_index("id")
        for row in g.sort_values(["start","i"]).drop_duplicates("i").head(2).itertuples():
            sid=int(subset.iloc[row.i].id)
            raw=read_raw(cache,key,sid,manifest)
            history=raw.reindex(clock[:WARMUP][clock[:WARMUP].hour<6])
            good=history.kmh.between(0,160,inclusive="right") & (history.volume>0)
            baseline=np.quantile(history.loc[good,"kmh"],.85)
            np.testing.assert_allclose(baseline,ref[ids[row.i]])
            check=raw.reindex(clock[row.start-2:row.start+2]).kmh.to_numpy()
            np.testing.assert_allclose(check,speed[ids[row.i],row.start-2:row.start+2])
            assert (check[:2]>.6*baseline).all() and (check[2:]<=.6*baseline).all()
            slots=np.arange(max(0,onset-6),min(len(clock),onset+7))
            vals=raw.reindex(clock[slots])
            for slot,value,vol in zip(slots,vals.kmh,vals.volume):
                series.append(dict(area=ex["area"],cohort=key,section=ex["section"],site=subset.iloc[row.i].site,
                                   detector=sid,minutes=(slot-onset)*15,kmh=value,reference_kmh=baseline,volume=vol,
                                   raw_sha256=manifest.loc[sid,"sha256"]))
        examples.append({**ex,"first_seen_utc":s.first_seen.isoformat(),"snapshot":s.snapshot,"snapshot_url":receipt.url,
                         "snapshot_sha256":receipt.sha256,"version_sha256":s.version,"work_ref":s.ref,
                         "scheduled_start":str(s.start),"scheduled_end":str(s.end),"published_raw":found.get("PUBLISHED_DATE"),
                         "issue_time":str(clock[WARMUP+ex["issue_slot"]]) if ex["issue_slot"]>=0 else None,
                         "description":clean_text(found.get("DESCRIPTION"))})
    pd.DataFrame(examples).to_csv(HERE/"trace_examples.csv",index=False)
    pd.DataFrame(series).to_csv(HERE/"trace_speeds.csv",index=False)


def audit(cache):
    snapshots,works=inputs()
    source=works.set_index("record_id")
    alerts=pd.read_csv(HERE/"issued.csv.gz").query("policy=='q250'")
    events=pd.read_csv(HERE/"events.csv.gz").query("policy=='q250'")
    cv=pd.read_csv(HERE/"coverage.csv.gz")
    cohort_results=[]
    for key in COHORTS:
        checks=visibility(arrays(key))
        replay=0
        with np.load(HERE/"forecasts"/(key+".npz")) as z:
            prior=z["schedule"]
            idx=np.arange(len(prior))
            for method,(base,field,strength,fixed) in ARMS.items():
                f=z[field] if field else None
                # Independent closed-form log-odds update in double precision for the audit.
                p=z[base].astype(float)
                r=adjust(z[base],f,strength)
                if f is not None:
                    theory=p*np.power(strength,f.astype(float))/(1-p+p*np.power(strength,f.astype(float)))
                    np.testing.assert_allclose(r,theory,rtol=6e-7,atol=2e-7)
                for quota in QUOTAS:
                    label=method+"__"+quota
                    if label not in z:
                        continue
                    used=z[label]
                    assert len(set(used[:,1]))==len(used) and (np.diff(used[:,1])>=4).all()
                    for i,t in used:
                        best=max(idx,key=lambda j:(r[j,t],prior[j,t],-j))
                        assert i==best
                    replay+=len(used)
            win=z["issue_witness"]
            clock=period(key)[WARMUP:]
            for day in range(len(clock)//96):
                w=np.unique(win[:,day*96:(day+1)*96])
                rows=source.loc[w[w>=0]]
                cut=clock[day*96].tz_localize("Europe/London").tz_convert("UTC")
                assert (rows.available_utc<=cut).all() and (rows.published<=cut).all()
        cohort_results.append(dict(cohort=key,hidden_and_future_traffic_tests=checks,
                                   issue_choices_replayed=replay,asof_days_checked=len(clock)//96))
    pd.DataFrame(cohort_results).to_csv(HERE/"audit.csv",index=False)
    trace(cache,select_traces(alerts,events,cv,source),source,snapshots)
    print("Audited",sum(r["issue_choices_replayed"] for r in cohort_results),"issue choices",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_cache",type=Path)
    audit(p.parse_args().source_cache)
