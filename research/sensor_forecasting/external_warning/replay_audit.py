"""Independent raw-data, hidden-section event and warning replay for the fourth-region test."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXTERNAL,HERE,load_region,sha
from audit import independent
from census import site_eligibility
from episodes import WARMUP
from panels import short


def raw_fields(cache,sites,clock):
    manifests=pd.read_csv(HERE/"external_sources.csv").set_index("id")
    speed=np.full((len(sites),len(clock)),np.nan)
    flow=speed.copy()
    for i,r in enumerate(sites.itertuples()):
        file=cache/"external_webtris"/f"{r.id}.json.gz"
        data=gzip.decompress(file.read_bytes())
        assert sha(data)==manifests.loc[r.id,"sha256"]
        if not data:
            continue
        frame=pd.DataFrame(json.loads(data)["Rows"])
        if frame.empty:
            continue
        day=pd.to_datetime(frame["Report Date"]).dt.normalize()
        end=pd.to_timedelta(frame["Time Period Ending"])
        stamp=day+end.dt.floor("15min")
        ix=clock.get_indexer(stamp)
        assert (ix>=0).all() and len(set(ix))==len(ix) and (frame["Site Name"]==r.site).all()
        speed[i,ix]=pd.to_numeric(frame["Avg mph"],errors="coerce")*1.609344
        flow[i,ix]=pd.to_numeric(frame["Total Volume"],errors="coerce")
    return speed,flow


def section_mask(m,valid,slots):
    flags=pd.Series(False,index=range(slots))
    for ai,a in enumerate(m.itertuples()):
        for b in m.iloc[ai+1:].itertuples():
            if abs(a.marker_km-b.marker_km)>3+1e-9 or np.hypot(a.x-b.x,a.y-b.y)>3:
                continue
            pair=pd.Series(valid[a.Index]&valid[b.Index])
            complete=pair.rolling(4,min_periods=4).sum().eq(4).shift(-1,fill_value=False)
            flags|=complete
    return (flags.shift(-1,fill_value=False)&flags.shift(-2,fill_value=False)&flags.shift(-3,fill_value=False)).to_numpy()[WARMUP:]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    sites,clock,cached,valid=load_region(EXTERNAL,args.cache)
    sp,fl=raw_fields(args.cache,sites,clock)
    with np.load(args.cache/f"road_panel_{short(EXTERNAL)}.npz") as buf:
        np.testing.assert_equal(fl,buf["flow"])
    np.testing.assert_equal(cached,sp)
    np.testing.assert_equal(valid,(sp>0)&(sp<=160)&(fl>0))
    _,_,qual=site_eligibility(sites,clock,sp,valid)
    meta=sites.assign(eligible=qual.eligible,reference_kmh=qual.reference_kmh)
    groups=independent(EXTERNAL,args.cache,meta,calendar_grid=clock,within_section=True)
    starts={str(s):[] for s in sites.section.unique()}
    per_id=sites.set_index("id").section
    for g in groups:
        if len({r[0] for r in g})<2:
            continue
        section={per_id[r[0]] for r in g}
        assert len(section)==1
        begin=min(r[1] for r in g)
        starts[section.pop()].append(clock.get_loc(begin)-WARMUP)
    masks={}; eligible={}
    for s,frame in meta.groupby("section"):
        masks[s]=section_mask(frame[frame.eligible],valid,len(clock))
        eligible[s]=[t for t in sorted(starts[s]) if t>0 and any(masks[s][max(0,t-3):t])]
    outcome=pd.read_csv(HERE/"external_case_support.csv").set_index("section")
    for s in starts:
        assert (len(starts[s]),len(eligible[s]),int(masks[s].sum()))==tuple(outcome.loc[s,["corroborated_starts","observable_events","observable_quarters"]])
    thresholds=json.loads((HERE/"development_lock.json").read_text())["rules"]
    stored=pd.read_csv(HERE/"issued_warnings.csv.gz")
    truth=pd.read_csv(HERE/"external_metrics.csv").set_index("arm")
    scores_checked=0
    for arm,lock in thresholds.items():
        results=[]
        hits=0
        with np.load(HERE/"forecasts"/f"{arm}.npz") as z:
            for s,probs in zip(z["sections"],z["scores"]):
                cooldown=0
                remaining=list(eligible[s])
                for t in range(len(probs)):
                    if t<cooldown or not masks[s][t] or float(probs[t])<lock["threshold"]:
                        continue
                    cooldown=t+4
                    hit=next((v for v in remaining if 1<=v-t<=3),None)
                    if hit is not None:
                        remaining.remove(hit);hits+=1
                    results.append((str(s),t,hit if hit is not None else -1))
                scores_checked+=len(probs)
        original=stored[stored.arm==arm].copy()
        original.matched_onset_slot=original.matched_onset_slot.fillna(-1).astype(int)
        assert sorted(results)==sorted(zip(original.section,original.issue_slot,original.matched_onset_slot))
        assert (hits,len(results)-hits)==tuple(truth.loc[arm,["hits","false_alerts"]])
    result={"raw_site_reports_verified":len(sites),"raw_site_quarters_compared":int(sp.size),
            "normalized_speed_and_flow_fields_match":True,"independently_reconstructed_section_onsets":sum(map(len,eligible.values())),
            "total_individually_checked_forecasts":scores_checked,"operating_policies_reproduced":len(thresholds),
            "frozen_scores_and_primary_issued_warning_matches_agree":True}
    (HERE/"external_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
