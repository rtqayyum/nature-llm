"""Measure exposure, event counts, sensitivity and readiness under the registered study design."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from acquire import HERE
from episodes import WARMUP, make_events, neighbors
from panels import MONTHS, calendar, short


def site_eligibility(sites, clock, speed, valid):
    nights = (np.arange(WARMUP)%96)<24
    sample = np.where(valid[:,:WARMUP] & nights[None,:],speed[:,:WARMUP],np.nan)
    observations = np.isfinite(sample).sum(axis=1)
    dates = np.isfinite(sample.reshape(len(sites),7,96)).any(axis=2).sum(axis=1)
    reference = np.full(len(sites),np.nan)
    for i in np.flatnonzero(observations):
        reference[i] = np.nanquantile(sample[i], .85)
    good_ref = (observations>=48) & (dates>=4) & (reference>=40) & (reference<=150)
    count = valid[:,WARMUP:].sum(axis=1)
    coverage = count/(len(clock)-WARMUP)
    eligible = good_ref & (coverage>=.75)
    details = sites[["region","road","way","section","id","site","family"]].copy()
    details["reference_observations"]=observations
    details["reference_nights"]=dates
    details["reference_kmh"]=reference
    details["reference_eligible"]=good_ref
    details["month_valid_quarters"]=count
    details["month_coverage"]=coverage
    details["eligible"]=eligible
    return reference,eligible,details


def section_counts(region, sites, pairs, clock, eligible, valid, primary):
    rows=[]
    for section,g in sites.groupby("section"):
        idx=g.index[eligible[g.index]].to_numpy()
        chosen=set(idx)
        eligible_pairs=[(a,b) for a,b in pairs if a in chosen and b in chosen]
        active=valid[idx].sum(axis=0) if len(idx) else np.zeros(len(clock))
        pair_slots=np.zeros(len(clock),bool)
        for i,j in eligible_pairs:
            pair_slots |= valid[i] & valid[j]
        events=primary[primary.section==section]
        for week,start in enumerate(range(WARMUP,len(clock),7*96),1):
            stop=min(start+7*96,len(clock))
            ee=events[events.week==week]
            rows.append({"region":region,"road":g.road.iloc[0],"way":g.way.iloc[0],"section":section,
                         "week":week,"start_date":str(clock[start].date()),"last_date":str(clock[stop-1].date()),
                         "planned_sites":len(g),"eligible_sites":len(idx),"calendar_quarters":stop-start,
                         "two_reporting_quarters":int((active[start:stop]>=2).sum()),
                         "adjacent_pair_reporting_quarters":int(pair_slots[start:stop].sum()),
                         "local_only_components":int((ee.detectors==1).sum()),"corroborated_episodes":int((ee.detectors>=2).sum())})
    return pd.DataFrame(rows)


def process(region, cache):
    sites=pd.read_csv(HERE/"inventory.csv").query("region == @region").sort_values("id").reset_index(drop=True)
    arrays=np.load(cache/f"road_panel_{short(region)}.npz")
    assert np.array_equal(arrays["ids"],sites.id)
    speed,flow,quality=(arrays[k] for k in ["speed","flow","quality"])
    clock=calendar(region)
    valid=quality & np.isfinite(speed) & (speed>0) & (speed<=160) & (flow>0)
    reference,eligible,site_table=site_eligibility(sites,clock,speed,valid)
    q=pd.read_csv(cache/f"quality_{short(region)}.csv")
    site_table=site_table.merge(q,on=["region","id"],validate="one_to_one")
    pairs=neighbors(sites)
    scenarios=[("primary",.6,False),("relative_50",.5,False),("relative_70",.7,False),("include_reported_zero",.6,True)]
    sensitivity=[]
    for name,threshold,include_zero in scenarios:
        use=valid | (quality & (speed==0) & (flow>0)) if include_zero else valid
        events,trace=make_events(region,sites,speed,use,reference,eligible,threshold,pairs,clock,with_trace=name=="primary")
        count=events[events.detectors>=2]
        sensitivity.append({"region":region,"scenario":name,"local_runs":int(events.local_runs.sum()),
                            "all_components":len(events),"local_only_components":int((events.detectors==1).sum()),
                            "corroborated_episodes":len(count),"sections_with_episodes":count.section.nunique(),
                            "cross_section_episodes":int((count.sections_touched>1).sum())})
        if name=="primary":
            primary,run_trace=events,trace
    sections=section_counts(region,sites,pairs,clock,eligible,valid,primary)
    corr=primary[primary.detectors>=2]
    by_section=corr.section.value_counts()
    by_road=corr.road.value_counts()
    weekly=corr.groupby("week").size().reindex(range(1,6),fill_value=0).to_numpy()
    max_share=float(by_section.iloc[0]/len(corr)) if len(corr) else None
    support={"region":region,"month":MONTHS[region][:7],"mapped_sites":len(sites),"eligible_sites":int(eligible.sum()),
             "named_roads":sites.road.nunique(),"sampled_sections":sites.section.nunique(),
             "sections_with_an_eligible_site":sites[eligible].section.nunique(),
             "observed_site_quarters_all_mapped":int(valid[:,WARMUP:].sum()),
             "calendar_site_quarters_all_mapped":int(valid[:,WARMUP:].size),
             "adjacent_pair_observed_section_quarters":int(sections.adjacent_pair_reporting_quarters.sum()),
             "calendar_section_quarters":int(sections.calendar_quarters.sum()),
             "local_runs":int(primary.local_runs.sum()),"single_site_components":int((primary.detectors==1).sum()),
             "corroborated_episodes":len(corr),"sections_with_any":len(by_section),"sections_with_5":int((by_section>=5).sum()),
             "named_roads_with_any":len(by_road),"largest_named_road":str(by_road.index[0]) if len(corr) else None,
             "largest_road_share":float(by_road.iloc[0]/len(corr)) if len(corr) else None,
             "largest_section":str(by_section.index[0]) if len(corr) else None,"largest_section_share":max_share,
             "median_observed_span_minutes":float(corr.span_minutes.median()) if len(corr) else None,
             "cross_section_episodes":int((corr.sections_touched>1).sum()),
             "right_censored_episodes":int(corr.right_censored.sum()),"week_counts":weekly.tolist()}
    checks={"at_least_100_events":len(corr)>=100, "at_least_5_sections_with_5":int((by_section>=5).sum())>=5,
            "all_four_weeks_at_least_10":bool(np.all(weekly[:4]>=10)), "largest_section_at_most_40pct":max_share is not None and max_share<=.4}
    support.update(checks,meets_all=all(checks.values()))
    return site_table,sections,pd.DataFrame(sensitivity),primary,run_trace,support


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    results=[process(region,args.cache) for region in MONTHS]
    site,sections,sensitivity,events,trace,support=zip(*results)
    for name,collection in [("site_coverage",site),("section_week",sections),("sensitivity",sensitivity)]:
        pd.concat(collection,ignore_index=True).to_csv(HERE/f"{name}.csv",index=False)
    all_events=pd.concat(events,ignore_index=True).sort_values(["region","start_time","event_id"])
    all_trace=pd.concat(trace,ignore_index=True).sort_values(["region","event_id","start_time","id"])
    assert all_events.event_id.is_unique
    assert len(all_trace)==all_events.local_runs.sum()
    assert all_trace.groupby("event_id").id.nunique().sort_index().equals(all_events.set_index("event_id").detectors.sort_index())
    for name,frame in [("all_components",all_events),("site_run_trace",all_trace)]:
        frame.to_csv(HERE/f"{name}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (HERE/"regional_results.json").write_text(json.dumps(support,indent=2,allow_nan=False)+"\n")
    print(pd.DataFrame(support)[["region","eligible_sites","corroborated_episodes","sections_with_5","week_counts","meets_all"]].to_string(index=False))


if __name__=="__main__":
    main()
