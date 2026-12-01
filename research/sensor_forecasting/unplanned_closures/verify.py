"""Check deposited decisions against raw-source fingerprints and an independent outcome calculation."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from archive import HERE,sha
from capture import extract


def independent_states(study):
    d=pd.read_csv(study/"matched_windows.csv.gz")
    for r in d.to_dict("records"):
        refs=[r["reference_"+x] for x in "ab"]
        speeds=np.asarray([[r[f"speed_{s}_{k:+d}"] for k in range(-1,6)] for s in "ab"])
        if not np.isfinite(refs).all() or not np.isfinite(speeds).all():
            state="unverified"
        else:
            low=speeds<=.6*np.asarray(refs)[:,None]+1e-9
            if low[:,1].all():
                state="already_slow"
            else:
                earliest=[]
                for line in low:
                    earliest.append({j+1 for j in range(4) if line[j:j+4].tolist()==[False,False,True,True]})
                witnesses=[min(a,b) for a in earliest[0] for b in earliest[1] if abs(a-b)<=1 and min(a,b)<=3]
                state="new_onset" if witnesses else "neither"
                if witnesses:
                    assert 15*min(witnesses)==r["onset_lead_minutes"]
        assert state==r["state"]
    return len(d)


def verify(cache,offline):
    counts={}
    raw_tables=[("archive_date","search_receipts.csv","queries",lambda r:r.road+"_"+r.query_day+".html.gz"),
                ("archive_id","record_version_checks.csv","by_id",lambda r:r.id+".html.gz"),
                ("april_candidates","coverage/april_receipts.csv","april_coverage",lambda r:str(r.id)+".json.gz")]
    for label,table,folder,name in raw_tables:
        rows=pd.read_csv(HERE/table)
        for r in rows.itertuples():
            assert sha(gzip.decompress((cache/folder/name(r)).read_bytes()))==r.sha256
        counts[label]=len(rows)
    both=pd.concat([pd.read_csv(p/"detector_receipts.csv") for p in (HERE,HERE/"coverage")])
    assert both.groupby("id").sha256.nunique().max()==1
    for r in both.drop_duplicates("id").itertuples():
        assert sha(gzip.decompress((cache/"s5_webtris"/f"{r.id}.json.gz").read_bytes()))==r.sha256
    counts["distinct_evaluation_site_reports"]=both.id.nunique()
    probes=pd.read_csv(HERE/"source_overlap_probes.csv")
    for r in probes.itertuples():
        folder="sentinel_"+pd.Timestamp(r.anchor_day).strftime("%d%m%Y")
        assert sha(gzip.decompress((cache/folder/f"{r.id}.json.gz").read_bytes()))==r.sha256
    counts["availability_queries"]=len(probes)
    live=pd.read_csv(HERE/"live_receipts.csv")
    for r in live.itertuples():
        b=gzip.decompress((cache/"live"/"objects"/(r.sha256+".xml.gz")).read_bytes())
        assert sha(b)==r.sha256 and len(extract(b,"rss")[1])==r.items
    counts["rss_receipts"]=len(live)
    ex=pd.read_csv(HERE/"timeline_example.csv")
    assert ex.sha256.nunique()==1 and sha((cache/"clock_example.html").read_bytes())==ex.sha256.iloc[0]
    counts["dated_timeline"]=1
    scored={p.name:independent_states(p) for p in [HERE,HERE/"coverage"]}
    match={}
    for rel in ("timing_summary.csv","matched_windows.csv.gz","coverage/timing_summary.csv","coverage/matched_windows.csv.gz",
                "figure_index.csv","S5_closure_timing.pdf"):
        want=sha((HERE/rel).read_bytes())
        assert sha((offline/rel).read_bytes())==want,rel
        match[rel]=want
    report={"source_fingerprints_verified":counts,"outcome_rows_independently_verified":scored,
            "offline_byte_identical":match,"registered_source_gate_passed":False,
            "external_forecasts_issued":False,"official_authenticated_feed_tested":False}
    (HERE/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(counts,scored,len(match))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path);p.add_argument("offline",type=Path)
    a=p.parse_args()
    verify(a.cache,a.offline)
