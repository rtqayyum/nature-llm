"""Receipt-time warning lifecycle with common workload and prospective withdrawal accounting."""
import csv
import gzip
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from sources import stamp
from traffic import observed, rows, starts


def legacy(archive):
    with zipfile.ZipFile(archive) as z:
        net=json.loads(gzip.decompress(z.read("network.json.gz")))["sections"]
        speed=defaultdict(dict)
        for r in csv.DictReader(io.StringIO(gzip.decompress(z.read("section_minutes.csv.gz")).decode())):
            speed[r["section"]][int(stamp(r["minute_utc"])//60)]=float(r["speed_kmh"])
        valid={r["group"]:r["record"] for r in csv.DictReader(io.StringIO(z.read("incident_versions.csv").decode())) if r["reason"]=="eligible"}
        last=0;feed=[]
        for line in sorted([json.loads(v) for v in z.read("receipts.jsonl").splitlines()],key=lambda r:r.get("received","")):
            if line["feed"]!="messages" or not line.get("sha256"):continue
            m=json.loads(gzip.decompress(z.read("verified/messages/"+line["sha256"]+".gz")))
            pub=stamp(m["publication"])
            if pub<=last:continue
            for r in m["rows"]:r["edge"]=(r.get("match") or [None])[0]
            feed.append((stamp(line["received"]),pub,set(m["situations"]),m["rows"]));last=pub
    return feed,valid,{k:s["up"] for k,s in net.items()},speed


def prospective(folder):
    series,msg=observed(folder)
    sites=json.loads((folder/"stations.json").read_text());edges=json.loads((folder/"roads.json").read_text())
    incoming=defaultdict(list)
    for k,e in edges.items():
        if e["class"]=="HR":incoming[e["end"]].append(k)
    up={k:(incoming[s["start"]][0] if len(incoming[s["start"]])==1 else None) for k,s in edges.items()}
    speed=defaultdict(dict)
    for t,data in series.items():
        grouped=defaultdict(list)
        for i,(_,v) in data.items():
            if v is not None:grouped[sites[i]["edge"]].append(v)
        from statistics import median
        for k,vs in grouped.items():speed[k][t]=median(vs)
    seen=set();last=None;valid={};feed=[]
    for m in msg:
        t=stamp(m["received"]);pub=stamp(m["publication"]);present=set(m["data"]["situations"])
        allrows=m["data"]["rows"]
        for r in allrows:
            if r["official"]!=r["road"]:
                r["edge"]=None
                continue
            if (last and t-last[0]<=180 and pub-last[1]<=180 and r["group"] not in seen and r["version"]=="1"
                and r["created"] and last[1]-1<=stamp(r["created"])<=t and r["issued"] and stamp(r["issued"])<=t
                and r["status"]!="suspended" and (not r["end"] or stamp(r["end"])>t)):
                valid.setdefault(r["group"],r["record"])
        seen.update(present);feed.append((t,pub,present,allrows));last=(t,pub)
    return feed,valid,up,speed


def replay(feed,eligible,up,speeds,mode):
    warnings=[]; cooldown={}; active={}; absent=Counter(); versions=defaultdict(set); last=None; audit=Counter()
    def close(g,t,cause):
        old=active.pop(g,None)
        if old:
            for w in old:
                if t<w["stop"]:
                    w.update(stop=t,reason=cause);audit[cause]+=1
    for t,pub,present,records in feed:
        if last and (t-last[0]>180 or pub-last[1]>180):
            # A gap is not evidence of clearance; stop issuing for old situations across that gap.
            absent.clear()
            for g in present:
                if g in eligible: versions[g].add("gap")
        last=(t,pub)
        if mode!="issue_only":
            for group in list(active):
                if group in present:absent.pop(group,None)
                else:
                    absent[group]+=1
                    if absent[group]>=2:close(group,t,"absent_twice")
        for r in sorted(records,key=lambda v:(v["group"],v["record"],int(v["version"] or 0))):
            g=r["group"]
            if eligible.get(g)!=r["record"] or "gap" in versions[g] or r["version"] in versions[g]:continue
            if not versions[g] and str(r["version"])!="1":continue
            first=not versions[g];versions[g].add(r["version"])
            if first: audit["new"]+=1
            else:audit["revisions"]+=1
            if mode=="issue_only" and not first:continue
            if r.get("status")=="suspended" or (r.get("end") and stamp(r["end"])<=t):
                if mode!="issue_only":close(g,t,"withdrawn")
                continue
            if mode=="wait_for_revision" and first:continue
            if mode=="adaptive_three_arm" and first and r["kind"]!="Accident":continue
            k=r.get("edge")
            if not k or not up.get(k):continue
            targets=(("named",k),("upstream",up[k]))
            if mode=="adaptive_three_arm":
                selected=up[k] if not first and r["kind"]=="Accident" else k
                targets=targets+(("adaptive",selected),)
            old=active.get(g)
            if old and all(w["section"]==s for w,(_,s) in zip(old,targets)) and old[0]["stop"]>t:
                if mode!="issue_only":
                    for w in old:
                        default=w["issue"]+2700
                        deadline=stamp(r["end"]) if r.get("end") else default
                        w.update(stop=min(default,deadline),reason="stated_end" if deadline<default else "expired")
                continue
            if any(t-cooldown.get((arm,s),-1e15)<3600 for arm,s in targets): continue
            if old:close(g,t,"replaced")
            pair=[]
            for arm,s in targets:
                w=dict(group=g,version=r["version"],arm=arm,issue=t,section=s,stop=t+2700,reason="expired")
                if mode!="issue_only" and r.get("end") and stamp(r["end"])<w["stop"]:
                    w.update(stop=stamp(r["end"]),reason="stated_end")
                cooldown[(arm,s)]=t;warnings.append(w);pair.append(w)
            active[g]=pair
    end=max((max(v) for v in speeds.values() if v),default=0)
    events={k:starts(v) for k,v in speeds.items()};used=set()
    for w in warnings:
        s=w["section"];t=w["issue"];a=math.ceil(t/60+15);b=math.floor(t/60+45)
        readings=speeds.get(s,{})
        hits=[m for m in events.get(s,[]) if a<=m<=b and m*60<=w["stop"] and (w["arm"],s,m) not in used]
        if end<b+2:outcome="pending"
        elif hits:
            outcome="hit";used.add((w["arm"],s,hits[0]))
        elif all(m in readings for m in range(a-10,b+3)):outcome="false"
        else:outcome="unverified"
        w.update(outcome=outcome,onset=hits[0] if hits and outcome=="hit" else "")
    return warnings,audit


def analyze(data,out):
    feed,valid,up,speed=data;total=[]; ledger=[]; audits={}
    for mode in ("issue_only","update_or_withdraw","wait_for_revision","adaptive_three_arm"):
        ws,stats=replay(feed,valid,up,speed,mode);audits[mode]=dict(stats)
        arms=("named","upstream","adaptive") if mode=="adaptive_three_arm" else ("named","upstream")
        for arm in arms:
            chosen=[w for w in ws if w["arm"]==arm];c=Counter(w["outcome"] for w in chosen)
            total.append(dict(policy=mode,arm=arm,warnings=len(chosen),**{k:c[k] for k in ["hit","false","unverified","pending"]},
                              verified_false_per_hit=(c["false"]/c["hit"] if c["hit"] else None),
                              unverified_share=(c["unverified"]/len(chosen) if chosen else None)))
        assert len({c["warnings"] for c in total[-len(arms):]})==1
        ledger.extend(dict(policy=mode,**w) for w in ws)
    out.mkdir(exist_ok=True,parents=True);rows(out/"warning_counts.csv",total);rows(out/"actions.csv",ledger)
    (out/"lifecycle_counts.json").write_text(json.dumps(audits,indent=2))
    return total


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();data=prospective(a.input) if a.input.is_dir() else legacy(a.input)
    for rec in analyze(data,a.output):print(rec)
