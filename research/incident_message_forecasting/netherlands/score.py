"""Score only matured prospectively observed incident situations and section slowdowns."""
from datetime import datetime
import csv,math,collections,gzip,json
from pathlib import Path
from network import ROOT
from extract import iso,ts

def write_table(root,name,fields,rows):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def analyze(allowed_groups=None,output=None):
 target=ROOT if output is None else output;target.mkdir(exist_ok=True,parents=True)
 def table(name,fields,rows):write_table(target,name,fields,rows)
 net=json.load(gzip.open(ROOT/'network.json.gz'));sec=net['sections']
 ledger=ROOT/'analysed_receipts.jsonl'
 if not ledger.exists():ledger=ROOT/'receipts.jsonl'
 rs=[json.loads(l) for l in ledger.read_text().splitlines() if l]
 seen=set();vers=set();messages=[];actions=[];polls=[];last=None;last_pub=None;first_time=None
 def load(r):return json.load(gzip.open(ROOT/'verified'/r['feed']/(r['sha256']+'.gz')))
 for r in sorted([r for r in rs if r['feed']=='messages' and r.get('sha256')],key=lambda z:z['received']):
  d=load(r);now=ts(r['received']);pub=ts(d['publication']) if d.get('publication') else now
  if last_pub is not None and pub<=last_pub:continue
  if first_time is None:first_time=now
  seen_this=set();new=0
  for b in sorted(d['rows'],key=lambda row:(row['group'],str(row['record']))):
   g=b['group'];key=(g,b['record'],b['version'])
   if key in vers:continue
   vers.add(key);cre=ts(b['created']) if b['created'] else 0;ver=ts(b['issued']) if b['issued'] else 0
   reason=('present at start' if last is None else 'existing situation' if g in seen else 'group duplicate' if g in seen_this else 'receipt gap' if now-last>180 or pub-last_pub>180 else 'later version' if str(b['version'])!='1' else 'older creation' if cre<last_pub-1 or ver>now or cre>now else 'inactive' if b['status']=='suspended' or (b['end'] and ts(b['end'])<=now) else 'unmatched' if not b['match'] else 'eligible')
   if reason=='eligible' and allowed_groups is not None and g not in allowed_groups:reason='road code not verified'
   row=dict(**b,received=now,received_utc=iso(now),source_hash=r['sha256'],reason=reason,section=(b['match'] or [None])[0])
   messages.append(row)
   if reason=='eligible':actions.append(row);seen_this.add(g);new+=1
  seen.update(d['situations']);polls.append((now,pub));last=now;last_pub=pub
 speeds={s:{} for s in sec};sources={}
 for r in sorted([r for r in rs if r['feed']=='time' and r.get('sha256')],key=lambda z:z['received']):
  for t,vals in load(r).items():
   m=int(t)
   for k,v in vals.items():
    if m not in speeds[k]:speeds[k][m]=v;sources[k,m]=r['sha256']
 ticks=[m for v in speeds.values() for m in v]
 if not ticks:raise ValueError('No valid section-time data')
 lo=min(ticks);hi=max(ticks);events={k:[] for k in sec};ert=[]
 for k,series in speeds.items():
  last_hit=-1e15
  for t in sorted(series):
   if t-last_hit<60:continue
   a=[series.get(i) for i in range(t-10,t+3)]
   if None in a or max(a[:10])<70 or max(a[10:])>50:continue
   # A long-running low episode must not be labelled again after a data gap.
   if a[9]<=50:continue
   events[k].append(t);last_hit=t
 def chain(k):
  keys=[k];u=sec[k]['up']
  if u:keys.append(u);u=sec[u]['up']
  if u:keys.append(u)
  return keys
 def coverage(t):
  # Need a successful, fresh publication bracketing both ends of the lead-time interval.
  left=t*60-2700;right=t*60
  before=[(a,b) for a,b in polls if a<=left];after=[(a,b) for a,b in polls if a>=right]
  if not before or not after:return False
  relevant=[t for t in polls if before[-1][0]<=t[0]<=after[0][0]]
  return all(max(b[0]-a[0],b[1]-a[1])<=180 for a,b in zip(relevant,relevant[1:]))
 for s,evs in events.items():
  for t in evs:
   matches=[a for a in actions if 900<=t*60-a['received']<=2700 and s in chain(a['section'])]
   ert.append(dict(section=s,road=sec[s]['road'],onset=iso(t*60),full_lookback=coverage(t),reachable=bool(matches),groups='|'.join(a['group'] for a in matches)))
 warns=[];traces=[];decisions=[]
 for a in actions:
  # The pre-issue and landmark readings are outcome-only diagnostics.
  t=a['received'];nearest=int(t//60)
  for rank,k in enumerate(chain(a['section'])):
   vals={};series=speeds[k]
   left=math.ceil((t+900)/60);right=math.floor((t+2700)/60)
   hits=[m for m in events[k] if left<=m<=right]
   outcome=('pending' if hi<right+2 else 'hit' if hits else 'false' if all(m in series for m in range(left-10,right+3)) else 'unverified')
   decisions.append(dict(group=a['group'],record=a['record'],version=a['version'],kind=a['kind'],subtype=a['subtype'],origin=a['origin'],tmc=a['tmc'],created=a['created'],issue=a['received_utc'],road=sec[k]['road'],side=sec[k]['side'],section=k,rank=rank,distance_m=a['match'][1],bearing_difference_deg=a['match'][2],length_m=sec[k]['length'],outcome=outcome,onset=iso(hits[0]*60) if hits else ''))
   for offset in [-10,-5,-1,0,15,30,45]:
    m=math.floor((t+offset*60)/60) if offset<=0 else math.ceil((t+offset*60)/60)
    vals['speed_'+str(offset)]=series.get(m)
    vals['source_'+str(offset)]=sources.get((k,m))
   traces.append(dict(group=a['group'],version=a['version'],source_hash=a['source_hash'],kind=a['kind'],tmc=a['tmc'],issue=a['received_utc'],section=k,rank=rank,length_m=sec[k]['length'],**vals))
 for policy in ['official footprint','official plus first upstream']:
  last_warn={};credited=set()
  for a in actions:
   t=a['received']
   for k in chain(a['section'])[:1 if policy=='official footprint' else 2]:
    if t-last_warn.get(k,-1e15)<3600:continue
    last_warn[k]=t;start=math.ceil((t+900)/60);end=math.floor((t+2700)/60)
    hits=[m for m in events[k] if start<=m<=end and (k,m) not in credited]
    mature=hi>=end+2
    result='pending' if not mature else ('hit' if hits else 'false' if all(m in speeds[k] for m in range(start-10,end+3)) else 'unverified')
    if result=='hit':credited.add((k,hits[0]))
    warns.append(dict(policy=policy,group=a['group'],section=k,road=sec[k]['road'],issue=iso(t),outcome=result,event=iso(hits[0]*60) if result=='hit' else ''))
 # Compare one warning each on the same issues, with a common eligibility/cooldown decision.
 matched=[];last_direct={};last_up={}
 by_rank={(r['group'],r['rank']):r for r in decisions}
 for a in actions:
  pair=[by_rank.get((a['group'],i)) for i in (0,1)]
  if any(r is None for r in pair):continue
  direct,up=pair;t=a['received']
  if t-last_direct.get(direct['section'],-1e15)<3600 or t-last_up.get(up['section'],-1e15)<3600:continue
  last_direct[direct['section']]=t;last_up[up['section']]=t
  for policy,r in zip(['official','upstream'],pair):matched.append(dict(policy=policy,**r))
 table('matched_workload.csv',['policy','group','issue','road','section','outcome','onset'],matched)
 outcomes=['pending','unverified','hit','false']
 summary=dict(roads=dict(collections.Counter(s['road'] for s in sec.values())),links=len(net['links']),first_message_receipt=iso(polls[0][0]),last_message_receipt=iso(polls[-1][0]),distinct_message_publications=len(polls),first_outcome_minute=iso(lo*60),last_outcome_minute=iso(hi*60),possible_section_minutes=(hi-lo+1)*len(sec),valid_section_minutes=len(ticks),distinct_incident_versions=len(messages),new_eligible_situations=len(actions),new_eligible_by_road=dict(collections.Counter(sec[a['section']]['road'] for a in actions)),tmc_confirmed=sum(a['tmc']=='true' for a in actions),observed_onsets=len(ert),onsets_with_full_lookback=sum(e['full_lookback'] for e in ert),reachable_observed=sum(e['reachable'] for e in ert),reachable_full=sum(e['reachable'] and e['full_lookback'] for e in ert),burden={p:{o:sum(r['policy']==p and r['outcome']==o for r in warns) for o in outcomes} for p in ['official footprint','official plus first upstream']})
 summary['matched_workload']={policy:{o:sum(r['policy']==policy and r['outcome']==o for r in matched) for o in outcomes} for policy in ['official','upstream']}
 summary['distinct_positive_situations']=len({r['group'] for r in decisions if r['outcome']=='hit'})
 summary['mature_distinct_situations']=len({r['group'] for r in decisions if r['outcome']!='pending'})
 table('decisions.csv',['group','record','version','kind','subtype','origin','tmc','created','issue','road','side','section','rank','distance_m','bearing_difference_deg','length_m','outcome','onset'],decisions)
 table('incident_versions.csv',['group','record','version','kind','subtype','origin','tmc','created','issued','received_utc','section','reason','source_hash'],messages)
 table('onsets.csv',['section','road','onset','full_lookback','reachable','groups'],ert)
 table('warnings.csv',['policy','group','section','road','issue','outcome','event'],warns)
 tracefields=['group','version','source_hash','kind','tmc','issue','section','rank','length_m']+[x+str(i) for i in [-10,-5,-1,0,15,30,45] for x in ['speed_','source_']]
 table('traces.csv',tracefields,traces)
 with gzip.open(target/'section_minutes.csv.gz','wt',newline='') as f:
  w=csv.writer(f);w.writerow(['section','minute_utc','speed_kmh','source_sha256'])
  for k,s in speeds.items():
   for m,v in sorted(s.items()):w.writerow([k,iso(m*60),v,sources[k,m]])
 (target/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary))
if __name__=='__main__':analyze()
