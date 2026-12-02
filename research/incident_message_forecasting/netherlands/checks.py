"""Verify source/label isolation, event timing and common workload against the scored tables."""
import csv,json,gzip
from collections import defaultdict
from datetime import datetime
from network import ROOT
from extract import ts
def verify(root=ROOT):
 def rows(name):return list(csv.DictReader((root/name).open()))
 s=json.loads((root/'summary.json').read_text());n=json.load(gzip.open(root/'network.json.gz'));audit=rows('incident_versions.csv');actions=rows('decisions.csv');tr=rows('traces.csv');matched=rows('matched_workload.csv');w=rows('warnings.csv');ev=rows('onsets.csv')
 assert all(4000<=v['length']<=6000 for v in n['sections'].values())
 assert all(n['sections'][g['up']]['down']==k for k,g in n['sections'].items() if g['up'])
 elig={r['group']:r for r in audit if r['reason']=='eligible'}
 assert len(elig)==s['new_eligible_situations']
 for r in actions:
  assert r['group'] in elig and ts(r['issue'])>=ts(elig[r['group']]['issued'])
  if r['outcome']=='hit':assert 900<=ts(r['onset'])-ts(r['issue'])<=2700
 for r in tr:
  if r['rank']=='0':assert elig[r['group']]['section']==r['section']
 a={r['group'] for r in matched if r['policy']=='official'};b={r['group'] for r in matched if r['policy']=='upstream'};assert a==b
 last={};credited=set()
 for r in w:
  k=(r['policy'],r['section']);t=ts(r['issue']);assert t-last.get(k,-1e18)>=3600;last[k]=t
  if r['outcome']=='hit':
   id=k+(r['event'],);assert id not in credited;credited.add(id)
 assert s['reachable_full']<=s['onsets_with_full_lookback']<=len(ev)
 print('Verified directed geometry, receipt-time ordering, 15–45 minute hit windows, cooldown, paired workload and denominator counts.')
if __name__=='__main__':verify()
