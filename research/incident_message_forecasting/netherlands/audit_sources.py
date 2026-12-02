"""Describe provider attribution and flag close space/time echoes of earlier messages."""
import csv,collections,gzip,json,math
from network import ROOT
from extract import ts
def audit(root=ROOT):
 rows=list(csv.DictReader((root/'incident_versions.csv').open()));eligible=[r for r in rows if r['reason']=='eligible']
 metas={}
 for file in sorted((root/'verified/messages').glob('*.gz')):
  for r in json.load(gzip.open(file))['rows']:
   if r.get('match'):metas[(r['record'],r['version'])]=r
 flags=[];history=collections.defaultdict(list)
 for rec in eligible:
  r=metas[rec['record'],rec['version']];t=ts(rec['received_utc'])
  key=(r['match'][0],r['kind']);possible=[]
  for old,at in history[key]:
   if not 0<t-at<=1800:continue
   bearing=abs((r['bearing']-old['bearing']+180)%360-180)
   distance=math.hypot((r['lat']-old['lat'])*111250,(r['lon']-old['lon'])*68150)
   if distance<=300 and bearing<=30:possible.append((round(distance,1),old['group']))
  flags.append(dict(group=r['group'],origin=r['origin'],kind=r['kind'],tmc=r['tmc'],section=key[0],possible_repeat_of=min(possible)[1] if possible else ''))
  history[key].append((r,t))
 with (root/'source_audit.csv').open('w',newline='') as f:
  fields=['group','origin','kind','tmc','section','possible_repeat_of'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flags)
 return flags
if __name__=='__main__':audit()
