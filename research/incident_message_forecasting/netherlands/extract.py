"""Extract direction-checked incident positions and independent travel-time observations."""
import json,gzip,math,hashlib
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from lxml import etree as E
from network import ROOT,xy,records
def ts(s):return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
def iso(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
def tag(n,k):return n.findtext('.//{*}'+k)
class Index:
 def __init__(self,network):
  a=[];b=[];sections=[];keys=[];samples=[]
  for sec,r in network['sections'].items():
   for ident in r['links']:
    v=xy(network['links'][ident]['coords'])
    for start,end in zip(v[:-1],v[1:]):
     length=np.linalg.norm(end-start)
     if length<1:continue
     for f in np.linspace(0,1,max(2,math.ceil(length/35)+1)):
      samples.append(start+f*(end-start));keys.append(len(a))
     a.append(start);b.append(end);sections.append(sec)
  self.tree=cKDTree(samples);self.samples=np.array(keys);self.a=np.array(a);self.v=np.array(b)-self.a;self.sec=np.array(sections)
 def match(self,lat,lon,bearing):
  pt=xy([[lat,lon]])[0];ix=np.unique(self.samples[self.tree.query_ball_point(pt,85)])
  if len(ix)==0:return None
  a=self.a[ix];v=self.v[ix];f=np.clip(np.sum((pt-a)*v,axis=1)/np.sum(v*v,axis=1),0,1)
  d=np.linalg.norm(pt-a-f[:,None]*v,axis=1);deg=np.degrees(np.arctan2(v[:,0],v[:,1]))%360
  diff=np.abs((deg-bearing+180)%360-180);best={}
  for j in np.argsort(d):
   if d[j]<=60 and diff[j]<=40:best.setdefault(self.sec[ix[j]],(d[j],diff[j]))
  select=list(best)
  if not select:return None
  if len(select)>1 and best[select[1]][0]<best[select[0]][0]+12:return None
  return [str(select[0]),*[round(float(x),2) for x in best[select[0]]]]
def messages(path,index):
 rows=[];all_ids=set()
 for situation in records(path,'situation'):
  group=situation.get('id');all_ids.add(group)
  for n in situation.findall('{*}situationRecord'):
   typ=n.get('{http://www.w3.org/2001/XMLSchema-instance}type','').split(':')[-1]
   if typ not in ('Accident','VehicleObstruction'):continue
   row=dict(group=group,record=n.get('id'),version=n.get('version'),kind=typ,created=tag(n,'situationRecordCreationTime'),issued=tag(n,'situationRecordVersionTime'),tmc=tag(n,'knownByTmc'),origin=group.split('_')[0],status=tag(n,'validityStatus'),end=tag(n,'overallEndTime'),subtype=tag(n,'vehicleObstructionType') or tag(n,'accidentType'))
   row['match']=None
   alert=n.find('.//{*}alertCPoint')
   if alert is not None:
    row.update(location_code=tag(alert,'specificLocation'),table_number=tag(alert,'alertCLocationTableNumber'),table_version=tag(alert,'alertCLocationTableVersion'),alert_direction=tag(alert,'alertCDirectionCoded'))
   point=n.find('.//{*}pointByCoordinates')
   if point is not None:
    try:
     row['lat'],row['lon'],row['bearing']=[float(tag(point,k)) for k in ['latitude','longitude','bearing']]
     if (not n.findall('.//{*}carriageway') or any((c.text or '').strip()=='mainCarriageway' for c in n.findall('.//{*}carriageway'))):row['match']=index.match(row['lat'],row['lon'],row['bearing'])
    except (TypeError,ValueError):pass
   rows.append(row)
 with gzip.open(path) as f:
  pub=next(E.iterparse(f,events=['end'],tag='{*}publicationTime'))[1].text
 return dict(rows=rows,situations=sorted(all_ids),publication=pub)
def travel(path,net):
 vals=defaultdict(dict);wanted=net['links']
 for n in records(path,'siteMeasurements'):
  ref=n.find('{*}measurementSiteReference')
  if ref is None:continue
  id=ref.get('id')
  if id not in wanted or ref.get('version')!=wanted[id]['v2_version']:continue
  time=tag(n,'measurementTimeDefault');basic=n.find('.//{*}basicData')
  if not time or basic is None:continue
  val=basic.find('{*}travelTime')
  if val is None or val.get('numberOfIncompleteInputs','0')!='0' or val.get('dataError','false')=='true':continue
  try:d=float(tag(val,'duration'))
  except (TypeError,ValueError):continue
  if not np.isfinite(d) or not 1<=wanted[id]['length']*3.6/max(d,.01)<=180:continue
  vals[int(ts(time)//60)][id]=d
 rows={}
 for t,m in vals.items():
  out={}
  for s,r in net['sections'].items():
   ids=[i for i in r['links'] if i in m];length=sum(wanted[i]['length'] for i in ids)
   if length>=r['length']*.9:out[s]=round(3.6*length/sum(m[i] for i in ids),3)
  rows[str(t)]=out
 return rows
def extract():
 net=json.load(gzip.open(ROOT/'network.json.gz'));idx=Index(net)
 receipts=[json.loads(l) for l in (ROOT/'receipts.jsonl').read_text().splitlines() if l]
 for r in receipts:
  feed=r['feed'];h=r.get('sha256')
  if not h or feed not in ('messages','time'):continue
  cache=ROOT/'verified'/feed/(h+'.gz')
  if cache.exists():continue
  path=ROOT/'raw'/feed/(h+'.gz')
  if hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError('Snapshot checksum mismatch')
  data=messages(path,idx) if feed=='messages' else travel(path,net)
  cache.parent.mkdir(exist_ok=True,parents=True);tmp=cache.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));tmp.replace(cache)
 frozen=ROOT/'analysed_receipts.tmp'
 frozen.write_text(''.join(json.dumps(r)+'\n' for r in receipts));frozen.replace(ROOT/'analysed_receipts.jsonl')
if __name__=='__main__':extract()
