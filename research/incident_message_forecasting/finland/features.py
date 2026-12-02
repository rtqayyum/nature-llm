"""Convert immutable public versions to mappings and time-limited prediction opportunities."""
from acquire import ROOT
from collect_speed import PAIRS
import json,gzip,re,math
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

class Route:
 def __init__(self,coords):
  a=np.array(coords)[:,:2]
  self.scale=np.array([111.2*np.cos(np.deg2rad(a[:,1].mean())),111.2])
  self.xy=a*self.scale; self.vec=np.diff(self.xy,axis=0);self.length=np.linalg.norm(self.vec,axis=1)
  self.chain=np.r_[0,np.cumsum(self.length)];self.tree=cKDTree(self.xy)
 def project(self,co):
  points=np.asarray(co)[:,:2]*self.scale
  _,idx=self.tree.query(points)
  ix=np.clip(idx[:,None]+np.array([-1,0]),0,len(self.length)-1)
  a=self.xy[ix];v=self.vec[ix]
  frac=np.clip(np.sum((points[:,None]-a)*v,axis=2)/np.maximum(self.length[ix]**2,1e-12),0,1)
  ds=np.linalg.norm(points[:,None]-a-frac[:,:,None]*v,axis=2)
  row=np.arange(len(points));which=np.argmin(ds,axis=1)
  return self.chain[ix[row,which]]+frac[row,which]*self.length[ix[row,which]],ds[row,which]

def read_gz(p):return json.loads(gzip.decompress(p.read_bytes()))
def build():
 axes={c:Route(a) for c,a in json.loads((ROOT/'axes.json').read_text()).items()}
 inv={r['id']:r for r in json.loads((ROOT/'inventory.json').read_text())}
 sections=[]
 for name,ids in PAIRS.items():
  city=name.split()[0];route=axes[city]
  s,ds=route.project([inv[i]['coord'] for i in ids])
  assert max(ds)<.15 and np.ptp(s)<=5, (name,s,ds)
  start=np.clip(s.mean()-2.5,0,route.chain[-1]-5)
  for direction in (1,2):
   sections.append(dict(site=name,city=city,direction=direction,start=float(start),end=float(start+5),road=inv[ids[0]]['road'],station_a=ids[0],station_b=ids[1]))
 sec=pd.DataFrame(sections);sec.to_csv(ROOT/'sections.csv',index=False)
 ref={}
 for v,file in [('1.11.44','tmc2.gz'),('1.11.45','tmc45.gz')]:
  if (ROOT/'ref'/file).exists():ref[v]={x['id']:x for x in read_gz(ROOT/'ref'/file)['features']}
 def point(rec):
  geom=(rec or {}).get('geometry') or {}
  return geom.get('coordinates') if geom.get('type')=='Point' else None
 versions=read_gz(ROOT/('all_versions.json.gz' if (ROOT/'all_versions.json.gz').exists() else 'recovered_versions.json.gz'))
 rows=[];log=[]
 for id,versions_list in versions.items():
  if not versions_list:continue
  versions_list=sorted(versions_list,key=lambda v:(v['properties']['versionTime'],v['properties']['version']))
  for idx,f in enumerate(versions_list):
   p=f['properties'];a=next((a for a in p['announcements'] if a['language'].lower()=='fi'),{})
   loc=a.get('locationDetails',{}).get('roadAddressLocation',{})
   primary=loc.get('primaryPoint',{}); road=primary.get('roadAddress',{}).get('road')
   if road not in [1,3]:continue
   geom=f.get('geometry') or {}; typ=geom.get('type');co=geom.get('coordinates')
   if typ not in ['Point','LineString','MultiLineString'] or not co:continue
   co=[co] if typ=='Point' else (co if typ=='LineString' else [v for line in co for v in line])
   text=' '.join([a.get('title',''),a.get('comment','') or '',a.get('location',{}).get('description','')]+[x.get('name','') for x in a.get('features',[])])
   kind=p.get('trafficAnnouncementType','') or ''
   release=max(pd.Timestamp(p['releaseTime']),pd.Timestamp(p['versionTime']))
   expiry=release+pd.Timedelta(hours=2)
   if idx+1<len(versions_list):
    nex=versions_list[idx+1]['properties'];expiry=min(expiry,max(pd.Timestamp(nex['releaseTime']),pd.Timestamp(nex['versionTime'])))
   dur=a.get('timeAndDuration',{})
   if dur.get('endTime'):expiry=min(expiry,pd.Timestamp(dur['endTime']))
   if re.search(r'kunnossapito- ja hoitotyö|urheilutapahtuma|ennalta suunniteltu|tietyö',text,re.I):continue
   if expiry<=release or re.search(r'tilanne ohi|liikenne palautunut normaaliksi|häiriö on päättynyt',text,re.I):continue
   book=ref.get(a.get('location',{}).get('locationTableVersion'),{})
   pc=book.get(primary.get('alertCLocation',{}).get('locationCode'),{})
   pco=point(pc);nextco=point(book.get(pc.get('properties',{}).get('posOffset'),{}))
   for city,route in axes.items():
    local=sec[(sec.city==city)&(sec.road==road)]
    if local.empty:continue
    chains,offsets=route.project(co);ok=offsets<.5
    if not ok.any():continue
    lo,hi=chains[ok].min(),chains[ok].max()
    d=loc.get('direction','unknown').lower()
    directions=(1,2)
    if d in ['pos','neg'] and pco and nextco:
     pair,dist=route.project([pco,nextco])
     if max(dist)<.55 and abs(pair[1]-pair[0])>.05:
      inc=(pair[1]>pair[0])==(d=='pos');directions=(1,) if inc else (2,)
    for section in local.itertuples():
     if section.direction not in directions:continue
     direct=lo<=section.end and hi>=section.start
     gap=max(0,lo-section.end) if section.direction==1 else max(0,section.start-hi)
     upstream=(lo>section.end if section.direction==1 else hi<section.start)
     if not direct and not (upstream and gap<=15):continue
     rows.append(dict(group=id,version=p['version'],city=city,section=section.site,direction=section.direction,start=release,end=expiry,
                      official=int(direct),gap=round(gap,4),extent=round(hi-lo,3),ambiguous=int(len(directions)>1),kind=kind,text=text))
 out=pd.DataFrame(rows);out.to_csv(ROOT/'mapped.csv.gz',index=False)
 print('mapped version/section pairs',len(out),'unique groups',out.group.nunique(),out.groupby('city').group.nunique().to_dict())
if __name__=='__main__':build()
