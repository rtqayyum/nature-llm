"""Audit source coverage, coordinates and direction independently of labels."""
import json,gzip
import numpy as np
import pandas as pd
from acquire import ROOT
from collect_speed import PAIRS
from features import Route
def audit():
 axes={city:Route(a) for city,a in json.loads((ROOT/'axes.json').read_text()).items()}
 inventory={i['id']:i for i in json.loads((ROOT/'inventory.json').read_text())}
 rows=[]
 for site,ids in PAIRS.items():
  route=axes[site.split()[0]]
  for station in ids:
   s=inventory[station];km,dist=route.project([s['coord']]);i=np.clip(np.searchsorted(route.chain,km[0])-1,0,len(route.vec)-1)
   bearing=np.rad2deg(np.arctan2(*route.vec[i]))%360
   err=abs((s['heading']-bearing+180)%360-180)
   if err>=45:raise ValueError(f'Direction requires review for {station}')
   rows.append([site,station,*s['coord'],km[0],dist[0]*1000,s['heading'],bearing,err])
 pd.DataFrame(rows,columns=['section','station','lon','lat','axis_km','cross_track_m','direction1_bearing','axis_bearing','difference_deg']).to_csv(ROOT/'station_checks.csv',index=False)
 latest={}
 for path in sorted((ROOT/'weeks').glob('*.gz')):
  for f in json.load(gzip.open(path))['features']:
   p=f['properties'];k=p['situationId']
   if k not in latest or latest[k]['properties']['version']<p['version']:latest[k]=f
 fpath=ROOT/('all_versions.json.gz' if (ROOT/'all_versions.json.gz').exists() else 'recovered_versions.json.gz')
 histories=json.load(gzip.open(fpath));focus=json.loads((ROOT/'focus_ids.json').read_text());au=[]
 for k,last in latest.items():
  vv=histories.get(k) or [];versions=sorted(f['properties']['version'] for f in vv);num=last['properties']['version']
  au.append([k,num,len(versions),versions[0] if versions else None,versions[-1] if versions else None,k in focus])
 pd.DataFrame(au,columns=['situation','archive_listing_version','available_versions','earliest_version','last_version','regional_screen']).to_csv(ROOT/'archive_coverage.csv.gz',index=False)
if __name__=='__main__':audit()
