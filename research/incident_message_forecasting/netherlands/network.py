"""Group sequential, directed mainline travel-time links into 4–6 km sections."""
from pathlib import Path
import re,json,gzip,math,sys
from lxml import etree as E
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent
def xy(points):
 a=np.asarray(points);return np.column_stack((a[:,1]*68150,a[:,0]*111250))
def records(path,tag):
 with gzip.open(path) as f:
  for _,n in E.iterparse(f,events=['end'],tag='{*}'+tag,huge_tree=True):
   yield n;n.clear()
   while n.getprevious() is not None:del n.getparent()[0]
def build(file):
 links={}
 for n in records(file,'measurementSite'):
  id=n.get('id','');m=re.fullmatch(r'RWS01_MONIBAS_(001|002|004|012)(\d)hr([lr])(\d{4})ra0',id)
  if not m or n.findtext('.//{*}measurementEquipmentTypeUsed//{*}value')!='lus':continue
  geometries=n.findall('.//{*}posList')
  if len(geometries)!=1:continue
  co=np.fromstring(geometries[0].text,sep=' ').reshape(-1,2)
  length=float(n.findtext('.//{*}lengthAffected',0));v=np.diff(xy(co),axis=0);geom=np.linalg.norm(v,axis=1).sum()
  if not 80<=length<=3500 or not .72<geom/length<1.28:continue
  links[id]=dict(id=id,road='A'+str(int(m[1])),side=m[3],length=length,coords=co.tolist(),version=n.get('version'))
 groups={}
 for l in links.values():groups.setdefault((l['road'],l['side']),[]).append(l)
 sections={};all_next={}
 for (road,side),group in sorted(groups.items()):
  group.sort(key=lambda l:l['id']);starts=xy([l['coords'][0] for l in group]); ends=xy([l['coords'][-1] for l in group])
  edges=[];tree=cKDTree(starts)
  for i,l in enumerate(group):
   tail=xy(l['coords']);u=tail[-1]-tail[max(0,len(tail)-3)]
   for j in tree.query_ball_point(ends[i],65):
    if i==j:continue
    head=xy(group[j]['coords']);v=head[min(2,len(head)-1)]-head[0]
    if u@v/max(1,np.linalg.norm(u)*np.linalg.norm(v))<.55:continue
    edges.append((np.linalg.norm(ends[i]-starts[j]),l['id'],group[j]['id']))
  nxt={};prev={}
  for dist,a,b in sorted(edges):
   if a not in nxt and b not in prev:nxt[a]=b;prev[b]=a
  all_next.update(nxt);used=set()
  for start in [l['id'] for l in group if l['id'] not in prev]+[l['id'] for l in group]:
   if start in used:continue
   chain=[];p=start
   while p and p not in used:
    used.add(p);chain.append(p);p=nxt.get(p)
   pieces=[];length=0
   def close():
    if 4000<=length<=6000:
     key=road+'-'+side+'-'+pieces[0].split('_')[-1];sections[key]=dict(road=road,side=side,length=length,links=pieces.copy())
   for p in chain:
    single=links[p]['length']
    if pieces and length+single>6000:close();pieces=[];length=0
    pieces.append(p);length+=single
    if length>=4900:close();pieces=[];length=0
   close()
 first={v['links'][0]:k for k,v in sections.items()}
 for k,v in sections.items():v['down']=first.get(all_next.get(v['links'][-1]));v['up']=None
 for k,v in sections.items():
  if v['down']:sections[v['down']]['up']=k
 used={i for s in sections.values() for i in s['links']}
 return {'sections':sections,'links':{i:links[i] for i in sorted(used)}}
if __name__=='__main__':
 p=next((ROOT/'raw/config').glob('*.gz'));out=build(p)
 v2=next((ROOT/'raw/config_v2').glob('*.gz'));seen=set()
 for n in records(v2,'measurementSiteRecord'):
  ident=n.get('id')
  if ident not in out['links']:continue
  link=out['links'][ident];length=float(n.findtext('.//{*}lengthAffected','0'))
  if abs(length-link['length'])>1:continue
  link['v2_version']=n.get('version');seen.add(ident)
 out['sections']={k:s for k,s in out['sections'].items() if all(i in seen for i in s['links'])}
 for s in out['sections'].values():
  for d in ('up','down'):
   if s[d] not in out['sections']:s[d]=None
 used={i for s in out['sections'].values() for i in s['links']};out['links']={i:v for i,v in out['links'].items() if i in used}
 with gzip.open(ROOT/'network.json.gz','wt') as f:json.dump(out,f,separators=(',',':'))
 print(len(out['sections']),len(out['links']),sum(v['up'] is not None for v in out['sections'].values()))
