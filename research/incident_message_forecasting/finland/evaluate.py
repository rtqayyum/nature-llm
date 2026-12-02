"""As-of opportunity construction, corroborated onsets and independent adjudication."""
import math
from datetime import timedelta
import numpy as np
import pandas as pd
from acquire import ROOT
from collect_speed import START,END,PAIRS

ZONE='Europe/Helsinki'
BASE=pd.Timestamp('2026-05-25',tz=ZONE)
SPLITS={'train':(7,63),'calibration':(63,91),'test':(91,119)}
BIN=300
def seconds(time):return (pd.Timestamp(time)-BASE).total_seconds()
def local(sec):return (BASE+pd.Timedelta(seconds=sec)).isoformat()
def segment(sec):
 for name,(a,b) in SPLITS.items():
  if a*86400<=sec<b*86400:return name
 return 'outside'
def make_outcomes():
 ns=119*288
 labels={};mask={};refs=[];receipts=[];quality=[]
 for site,stations in PAIRS.items():
  speeds={};valid={}
  for station in stations:
   v=np.full((2,ns),np.nan);counts=np.zeros((2,ns),int)
   for day in range(119):
    date=START+timedelta(days=day-7); path=ROOT/'agg'/f'{date}_{station}.npz'
    if not path.exists():continue
    with np.load(path) as z:
     idx=slice(day*288,(day+1)*288);v[:,idx]=z['speed'];counts[:,idx]=z['n']
     receipts.append([date,station,str(z['url']),str(z['raw_sha256']),int(z['records'])])
   speeds[station]=v;valid[station]=(counts>=5)&np.isfinite(v)
  for direction in [1,2]:
   ons=[];coverage=[]
   for station in stations:
    good=valid[station][direction-1];v=speeds[station][direction-1]
    night=good[:2016].reshape(7,288)[:,:72]
    sample=v[:2016].reshape(7,288)[:,:72][night]
    usable=len(sample)>=30 and (night.sum(axis=1)>0).sum()>=3
    ref=np.percentile(sample,85) if usable else np.nan
    refs.append([site,station,direction,len(sample),int((night.sum(axis=1)>0).sum()),ref])
    good=good & usable;coverage.append(good);slow=v<=.6*ref
    pattern=good[:-3]&good[1:-2]&good[2:-1]&good[3:]&~slow[:-3]&~slow[1:-2]&slow[2:-1]&slow[3:]
    ons.append(np.flatnonzero(pattern)+2)
   key=(site,direction);both=coverage[0]&coverage[1];mask[key]=np.r_[0,np.cumsum(~both)]
   last=-100;events=[];j=0
   for i in ons[0]:
    while j<len(ons[1]) and ons[1][j]<i-1:j+=1
    if j>=len(ons[1]) or ons[1][j]>i+1:continue
    t=min(i,ons[1][j]);j+=1
    if t>=last+12:
     events.append(int(t*BIN));last=t
   labels[key]=np.asarray(events,dtype=int)
   for week in range(16):
    ix=(7+week*7)*288;q=both[ix:ix+2016]
    quality.append([site,direction,week+1,len(q),int(q.sum())])
 pd.DataFrame(refs,columns=['section','station','direction','reference_bins','reference_nights','reference_kmh']).to_csv(ROOT/'reference.csv',index=False)
 pd.DataFrame(receipts,columns=['local_date','station','source_url','raw_sha256','raw_vehicle_rows']).to_csv(ROOT/'source_receipts.csv.gz',index=False)
 pd.DataFrame(quality,columns=['section','direction','week','bins','both_valid']).to_csv(ROOT/'quality.csv',index=False)
 return labels,mask

def adjudicate(key,t,labels,mask):
 lo=t+900;hi=t+2700;ev=labels[key];j=np.searchsorted(ev,lo)
 if j<len(ev) and ev[j]<=hi:return 'H',int(ev[j])
 prefix=mask[key];start=math.ceil(lo/BIN)-2;end=math.floor(hi/BIN)+3
 if start<0 or end>=len(prefix) or prefix[end]!=prefix[start]:return 'U',-1
 return 'F',-1

def build():
 labels,mask=make_outcomes()
 m=pd.read_csv(ROOT/'mapped.csv.gz')
 history_file=ROOT/('all_versions.json.gz' if (ROOT/'all_versions.json.gz').exists() else 'recovered_versions.json.gz')
 import gzip,json
 histories=json.load(gzip.open(history_file))
 starts={k:min(seconds(max(pd.Timestamp(v['properties']['releaseTime']),pd.Timestamp(v['properties']['versionTime']))) for v in vs) for k,vs in histories.items() if vs}
 rows=[];direct=[];opp=set()
 for r in m.itertuples():
  key=(r.section,r.direction);s=seconds(r.start);e=seconds(r.end);sp=segment(starts[r.group])
  if sp=='outside':continue
  boundary=SPLITS[sp][1]*86400
  def record(t):
   hit,ev=adjudicate(key,t,labels,mask)
   return dict(group=r.group,version=r.version,city=r.city,section=r.section,direction=r.direction,official=r.official,gap=r.gap,extent=r.extent,ambiguous=r.ambiguous,kind=r.kind,text=r.text,split=sp,t=t,age=(t-s)/60,hour=(t%86400)/3600,weekday=int(t//86400)%7,outcome=hit,event=ev)
  if segment(s)==sp and s+3600<boundary and r.official:direct.append(record(s))
  for t in range(math.ceil(s/BIN)*BIN,math.ceil(min(e,boundary-3600)/BIN)*BIN,BIN):
   if segment(t)!=sp:continue
   row=record(t);rows.append(row)
   if row['outcome']=='H':opp.add((key,row['event']))
 df=pd.DataFrame(rows);agency=pd.DataFrame(direct)
 evrows=[[site,site.split()[0],d,t,local(t),segment(t),int(((site,d),t) in opp)] for (site,d),events in labels.items() for t in events if segment(t)!='outside']
 pd.DataFrame(evrows,columns=['section','city','direction','t','time_local','split','eligible']).to_csv(ROOT/'events.csv',index=False)
 df.to_csv(ROOT/'candidates.csv.gz',index=False);agency.to_csv(ROOT/'as_issued.csv.gz',index=False)
 print('opportunities',len(df),'events',len(evrows),flush=True)
if __name__=='__main__':build()
