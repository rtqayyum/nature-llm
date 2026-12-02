"""Post-exposure diagnostic confined to the first twelve weeks. Never replaces the primary outcome."""
import numpy as np
import pandas as pd
from acquire import ROOT
from collect_speed import PAIRS,START
from evaluate import seconds,BASE
from datetime import timedelta
def main():
 rs=pd.read_csv(ROOT/'reference.csv');m=pd.read_csv(ROOT/'mapped.csv.gz');x=pd.read_csv(ROOT/'candidates.csv.gz')
 rows=[];traces=[]
 for site,ids in PAIRS.items():
  city=site.split()[0];ks={}
  for station in ids:
   a=np.full((2,91*288),np.nan)
   for day in range(91):
    fn=ROOT/'agg'/f'{(BASE+pd.Timedelta(days=day)).date()}_{station}.npz'
    if not fn.exists():continue
    with np.load(fn) as z:a[:,day*288:(day+1)*288]=np.where(z['n']>=5,z['speed'],np.nan)
   for d in (1,2):
    v=a[d-1];cut=float(rs.query('station==@station and direction==@d').reference_kmh.iloc[0])*.6
    slow=v<=cut;clear=v>cut
    onset=np.flatnonzero(clear[:-3]&clear[1:-2]&slow[2:-1]&slow[3:])+2
    ks[station,d]=onset
  for d in (1,2):
   for sp,lo,hi in [('train',7,63),('calibration',63,91)]:
    times=x[(x.section==site)&(x.direction==d)&(x.split==sp)].t.unique()
    q=[np.sort(k[(k>=lo*288)&(k<hi*288)]) for k in [ks[ids[0],d],ks[ids[1],d]]]
    def spaced(ticks):
     kept=[]
     for tick in sorted(set(ticks)):
      if not kept or tick-kept[-1]>=12:kept.append(tick)
     return kept
    def paired(a,b,lag):
     j=0;events=[]
     for i in a:
      while j<len(b) and b[j]<i-lag:j+=1
      if j<len(b) and b[j]<=i+lag:events.append(min(i,b[j]));j+=1
     return spaced(events)
    for rule,ev in [('any single detector',spaced(np.r_[q[0],q[1]]))]+[(f'paired within {lag*5} min',paired(*q,lag)) for lag in [1,3,6]]:
     hits=0
     for tick in ev:
      eligible=times[(tick*300-times>=900)&(tick*300-times<=2700)]
      hits+=bool(len(eligible))
      traces.append([sp,site,d,rule,int(tick*300),int(bool(len(eligible)))])
     rows.append([sp,city,site,d,rule,len(ev),hits])
 pd.DataFrame(rows,columns=['split','city','section','direction','rule','observed','reachable']).to_csv(ROOT/'development_endpoint_audit.csv',index=False)
 pd.DataFrame(traces,columns=['split','section','direction','rule','t','reachable']).to_csv(ROOT/'development_diagnostic_events.csv.gz',index=False)
if __name__=='__main__':main()
