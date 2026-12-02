"""Export inspectable traces for each held-out issued warning, including the exact bulletin version."""
import pandas as pd
import numpy as np
from acquire import ROOT
from evaluate import BASE,SPLITS,local
from datetime import timedelta
def main():
 w=pd.read_csv(ROOT/'warnings.csv.gz');w=w[(w.split=='test')&(w.domain=='pooled')]
 m=pd.read_csv(ROOT/'mapped.csv.gz');s=pd.read_csv(ROOT/'sections.csv').rename(columns={'site':'section'})
 w=w.merge(m[['group','version','section','direction','start','end','text']],on=['group','version','section','direction'],validate='many_to_one').merge(s[['section','direction','station_a','station_b']],on=['section','direction'],validate='many_to_one')
 w['warning_local']=w.t.map(local)
 w['event_local']=w.event.map(lambda t:local(t) if t>=0 else '')
 w.to_csv(ROOT/'warning_traces.csv.gz',index=False)
 rec=pd.read_csv(ROOT/'source_receipts.csv.gz').set_index(['local_date','station']);rows=[]
 for (group,version,sect,d,t),b in w.groupby(['group','version','section','direction','t']):
  for tick in range(int(np.ceil(t/300))+1,int(np.floor((t+2700)/300))+3):
   date=(BASE+pd.Timedelta(seconds=tick*300)).date().isoformat();ix=tick%288
   for station in b[['station_a','station_b']].iloc[0]:
    path=ROOT/'agg'/f'{date}_{station}.npz'
    if not path.exists():rows.append([group,version,sect,d,t,local(tick*300),station,None,None,'']);continue
    with np.load(path) as z:rows.append([group,version,sect,d,t,local(tick*300),station,int(z['n'][d-1,ix]),float(z['speed'][d-1,ix]),rec.loc[(date,station),'raw_sha256']])
 pd.DataFrame(rows,columns=['group','version','section','direction','decision_seconds','bin_local','station','valid_vehicles','median_kmh','source_file_sha256']).to_csv(ROOT/'warning_speed_traces.csv.gz',index=False)
if __name__=='__main__':main()
