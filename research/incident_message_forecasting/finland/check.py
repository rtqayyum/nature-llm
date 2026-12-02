"""Cross-check frozen counts, temporal integrity and published outputs."""
from acquire import ROOT
from evaluate import SPLITS,seconds
from pathlib import Path
import pandas as pd
import numpy as np
def main():
 x=pd.read_csv(ROOT/'candidates.csv.gz');v=pd.read_csv(ROOT/'mapped.csv.gz');e=pd.read_csv(ROOT/'events.csv');w=pd.read_csv(ROOT/'warnings.csv.gz')
 assert x.groupby('group').split.nunique().max()==1
 z=x.merge(v[['group','version','section','direction','start','end']],on=['group','version','section','direction'],validate='many_to_one')
 assert (z.t>=z.start.map(seconds)).all() and (z.t<z.end.map(seconds)).all()
 for sp,(a,b) in SPLITS.items():
  r=x[x.split==sp];assert (r.t>=86400*a).all() and (r.t+3600<86400*b).all()
 h=x[x.outcome=='H'];assert ((h.event-h.t).between(900,2700)).all()
 assert len(e[e.eligible==1])==len(h.drop_duplicates(['section','direction','event']))
 for _,g in w.groupby(['domain','model','operating_point','split','section','direction']):
  assert (g.t.sort_values().diff().dropna()>=3600).all()
 perf=pd.read_csv(ROOT/'performance.csv')
 assert (perf.warnings==perf.hits+perf.false+perf.unknown+perf.redundant).all()
 assert (perf.hits<=perf.events).all()
 print('Verified version availability, expiry, chronological split isolation, unique reachable onsets, warning cooldowns and count reconciliation.')
if __name__=='__main__':main()
