"""Fixed-horizon timeliness audit and paired corridor/week uncertainty."""
import numpy as np
import pandas as pd
from acquire import ROOT
from evaluate import seconds,SPLITS

def main():
 e=pd.read_csv(ROOT/'events.csv')
 v=pd.read_csv(ROOT/'mapped.csv.gz');v['issue']=v.start.map(seconds);v['expiry']=v.end.map(seconds)
 x=pd.read_csv(ROOT/'candidates.csv.gz');w=pd.read_csv(ROOT/'warnings.csv.gz');result=pd.read_csv(ROOT/'performance.csv')
 audits=[]
 for r in e.itertuples():
  a=v[(v.section==r.section)&(v.direction==r.direction)]
  relevant=a[(a.issue>=r.t-4*3600)&(a.issue<=r.t+2*3600)]
  after=relevant[relevant.issue>r.t];last=relevant[relevant.issue<=r.t]
  too_late=relevant[(relevant.issue>r.t-900)&(relevant.issue<=r.t+7200)]
  # The five-minute action upper bound excludes cooldown and assumes perfect selection.
  # For agency-as-active grant continuous eligibility while the official footprint is current.
  direct=a[(a.official==1)&(a.issue<=r.t-900)&(a.expiry>r.t-2700)]
  audits.append([r.section,r.direction,r.t,r.split,r.city,r.eligible,not direct.empty,
    'timely action' if r.eligible else ('late issue nearby' if len(too_late) else 'no timely action or nearby late issue'),
    (r.t-last.issue.max())/60 if len(last) else np.nan,(after.issue.min()-r.t)/60 if len(after) else np.nan])
 pd.DataFrame(audits,columns=['section','direction','event','split','city','eligible','active_official','timing_class','previous_issue_minutes','next_issue_minutes']).to_csv(ROOT/'timing.csv',index=False)
 # Entire physical section and local test week form a paired block (both directions together).
 e=e[e.split=='test'].copy();e['week']=((e.t/86400-91)//7).astype(int)
 w=w[(w.domain=='pooled')&(w.split=='test')&(w.outcome=='H')].drop_duplicates(['model','operating_point','section','direction','event']).copy()
 w['week']=((w.event/86400-91)//7).astype(int)
 perf=result[(result.domain=='pooled')&(result.split=='test')&(result.city=='ALL')]
 keys=pd.MultiIndex.from_product([sorted(v.section.unique()),range(4)],names=['section','week'])
 def vector(df):return df.groupby(['section','week']).size().reindex(keys,fill_value=0).values
 den=vector(e);base=vector(w[w.model=='Official footprint']);rng=np.random.default_rng(41)
 draws=rng.integers(len(keys),size=(10000,len(keys)));totals=den[draws].sum(axis=1);ok=totals>0
 boot=[]
 for r in perf.itertuples():
  delta=vector(w[(w.model==r.model)&(w.operating_point==r.operating_point)])-base
  est=100*delta.sum()/den.sum() if den.sum() else np.nan;samples=100*delta[draws][ok].sum(axis=1)/totals[ok] if ok.any() else np.array([np.nan])
  boot.append([r.model,r.operating_point,delta.sum(),est,*np.quantile(samples,[.025,.975])])
 pd.DataFrame(boot,columns=['model','operating_point','additional_hits','recall_difference_pp','lower_95_pp','upper_95_pp']).to_csv(ROOT/'paired_uncertainty.csv',index=False)
 # Closest-rate threshold is chosen before test. Report the realized workload and lead.
if __name__=='__main__':main()
