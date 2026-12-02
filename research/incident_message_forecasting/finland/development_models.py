"""Exploratory stress test on single-detector section labels, restricted to earlier weeks."""
import numpy as np
import pandas as pd
from acquire import ROOT
from models import train_models,actions,metrics,GRID
def main():
 x=pd.read_csv(ROOT/'candidates.csv.gz');a=pd.read_csv(ROOT/'as_issued.csv.gz')
 e=pd.read_csv(ROOT/'development_diagnostic_events.csv.gz'); e=e[e.rule=='any single detector']
 look={k:np.sort(v.t.unique()) for k,v in e.groupby(['split','section','direction'])}
 def relabel(df):
  df=df[df.split.isin(['train','calibration'])].copy()
  for r in df.itertuples():
   times=look.get((r.split,r.section,r.direction),np.array([]))
   candidates=times[(times>=r.t+900)&(times<=r.t+2700)]
   if len(candidates):df.loc[r.Index,['outcome','event']]=['H',int(candidates[0])]
  return df
 x=relabel(x);a=relabel(a);train=x[x.split=='train'];val=x[x.split=='calibration']
 target=actions(a[a.split=='train'],np.ones(len(a[a.split=='train'])),0,'agency')
 results=[];pred=[]
 for name,scores in train_models(train,x).items():
  mapped=pd.Series(scores,index=x.index);train_scores=mapped.loc[train.index];valid_scores=mapped.loc[val.index]
  threshold=min(np.r_[GRID,1.01],key=lambda t:(abs(len(actions(train,train_scores,t))-len(target)),-t))
  w=actions(val,valid_scores,threshold);results.append(dict(model=name,threshold=threshold,training_budget=len(target),**metrics(w)))
  pred.append(val[['group','city','section','direction','t','outcome','event']].assign(model=name,score=valid_scores,threshold=threshold))
 def baseline(label,source,scope):
  v=source[source.split=='calibration'];s=actions(v,np.ones(len(v)) if scope=='agency' else -v.gap,-np.inf,scope);results.append(dict(model=label,threshold=np.nan,training_budget=len(target),**metrics(s)))
 baseline('Official footprint',a,'agency')
 upstream=x[x.official==0].sort_values(['t','gap','direction']).drop_duplicates(['group','version','section','direction']);baseline('First upstream',upstream,'upstream')
 pd.DataFrame(results).to_csv(ROOT/'development_model_comparison.csv',index=False)
 if pred:pd.concat(pred).to_csv(ROOT/'development_model_scores.csv.gz',index=False)
 summary=x.groupby('split').apply(lambda g:pd.Series(dict(situations=g.group.nunique(),positive_situations=g[g.outcome=='H'].group.nunique(),positive_actions=(g.outcome=='H').sum())),include_groups=False)
 summary.to_csv(ROOT/'development_model_support.csv')
if __name__=='__main__':main()
