"""Fit only on matured training labels; lock thresholds using calibration data."""
import json,warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from acquire import ROOT
from evaluate import SPLITS
GRID=np.r_[0,.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]
CITIES=['Helsinki','Tampere','Turku']

def actions(data,score,threshold,policy='adaptive'):
 if len(data)==0:return data.copy()
 x=data.assign(score=np.asarray(score));x=x[x.score>=threshold]
 x=x.sort_values(['t','score','gap','group','section','direction'],ascending=[True,False,True,True,True,True],kind='stable')
 keep=[];last={};used=set()
 for r in x.itertuples():
  key=(r.section,r.direction);g=(r.group,r.t)
  if r.t<last.get(key,-np.inf)+3600 or (policy!='agency' and g in used):continue
  keep.append(r.Index);last[key]=r.t;used.add(g)
 return x.loc[keep].copy()
def metrics(x):
 hit=x[x.outcome=='H'];h=len(hit.drop_duplicates(['section','direction','event']))
 return dict(warnings=len(x),hits=h,false=int((x.outcome=='F').sum()),unknown=int((x.outcome=='U').sum()),redundant=len(hit)-h)
def acceptable(r):
 return r['hits']>0 and r['false']<=4*r['hits'] and r['unknown']<=.1*r['warnings']
def train_models(train,other):
 known=train[train.outcome!='U']
 if known.outcome.nunique()<2:return {}
 num=['gap','extent','ambiguous','official','age','hour','weekday']
 cat=['kind','direction','city','section']
 results={}
 for label,model,with_text in [
  ('Logistic',LogisticRegression(class_weight='balanced',max_iter=500,random_state=41),False),
  ('Text logistic',LogisticRegression(class_weight='balanced',max_iter=500,random_state=41),True),
  ('Gradient boosting',GradientBoostingClassifier(n_estimators=60,max_depth=2,min_samples_leaf=12,random_state=41),False),
  ('Neural MLP',MLPClassifier(hidden_layer_sizes=(16,),max_iter=250,random_state=41),False),
  ('Historical analogue',KNeighborsClassifier(n_neighbors=min(5,len(known)),weights='distance'),False)]:
  cols=[('numeric',StandardScaler(),num),('categories',OneHotEncoder(handle_unknown='ignore'),cat)]
  if with_text:cols.append(('words',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=2500),'text'))
  prep=ColumnTransformer(cols,sparse_threshold=0);xx=prep.fit_transform(known)
  y=known.outcome.eq('H').astype(int)
  model.fit(xx,y)
  results[label]=model.predict_proba(prep.transform(other))[:,1]
 return results
def main():
 df=pd.read_csv(ROOT/'candidates.csv.gz');agency=pd.read_csv(ROOT/'as_issued.csv.gz');events=pd.read_csv(ROOT/'events.csv')
 audit=[]
 for sp in SPLITS:
  for city in CITIES:
   x=df[(df.split==sp)&(df.city==city)]
   audit.append([sp,city,x.group.nunique(),x[x.outcome=='H'].group.nunique(),len(x),int((x.outcome=='H').sum()),int((x.outcome=='U').sum())])
 pd.DataFrame(audit,columns=['split','city','situations','positive_situations','candidate_rows','positive_rows','unknown_rows']).to_csv(ROOT/'independence.csv',index=False)
 predictions=[];actions_out=[];stats=[];tuning=[]
 for domain in ['pooled']+CITIES:
  train=df[df.split=='train'];other=df[df.split!='train'].copy();direct=agency[agency.split!='train']
  if domain!='pooled':
   train=train[train.city!=domain]
   # Target city has no role in training or choosing the threshold.
   other=other[((other.split=='calibration')&(other.city!=domain))|((other.split=='test')&(other.city==domain))]
   direct=direct[((direct.split=='calibration')&(direct.city!=domain))|((direct.split=='test')&(direct.city==domain))]
   if train[train.outcome=='H'].empty or other[(other.split=='calibration')&(other.outcome=='H')].empty or other[(other.split=='test')&(other.outcome=='H')].empty:continue
  def log(name,op,sp,a):
   if len(a):actions_out.append(a.assign(model=name,operating_point=op,domain=domain))
   for city in ['ALL']+(CITIES if domain=='pooled' else [domain]):
    b=a if city=='ALL' else a[a.city==city]
    denom=events[events.split==sp]
    if domain!='pooled':denom=denom[denom.city==domain] if sp=='test' else denom[denom.city!=domain]
    if city!='ALL':denom=denom[denom.city==city]
    stats.append(dict(domain=domain,model=name,operating_point=op,split=sp,city=city,events=len(denom),**metrics(b)))
  calbudget=0
  for sp in ['calibration','test']:
   a=direct[direct.split==sp];out=actions(a,np.ones(len(a)),0,'agency');log('Official footprint','as issued',sp,out)
   if sp=='calibration':calbudget=len(out)
   up=other[(other.split==sp)&(other.official==0)].sort_values(['t','gap','direction']).drop_duplicates(['group','version','section','direction'])
   log('First upstream','fixed',sp,actions(up,-up.gap,-np.inf))
  # Spatial workload comparator stays available even with a single training class.
  up=other[other.official==0].sort_values(['t','gap','direction']).drop_duplicates(['group','version','section','direction'])
  ca=up[up.split=='calibration']
  distances=np.r_[-1,np.arange(0,16,.5)]
  rate_cut=min(distances,key=lambda d:(abs(len(actions(ca,-ca.gap,-d))-calbudget),d))
  for sp in ['calibration','test']:
   b=up[up.split==sp]
   log('First upstream','calibration workload',sp,actions(b,-b.gap,-rate_cut))
  scores=train_models(train,other)
  for name,score in scores.items():
   other[name]=score
   ca=other[other.split=='calibration'];te=other[other.split=='test']
   options=[]
   for thresh in GRID:
    a=actions(ca,ca[name],thresh)
    r=metrics(a);options.append((thresh,r));tuning.append(dict(domain=domain,model=name,threshold=thresh,**r))
   allowed=[(t,r) for t,r in options if acceptable(r)]
   safe=max(allowed,key=lambda v:(v[1]['hits'],-v[1]['false'],-v[1]['warnings'],v[0]))[0] if allowed else 1.01
   equal=min(options+[(1.01,metrics(ca.iloc[:0]))],key=lambda v:(abs(v[1]['warnings']-calbudget),-v[0]))[0]
   for point,threshold in [('burden limited',safe),('calibration workload',equal)]:
    for sp,data in [('calibration',ca),('test',te)]:log(name,point,sp,actions(data,data[name],threshold))
   predictions.append(other[['group','version','city','section','direction','t','split','outcome','event',name]].rename(columns={name:'score'}).assign(model=name,domain=domain))
 pd.DataFrame(stats).to_csv(ROOT/'performance.csv',index=False)
 columns=['group','version','city','section','direction','t','split','outcome','event','model','operating_point','domain']
 (pd.concat(actions_out)[columns] if actions_out else pd.DataFrame(columns=columns)).to_csv(ROOT/'warnings.csv.gz',index=False)
 pd.DataFrame(tuning,columns=['domain','model','threshold','warnings','hits','false','unknown','redundant']).to_csv(ROOT/'thresholds.csv',index=False)
 if predictions:pd.concat(predictions).to_csv(ROOT/'predictions.csv.gz',index=False)
if __name__=='__main__': main()
