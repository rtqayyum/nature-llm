from acquire import ROOT,API,ThreadPoolExecutor,date,timedelta
import gzip,hashlib,io,json,urllib.request as u,time
import pandas as pd
import numpy as np
PAIRS={'Helsinki H1':(117,103),'Helsinki H2':(167,175),'Tampere T1':(471,449),'Tampere T2':(460,463),'Turku U1':(227,240),'Turku U2':(238,237)}
START=date(2026,6,1);END=date(2026,9,21)
def one(job):
 d,station=job
 out=ROOT/'agg'/f'{d}_{station}.npz'; out.parent.mkdir(exist_ok=True)
 if out.exists():return True
 file=f'lamraw_{station}_{d.year%100}_{d.timetuple().tm_yday}.csv'
 url=API+'/api/tms/v1/history/raw/'+file
 for attempt in range(2):
  try:
   req=u.Request(url,headers={'Accept':'text/csv','Accept-Encoding':'gzip','Digitraffic-User':'MotorwayMessageStudy/1.0'})
   with u.urlopen(req,timeout=18) as res:data=res.read(48_000_001)
   if data[:2]==b'\x1f\x8b':data=gzip.decompress(data)
   if len(data)>48_000_000:raise ValueError('oversize')
   a=pd.read_csv(io.BytesIO(data),sep=';',header=None,usecols=[0,1,2,3,4,9,11,12])
   if not (a[0].eq(station)&a[1].eq(d.year%100)&a[2].eq(d.timetuple().tm_yday)).all():raise ValueError('wrong station/day')
   valid=a.loc[a[12].eq(0)&a[11].between(2,198.99)&a[9].isin([1,2])&a[3].between(0,23)&a[4].between(0,59)].copy()
   valid['bin']=(valid[9]-1)*288+valid[3]*12+valid[4]//5
   agg=valid.groupby('bin')[11].agg(['median','count']).reindex(range(576))
   np.savez_compressed(out,speed=agg['median'].to_numpy(dtype='float32').reshape(2,288),n=agg['count'].fillna(0).to_numpy(dtype='int32').reshape(2,288),raw_sha256=hashlib.sha256(data).hexdigest(),records=len(a),url=url)
   return True
  except Exception as exc:err=str(exc)
 (ROOT/'errors').mkdir(exist_ok=True);(ROOT/'errors'/f'{d}_{station}.txt').write_text(err)
 return False
if __name__=='__main__':
 # Round-robin over weeks, for geographic/time coverage if an endpoint is unavailable.
 dates=[START-timedelta(days=7)+timedelta(days=i) for i in range((END-START).days+7)]
 ordered=sorted(dates,key=lambda d:(d.weekday(),d))
 ids=sorted({x for p in PAIRS.values() for x in p})
 jobs=[(d,i) for d in ordered for i in ids]
 with ThreadPoolExecutor(10) as ex:
  for k,ok in enumerate(ex.map(one,jobs),1):
   if k%100==0:print(k,'/',len(jobs),flush=True)
