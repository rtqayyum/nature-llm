from acquire import *
from concurrent.futures import as_completed
def main():
 res=json.load(gzip.open(ROOT/'recovered_versions.json.gz'))
 jobs=[k for k,v in res.items() if not v or min(f['properties']['version'] for f in v)>1]
 def one(id):
  for variant,path in [('v2',f'v2/messages/{id}/history'),('v1',f'v1/messages/{id}?latest=false')]:
   try:
    h=json.loads(get(f'national/{id}_{variant}.gz',API+'/api/traffic-message/'+path))
    vals=h if isinstance(h,list) else h.get('features',[])
    if vals:return id,vals
   except Exception as exc:err=str(exc)
  return id,[]
 with ThreadPoolExecutor(4) as ex:
  for id,v in ex.map(one,jobs):
   if v:res[id]=v
 (ROOT/'all_versions.json.gz').write_bytes(gzip.compress(json.dumps(res,ensure_ascii=False).encode(),compresslevel=3,mtime=0))
 print('national archives obtained',sum(bool(v) for v in res.values()),'of',len(res),flush=True)
if __name__=='__main__':main()
