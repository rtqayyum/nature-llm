from acquire import *
import sys
def main():
 res=json.load(gzip.open(ROOT/'versions.json.gz'))
 ids=json.loads((ROOT/'focus_ids.json').read_text())
 def one(id):
  if res.get(id) and min(f['properties']['version'] for f in res[id])==1:return id,res[id]
  for variant,part in [('v2',f'v2/messages/{id}/history'),('v1',f'v1/messages/{id}?latest=false')]:
   try:
    h=json.loads(get(f'recovered/{id}_{variant}.gz',API+'/api/traffic-message/'+part))
    vals=h if isinstance(h,list) else h.get('features',[])
    if vals and min(f['properties']['version'] for f in vals)==1:return id,vals
   except Exception as e:print(id,variant,e,flush=True)
  return id,res.get(id,[])
 with ThreadPoolExecutor(4) as ex: res.update(dict(ex.map(one,ids)))
 (ROOT/'recovered_versions.json.gz').write_bytes(gzip.compress(json.dumps(res,ensure_ascii=False).encode(),mtime=0))
 print('recovered sufficient histories',sum(bool(res.get(k)) and min(f['properties']['version'] for f in res[k])==1 for k in ids),'of',len(ids))
if __name__=='__main__':main()
