from acquire import *
from collections import Counter
def main():
 groups={}
 for path in sorted((ROOT/'weeks').glob('*.gz')):
  for f in json.loads(gzip.decompress(path.read_bytes()))['features']:
   p=f['properties'];id=p['situationId']
   if id not in groups or p['version']>groups[id]['properties']['version']:groups[id]=f
 print('ids',len(groups),'versions',Counter(f['properties']['version'] for f in groups.values()),flush=True)
 def one(kv):
  id,f=kv;p=f['properties']
  if p['version']<=1:return id,[f]
  try:
   data=json.loads(get(f'hist/{id}.gz',API+f'/api/traffic-message/v2/messages/{id}/history'))
   return id,data
  except Exception as e: return id,[]
 with ThreadPoolExecutor(7) as ex: res=dict(ex.map(one,groups.items()))
 (ROOT/'versions.json.gz').write_bytes(gzip.compress(json.dumps(res,ensure_ascii=False).encode(),compresslevel=4,mtime=0))
 print('retrieved',sum(bool(x) for x in res.values()),sum(map(len,res.values())),flush=True)
if __name__=='__main__':main()
