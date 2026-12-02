from acquire import *
from inventory import km
from road import CHAINS
import numpy as np
def load():
 inv={r['id']:r for r in json.load(open(ROOT/'inventory.json'))}
 out={}
 for city,ids in CHAINS.items():
  # Endpoint bearings constrain the correct carriageway. Intermediate stations are
  # projected afterwards so the routing engine cannot detour to a station pin.
  left,right=inv[ids[0]],inv[ids[-1]]
  a=';'.join(','.join(map(str,x['coord'])) for x in [left,right])
  b=';'.join(str(x['heading'])+',50' for x in [left,right])
  url=f'https://routing.openstreetmap.de/routed-car/route/v1/driving/{a}?overview=full&geometries=geojson&steps=true&bearings={b}'
  row=json.loads(get(f'geom/axis_{city}.gz',url))['routes'][0]
  road=str(left['road']);steps=[s for leg in row['legs'] for s in leg['steps']]
  print(city,[(s.get('ref'),s['distance']) for s in steps],flush=True)
  if any(s['distance']>700 and not re.search(r'(?<!\d)'+road+r'(?!\d)',s.get('ref','')) for s in steps):raise ValueError('route substitution')
  out[city]=row['geometry']['coordinates']
 (ROOT/'axes.json').write_text(json.dumps(out))
if __name__=='__main__':load()
