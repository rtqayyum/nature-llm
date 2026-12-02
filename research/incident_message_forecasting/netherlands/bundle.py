"""Package reduced verified inputs and receipts; include no free-text narratives."""
from network import ROOT
from datetime import datetime,timezone
import zipfile,hashlib
def pack():
 files=[*ROOT.glob('*.py'),*ROOT.glob('*.md'),ROOT/'network.json.gz',ROOT/'receipts.jsonl',ROOT/'summary.json',ROOT/'section_minutes.csv.gz',*ROOT.glob('*.csv'),*ROOT.glob('*.png'),*ROOT.glob('verified/*/*.gz'),*ROOT.glob('road_checked/*.csv'),*ROOT.glob('road_checked/*.json'),*ROOT.glob('*.pdf')]
 dest=ROOT/'Dutch_Motorway_Evidence.zip';manifest=[]
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in sorted(set(files)):
   if not p.is_file():continue
   relative=str(p.relative_to(ROOT));data=(ROOT/'analysed_receipts.jsonl').read_bytes() if relative=='receipts.jsonl' and (ROOT/'analysed_receipts.jsonl').exists() else p.read_bytes();z.writestr(relative,data);manifest.append(hashlib.sha256(data).hexdigest()+'  '+relative)
  z.writestr('SHA256SUMS.txt','\n'.join(manifest)+'\n')
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 print(dest,dest.stat().st_size)
if __name__=='__main__':pack()
