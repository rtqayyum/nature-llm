"""Reconstruct public inputs and run the analysis from a fresh code checkout."""
from acquire import ROOT,API,get
from subprocess import run
import sys
def execute(script):
 run([sys.executable,str(ROOT/script)],check=True,cwd=ROOT)
def main():
 for s in ['acquire.py','histories.py','recover.py','nationwide.py','inventory.py','geometry.py']:execute(s)
 for version,name in [('1.11.44','tmc2.gz'),('1.11.45','tmc45.gz')]:
  get('ref/'+name,API+'/api/traffic-message/v2/locations?version='+version)
 for s in ['collect_speed.py','features.py','provenance.py','evaluate.py','models.py','diagnostics.py','endpoint_audit.py','development_models.py','traces.py','check.py','figures.py']:execute(s)
if __name__=='__main__':main()
