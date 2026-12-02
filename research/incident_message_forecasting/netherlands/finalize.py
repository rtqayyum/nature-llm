"""Reduce and validate a completed capture and write a compact evidence archive."""
import subprocess,sys
from network import ROOT
def finalize():
 for fn in ('network.py','extract.py','score.py','location_audit.py','audit_sources.py','checks.py','report.py','manuscript.py','bundle.py'):
  subprocess.run([sys.executable,str(ROOT/fn)],cwd=ROOT,check=True)
if __name__=='__main__':finalize()
