import runpy,sys
from pathlib import Path
w=Path(__file__).resolve().parents[1]
sys.argv=[str(w/'code/verify_classaxis_fixed.py'),str(w)]
runpy.run_path(sys.argv[0],run_name='__main__')
