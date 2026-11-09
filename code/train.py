from pathlib import Path
import runpy, sys
p=Path(__file__).resolve().parents[1]/'training_team/code'
sys.path.insert(0,str(p))
runpy.run_path(str(p/'train.py'),run_name='__main__')
