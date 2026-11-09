from pathlib import Path
import runpy, sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
runpy.run_path(str(Path(__file__).resolve().parent/'code/team_cost.py'),run_name='__main__')
