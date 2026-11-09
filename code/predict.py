from team_pipeline import TeamPipeline
if __name__ == '__main__':
    from pathlib import Path
    import runpy
    runpy.run_path(str(Path(__file__).with_name('team_predict.py')),run_name='__main__')
