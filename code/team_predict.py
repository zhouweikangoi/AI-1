"""Portable serial image-to-study inference for the transferred team candidate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from team_pipeline import TeamPipeline
import data as D
import metrics as M


def run(config,data_root,split,out,predictions):
    pipe=TeamPipeline(config);root=Path(data_root)
    rows=list(csv.DictReader(open(root/f'{split}.csv',newline='',encoding='utf-8')))
    groups=defaultdict(list)
    for r in rows:groups[r['Study_id']].append(r)
    def path(r):return root/split/r['Subject_id']/r['Study_id']/(r['Dicom_id']+'.jpg')
    for r in rows[:5]:pipe.infer_image(path(r),r.get('ViewPosition',''),r.get('PatientOrientation',''))
    torch.cuda.synchronize();start=time.perf_counter();sids=[];subjects=[];probs=[];labels=[];branches={n:[] for n in pipe.weights}
    for k,(sid,rs) in enumerate(groups.items()):
        packets=[pipe.infer_image(path(r),r.get('ViewPosition',''),r.get('PatientOrientation','')) for r in rs]
        p,b=pipe.aggregate(packets,[r.get('ViewPosition','') for r in rs],[r.get('PatientOrientation','') for r in rs],True)
        probs.append(p);sids.append(sid);subjects.append(rs[0]['Subject_id']);labels.append(rs[0].get('Predict_class',''))
        for n in b:branches[n].append(b[n])
        if (k+1)%300==0:print(split,'studies',k+1,'/',len(groups),flush=True)
    elapsed=time.perf_counter()-start;probs=np.asarray(probs);y=D.parse_labels(labels)
    dst=Path(predictions);dst.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst,p=probs,sid=sids,subjects=subjects,y=y,**{n:np.asarray(p) for n,p in branches.items()})
    report=dict(config=str(Path(config).resolve()),split=split,images=len(rows),studies=len(groups),seconds=elapsed,local_ms_per_image=elapsed*1000/len(rows),timing_scope='Local full-split serial inference, includes study aggregation; not official T4 timing')
    if split!='test':report.update(macro=M.macro_auc(y,probs),per_class=M.per_class_auc(y,probs).tolist(),branch_scores={n:M.macro_auc(y,np.asarray(p)) for n,p in branches.items()})
    if out:
        out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['Subject_id','Study_id','Predict_class','Probability','Gate'])
            for sub,sid,p in zip(subjects,sids,probs):
                for c in range(10):w.writerow([sub,sid,c+1,f'{p[c]:.17g}','0.50'])
        report['submission']=str(out)
    dst.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--data-root',required=True);ap.add_argument('--split',choices=['valid','test'],default='test');ap.add_argument('--out',default='');ap.add_argument('--predictions',required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):run(a.config,a.data_root,a.split,a.out,a.predictions)
