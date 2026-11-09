"""Time and compare the exact same TeamPipeline used by team_predict.py."""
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

try:
    from predict import TeamPipeline  # official packaged prediction entry
except ImportError:
    from team_pipeline import TeamPipeline  # development workspace


def run(a):
    config=Path(a.config).resolve();pipe=TeamPipeline(config)
    meta=json.loads((config.parent/'model/meta.json').read_text(encoding='utf-8'))
    pictures=sorted(p for p in Path(a.pictures_100).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))[:100]
    warm=sorted(p for p in Path(a.pictures_5 or a.pictures_100).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))[:5]
    assert pictures,'No timed images'
    sub={};gates={}
    for r in csv.DictReader(open(a.submission,newline='',encoding='utf-8')):
        sid=r['Study_id'];c=int(r['Predict_class'])-1
        sub.setdefault(sid,np.zeros(10))[c]=float(r['Probability'])
        gates.setdefault(sid,np.full(10,.5))[c]=float(r.get('Gate') or .5)
    for p in warm:
        m=meta['images'].get(p.stem,{'view':'','orient':''});pipe.infer_image(p,m['view'],m['orient'])
    torch.cuda.synchronize();round_times=[];first={};repeat=0.
    for rnd in range(a.rounds):
        groups=defaultdict(list);t0=time.perf_counter()
        for p in pictures:
            m=meta['images'][p.stem];packet=pipe.infer_image(p,m['view'],m['orient']);groups[m['study']].append((packet,m))
        agg={sid:pipe.aggregate([p for p,_ in rs],[m['view'] for _,m in rs],[m['orient'] for _,m in rs]) for sid,rs in groups.items()}
        torch.cuda.synchronize();round_times.append((time.perf_counter()-t0)*1000/len(pictures))
        if rnd==0:first=agg
        else:repeat=max(repeat,max(float(np.abs(p-first[s]).max()) for s,p in agg.items()))
    complete={s:p for s,p in first.items() if len(groups[s])==meta['study_sizes'][s] and s in sub}
    assert complete,'No complete timed studies to compare'
    ids=sorted(complete);pred=np.asarray([complete[s] for s in ids]);expected=np.asarray([sub[s] for s in ids]);diff=np.max(np.abs(pred-expected),axis=1)
    threshold=np.asarray([gates[s] for s in ids])
    gate_bad=np.any((pred>=threshold)!=(expected>=threshold),axis=1)
    sample_rank_bad=np.any(np.argsort(pred,axis=1,kind='stable')!=np.argsort(expected,axis=1,kind='stable'),axis=1)
    strict_inversions=0
    for c in range(10):
        dp=pred[:,c,None]-pred[:,c][None,:];ds=expected[:,c,None]-expected[:,c][None,:];strict_inversions+=int(np.count_nonzero(np.triu(dp*ds<0,1)))
    inconsistent=(diff>a.tol)|gate_bad|sample_rank_bad
    report=dict(gpu=torch.cuda.get_device_name(),images=len(pictures),rounds=a.rounds,mean_ms=float(np.mean(round_times)),round_ms=round_times,complete_studies=len(complete),partial_studies=len(first)-len(complete),max_probability_difference=float(diff.max()),probability_tolerance=a.tol,inconsistent_studies=int(inconsistent.sum()),gate_decision_changes=int(gate_bad.sum()),sample_class_rank_changes=int(sample_rank_bad.sum()),strict_within_class_rank_inversions=strict_inversions,repeated_prediction_max_difference=repeat,local_latency_pass=bool(np.mean(round_times)<=100),consistency_pass=bool(not np.any(inconsistent) and strict_inversions==0),official_T4_verified='T4' in torch.cuda.get_device_name(),timing_scope='Decode, preprocess, all forward passes, readouts, own-study aggregation, GPU synchronization; load and 5-image warmup excluded')
    if a.report:Path(a.report).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('submission_pos',nargs='?');ap.add_argument('pictures_100_pos',nargs='?');ap.add_argument('pictures_5_pos',nargs='?')
    ap.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'pipeline.json'));ap.add_argument('--pictures_100',default='');ap.add_argument('--pictures_5',default='');ap.add_argument('--submission',default='');ap.add_argument('--rounds',type=int,default=3);ap.add_argument('--tol',type=float,default=1e-3);ap.add_argument('--report',default='');a=ap.parse_args()
    a.submission=a.submission or a.submission_pos;a.pictures_100=a.pictures_100 or a.pictures_100_pos;a.pictures_5=a.pictures_5 or a.pictures_5_pos or ''
    if not a.submission or not a.pictures_100:ap.error('submission and pictures_100 are required, either positionally or via flags')
    with threadpool_limits(limits=1):result=run(a)
    if not result['consistency_pass'] or not result['local_latency_pass']:raise SystemExit(1)
