"""Cache native-320 Tiny features for a held-out backbone and full V72 together."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import config as C
from peer_models import load_peer, decode_gray, MEAN, STD
from research_team_transfer import OUT, WEIGHTS


def decode_row(item):
    split, row = item
    a = decode_gray(C.image_path(split,row['Subject_id'],row['Study_id'],row['Dicom_id']),320)
    return cv2.resize(a,(320,320),interpolation=cv2.INTER_LINEAR)


def bounded_decode(executor, split, rows):
    # Python 3.13 Executor.map eagerly submits its input. Explicit chunks keep
    # decoded images bounded while the GPU consumes the previous batch.
    for start in range(0, len(rows), 96):
        yield from executor.map(decode_row, ((split, r) for r in rows[start:start+96]))


def run():
    torch.backends.cudnn.benchmark=True
    out=OUT/'tiny_features';out.mkdir(parents=True,exist_ok=True)
    specs={'cv0':WEIGHTS/'cv_v7_fold0.pt','v72':C.ROOT/'v72_cnxT_320_ema_auc_s33/best.pt'}
    models={n:load_peer(p) for n,p in specs.items()}
    taps={n:{} for n in specs}
    hooks=[m.features[5].register_forward_hook(lambda _,__,v,n=n:taps[n].update(s2=v)) for n,m in models.items()]
    try:
        for split in ('train','valid'):
            names=['cv0','v72'] if split=='train' else ['v72']
            rows=list(csv.DictReader(open(C.csv_path(split),newline='',encoding='utf-8')))
            results={n:dict(features=np.zeros((len(rows),3456),dtype=np.float16),probs=np.zeros((len(rows),10),dtype=np.float32)) for n in names}
            start=time.perf_counter();batch=[];offset=0
            with ThreadPoolExecutor(max_workers=6) as ex,torch.inference_mode():
                for a in bounded_decode(ex,split,rows):
                    batch.append(a)
                    if len(batch)<24 and offset+len(batch)<len(rows):continue
                    x=torch.from_numpy(np.stack(batch)).unsqueeze(1).repeat(1,3,1,1).float().div_(255.)
                    x.sub_(MEAN[None]).div_(STD[None]);x=x.cuda().half().to(memory_format=torch.channels_last)
                    for n in names:
                        m=models[n];f=m.features(x);g=m.avgpool(f);h=m.classifier[0](g);z=m.classifier[1:](h)
                        s2=taps[n]['s2'].float();H,W=s2.shape[-2:]
                        reg=torch.stack([s2[:,:,:H//2,:W//2].mean((2,3)),s2[:,:,:H//2,W//2:].mean((2,3)),s2[:,:,H//2:,:W//2].mean((2,3)),s2[:,:,H//2:,W//2:].mean((2,3))],1)
                        desc=torch.cat([g.flatten(1).float(),h.flatten(1).float(),s2.mean((2,3)),reg.flatten(1)],1)
                        results[n]['features'][offset:offset+len(batch)]=desc.cpu().numpy().astype(np.float16)
                        results[n]['probs'][offset:offset+len(batch)]=z.float().sigmoid().cpu().numpy()
                    offset+=len(batch);batch=[]
                    if offset%2400==0 or offset==len(rows):print(split,offset,'/',len(rows),round(offset/(time.perf_counter()-start),1),'img/s',flush=True)
            for n in names:
                file=out/f'{n}_{split}.npz'
                np.savez(file,**results[n],sid=np.array([r['Study_id'] for r in rows]),subjects=np.array([r['Subject_id'] for r in rows]))
                source=dict(checkpoint=str(specs[n]),sha256=hashlib.sha256(specs[n].read_bytes()).hexdigest(),split=split,size=320,rows=len(rows),feature_blocks={'raw_gap':[0,768],'normalized_gap':[768,1536],'s2gap':[1536,1920],'s2reg':[1920,3456]},preprocessing='native JPEG DCT scale target320; INTER_LINEAR resize; three-channel ImageNet normalization',precision='fp16 weights channels_last, fp16 feature cache')
                file.with_suffix('.json').write_text(json.dumps(source,indent=2),encoding='utf-8')
                print('SAVED',file,flush=True)
    finally:
        for h in hooks:h.remove()


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
