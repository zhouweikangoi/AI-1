"""Portable refit of the final Tiny S2 readout from official training images."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys

# Works both in src/ and in a candidate package's training_team/ directory.
package_code=Path(__file__).resolve().parents[1]/'code'
if package_code.exists():sys.path.insert(0,str(package_code))

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from peer_models import load_peer,decode_gray,MEAN,STD


def run(a):
    root=Path(a.data_root)
    rows=[]
    for sp in a.splits:
        for r in csv.DictReader(open(root/f'{sp}.csv',newline='',encoding='utf-8')):
            r['_split']=sp
            rows.append(r)
    print('refit source:',{sp:sum(1 for r in rows if r['_split']==sp) for sp in a.splits})
    model=load_peer(a.checkpoint);early=model.features[:6];features=np.zeros((len(rows),384),np.float16)
    def decode(r):
        p=root/r['_split']/r['Subject_id']/r['Study_id']/(r['Dicom_id']+'.jpg')
        return cv2.resize(decode_gray(p,320),(320,320),interpolation=cv2.INTER_LINEAR)
    with ThreadPoolExecutor(max_workers=6) as ex,torch.inference_mode():
        for start in range(0,len(rows),a.batch):
            batch=np.stack(list(ex.map(decode,rows[start:start+a.batch])))
            x=torch.from_numpy(batch).unsqueeze(1).repeat(1,3,1,1).float().div_(255)
            x.sub_(MEAN[None]).div_(STD[None]);x=x.cuda().half().to(memory_format=torch.channels_last)
            features[start:start+len(batch)]=early(x).float().mean((2,3)).half().cpu().numpy()
    sid,first,inv=np.unique([r['Study_id'] for r in rows],return_index=True,return_inverse=True)
    xx=np.zeros((len(sid),384),np.float32);np.add.at(xx,inv,features.astype(np.float32));xx/=np.bincount(inv)[:,None]
    yy=np.zeros((len(sid),10))
    for i,j in enumerate(first):
        for c in rows[j]['Predict_class'].split(';'):
            if c.strip():yy[i,int(c)-1]=1
    sc=StandardScaler().fit(xx);x=sc.transform(xx);coef=np.zeros((10,384));ic=np.zeros(10)
    for c in range(10):
        lr=LogisticRegression(C=.01,class_weight='balanced',solver='liblinear',max_iter=1500,tol=1e-5)
        lr.fit(x,yy[:,c]);coef[c]=lr.coef_[0]/sc.scale_;ic[c]=lr.intercept_[0]-coef[c]@sc.mean_
    np.savez_compressed(a.out,coef=coef,intercept=ic,share=.1)
    print('Fitted on official', '+'.join(a.splits)+':',len(rows),'images,',len(sid),'studies ->',a.out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--data-root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--batch',type=int,default=24);ap.add_argument('--splits',nargs='+',default=['train']);a=ap.parse_args()
    with threadpool_limits(limits=4):run(a)
