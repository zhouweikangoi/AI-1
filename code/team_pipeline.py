"""One fixed inference implementation shared by team_predict and team_cost."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("NCCCU_ROOT", str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from scipy.special import expit

import data as D
try:
    import small_predict as P  # packaged helper; official predict.py is the team entry
except ModuleNotFoundError as exc:
    if exc.name != 'small_predict':
        raise
    import predict as P
import spatial
from peer_models import load_peer, peer_forward, decode_gray_many


class TeamPipeline:
    def __init__(self, config):
        self.path=Path(config).resolve();self.root=self.path.parent
        self.config=json.loads(self.path.read_text(encoding='utf-8'))
        torch.backends.cudnn.benchmark=False
        self.small=None
        self.small_size=int((self.config.get('small') or {}).get('size',640))
        if self.config.get('small'):
            s=self.config['small']
            self.small,_=P.load_model(self.resolve(s['checkpoint']),'cuda',fp16=True,nhwc=True)
            self.dual=P.load_dual(self.resolve(s['dual']),.2)
            self.conditional=P.load_conditional(self.resolve(s['conditional']))
            self.spatial=P.load_spatial(self.resolve(s['spatial']))
        self.peers={}
        for s in self.config['peers']:
            arch=s.get('architecture','convnext_tiny')
            self.peers[s['name']]=dict(model=load_peer(self.resolve(s['checkpoint']),architecture=arch),size=int(s['size']),architecture=arch)
            if s.get('readout'):
                self.peers[s['name']]['readout']=dict(np.load(self.resolve(s['readout'])))
        self.weights=self.config['weights']
        assert set(self.weights)==set(self.peers)|({'small'} if self.small is not None else set())
        assert abs(sum(self.weights.values())-1)<1e-9

    def resolve(self,p):
        return self.root/Path(p)

    @torch.inference_mode()
    def infer_image(self,path,view='',orient=''):
        sizes=[s['size'] for s in self.peers.values()]+([self.small_size] if self.small is not None else [])
        images=decode_gray_many(path,sizes)
        packet={}
        if self.small is not None:
            gray=cv2.resize(images[self.small_size],(self.small_size,self.small_size),interpolation=cv2.INTER_AREA)
            x=P.to_input(gray,'cuda').half().to(memory_format=torch.channels_last)
            vi=torch.tensor([D.view_index(view)],device='cuda');oi=torch.tensor([D.orient_index(orient)],device='cuda')
            tok=self.small.features(x)
            z=self.small.head(tok)+self.small.meta_bias(torch.cat([self.small.view_emb(vi),self.small.ori_emb(oi)],dim=-1))
            packet['small']=z.float().sigmoid().cpu().numpy()[0]
            packet['small_gap']=tok.mean(1,dtype=torch.float32).cpu().numpy()[0].astype(np.float64)
            packet['small_s2']=spatial.stage2_vector(self.small._tap['s2']).cpu().numpy()[0].astype(np.float64)
        for n,s in self.peers.items():
            clip='eva' in str(s.get('architecture',''))
            out=peer_forward(s['model'],images[s['size']],s['size'],features='s2gap' if 'readout' in s else False,clip=clip)
            if 'readout' in s:packet[n],packet[n+'_feature']=out
            else:packet[n]=out
        return packet

    def aggregate(self,packets,views,orients,return_branches=False):
        branches={}
        for n in self.weights:
            p=np.mean([v[n] for v in packets],axis=0,dtype=np.float64)
            if n=='small':
                x=np.mean([v['small_gap'] for v in packets],axis=0,dtype=np.float64)
                s2=np.mean([v['small_s2'] for v in packets],axis=0,dtype=np.float64)
                p=self.spatial(self.conditional(self.dual(p,x),x,P.metadata_vector(views,orients)),s2)
            elif 'readout' in self.peers[n]:
                w=self.peers[n]['readout'];x=np.mean([v[n+'_feature'] for v in packets],axis=0,dtype=np.float64)
                q=expit(x@w['coef'].T+w['intercept']);share=float(w['share'])
                p=(1-share)*p+share*q
            branches[n]=p
        out=sum(self.weights[n]*p for n,p in branches.items())
        return (out,branches) if return_branches else out
