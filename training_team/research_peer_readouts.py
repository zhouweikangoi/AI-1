"""Transfer shrinkage/spatial readouts to Tiny, selecting on a held-out backbone."""
from __future__ import annotations

import json
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import config as C
import data as D
import metrics as M
from research_team_transfer import OUT


CHOICES={
    'normalized_balanced':dict(span=(768,1536),reg=.03,weight='balanced'),
    'normalized_pos5':dict(span=(768,1536),reg=.03,weight='pos5'),
    's2gap_balanced':dict(span=(1536,1920),reg=.01,weight='balanced'),
    's2reg_balanced':dict(span=(1920,3456),reg=.01,weight='balanced'),
}


def table(name,split):
    a=np.load(OUT/f'tiny_features/{name}_{split}.npz');m=D.load_meta(split)
    assert np.array_equal(a['sid'],np.array(m['study_ids']))
    sid,first,inv=np.unique(a['sid'],return_index=True,return_inverse=True)
    counts=np.bincount(inv)
    x=np.zeros((len(sid),3456),dtype=np.float32)
    p=np.zeros((len(sid),10),dtype=np.float64)
    np.add.at(x,inv,a['features'].astype(np.float32));x/=counts[:,None]
    np.add.at(p,inv,a['probs']);p/=counts[:,None]
    return dict(x=x,p=p,y=D.parse_labels(m['labels'])[first],sid=sid,subjects=np.array(m['subject_ids'])[first],inv=inv)


def fit(x,y,choice):
    lo,hi=choice['span']; sc=StandardScaler().fit(x[:,lo:hi]); xx=sc.transform(x[:,lo:hi])
    coef=np.zeros((10,hi-lo));ic=np.zeros(10)
    for c in range(10):
        if choice['weight']=='balanced':w='balanced'
        else:
            pos=y[:,c].sum();neg=len(y)-pos;r=min(5.,neg/pos);norm=len(y)/(neg+r*pos);w={0:float(norm),1:float(r*norm)}
        lr=LogisticRegression(C=choice['reg'],class_weight=w,max_iter=1500,solver='liblinear',tol=1e-5)
        lr.fit(xx,y[:,c]);coef[c]=lr.coef_[0]/sc.scale_;ic[c]=lr.intercept_[0]-coef[c]@sc.mean_
    return coef,ic


def run():
    t=table('cv0','train'); folds=np.load(C.WORK/'research/teammates_ai1_snapshot/runs/cv/fold0.npz')
    hold_image=np.zeros(len(t['inv']),dtype=bool);hold_image[folds['valid_rows']]=True
    hold=np.zeros(len(t['sid']),dtype=bool);hold[t['inv'][hold_image]]=True
    assert not np.any(hold[t['inv'][folds['train_rows']]])
    scores={};preds={};base=t['p'][hold];y=t['y'][hold]
    print('CV_SOURCE','studies',int(hold.sum()),'base',M.macro_auc(y,base),flush=True)
    for name,ch in CHOICES.items():
        coef,ic=fit(t['x'][~hold],t['y'][~hold],ch);lo,hi=ch['span']
        q=expit(t['x'][hold,lo:hi]@coef.T+ic);p=.9*base+.1*q
        scores[name]=dict(alone=M.macro_auc(y,q),fused=M.macro_auc(y,p),delta=M.macro_auc(y,p)-M.macro_auc(y,base))
        preds[name]=p;print(name,scores[name],flush=True)
    selected=max(scores,key=lambda n:scores[n]['fused']);ch=CHOICES[selected]
    report=dict(selection_source='cv_v7_fold0 backbone, patient-disjoint 5-fold split 0; not V72 full-train features',selection=scores,selected=selected,choice=ch)
    np.savez_compressed(OUT/'peer_readout_fold_predictions.npz',**preds,base=base,y=y,sid=t['sid'][hold],subjects=t['subjects'][hold])
    del t
    train,valid=table('v72','train'),table('v72','valid')
    coef,ic=fit(train['x'],train['y'],ch);lo,hi=ch['span'];q=expit(valid['x'][:,lo:hi]@coef.T+ic)
    weights=np.zeros((10,3456));weights[:,lo:hi]=coef
    np.savez_compressed(OUT/'peer_readout_parameters.npz',coef=weights,intercept=ic,share=.1)
    vp=.9*valid['p']+.1*q
    orig=np.load(OUT/'native_inputs_v72_a_valid_predictions.npz');assert np.array_equal(orig['sid'],valid['sid'])
    report['valid']=dict(base=M.macro_auc(valid['y'],valid['p']),candidate=M.macro_auc(valid['y'],vp),delta=M.macro_auc(valid['y'],vp)-M.macro_auc(valid['y'],valid['p']),per_class_delta=(M.per_class_auc(valid['y'],vp)-M.per_class_auc(valid['y'],valid['p'])).tolist())
    report['valid_heterogeneous_cache']=dict(two=M.macro_auc(valid['y'],.5*orig['current']+.5*vp),three=M.macro_auc(valid['y'],(orig['current']+orig['A_s22']+vp)/3))
    np.savez_compressed(OUT/'peer_readout_valid_predictions.npz',probe=q,peer_augmented=vp,y=valid['y'],sid=valid['sid'])
    (OUT/'peer_readout_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['valid']),flush=True);print('HETEROGENEOUS',report['valid_heterogeneous_cache'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
