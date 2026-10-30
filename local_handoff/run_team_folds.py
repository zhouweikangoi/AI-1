"""Run pinned, unmodified team fold3/4 protocol and prepare an auditable handoff."""
import datetime
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'local_handoff'))
from preflight import sha,COMMIT,SOURCES
from data import parse_labels
from metrics import aggregate_study,macro_auc

D=ROOT/'local_handoff'
ORIGINAL=Path('D:/Contests/ncccu/人工智能挑战赛')
DELIVERY=ORIGINAL/'runs/team_cv_handoff_55d70b3'


def run_logged(cmd,path):
    if path.exists():raise FileExistsError(path)
    with path.open('x',encoding='utf-8') as log:
        log.write(subprocess.list2cmdline(cmd)+'\n');log.flush()
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'PYTHONIOENCODING':'utf-8'})


def prepare():
    audit=json.loads((D/'preflight.json').read_text('utf-8'))
    for p,digest in audit['sources'].items():assert sha(ROOT/p)==digest,p
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==COMMIT
    path=D/'plan.json'
    if path.exists():
        plan=json.loads(path.read_text('utf-8'))
        assert plan['source_sha256']==audit['sources']
        assert plan['runner_sha256']==sha(__file__)
        return plan
    commands=[]
    for fold in [3,4]:
        tag=f'cv_v7_fold{fold}'
        assert not (ROOT/'runs'/tag).exists()
        assert not (ROOT/f'runs/cv/oof_fold{fold}.npz').exists()
        train=[sys.executable,'-u','code/train.py','--model','convnext_tiny','--img-size','320',
            '--batch-size','16','--epochs','10','--warmup-epochs','1','--lr','2e-4','--weight-decay','1e-3',
            '--pos-weight','auto','--pos-weight-cap','5','--dropout','0.15','--pretrained',
            '--select-by','auc','--pack','data/pack320','--workers','0','--seed','42',
            '--fold',f'runs/cv/fold{fold}.npz','--tag',tag]
        predict=[sys.executable,'-u','tools/predict_oof.py','--fold',f'runs/cv/fold{fold}.npz',
            '--ckpt',f'runs/{tag}/best.pt','--out',f'runs/cv/oof_fold{fold}.npz']
        commands.append(dict(fold=fold,tag=tag,train=train,predict=predict))
    original_sources={str(p.relative_to(ORIGINAL)):sha(p) for p in [ORIGINAL/'code'/name
                      for name in ['train.py','data.py','model.py','raw_validation.py']]}
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),commit=COMMIT,
              worktree=str(ROOT),python=sys.executable,commands=commands,source_sha256=audit['sources'],
              runner_sha256=sha(__file__),preflight_sha256=sha(D/'preflight.json'),
              pretrain=audit['pretrain'],pack=audit['pack'],folds=audit['folds'],
              environment=dict(python=audit['python'],versions=audit['versions'],cuda=audit['cuda_build'],
                               differences=audit['environment_difference']),
              original_workspace_sources=original_sources,
              policy='Exact team code and hyperparameters, no score-based exclusions, no leaderboard submission or automatic messaging. Best selected on fold validation as team baseline; OOF is development evaluation with selection optimism.')
    with path.open('x',encoding='utf-8') as f:json.dump(plan,f,indent=2)
    return plan


def validate_oof(fold,path,idx,meta=None):
    z=np.load(path,allow_pickle=False)
    expected=np.load(ROOT/f'runs/cv/fold{fold}.npz',allow_pickle=False)['valid_rows']
    assert set(['sid','y','p','rows'])<=set(z.files)
    assert np.array_equal(z['rows'],expected)
    source=idx.iloc[expected]
    assert np.array_equal(z['sid'],source.Study_id.to_numpy())
    y=np.stack([parse_labels(v) for v in source.Predict_class])
    assert np.array_equal(z['y'],y)
    assert z['p'].shape==y.shape and np.isfinite(z['p']).all()
    assert (z['p']>=0).all() and (z['p']<=1).all()
    ys,ps=aggregate_study(y,z['p'],z['sid'])
    auc,per=macro_auc(ys,ps)
    result=dict(fold=fold,raw_oof_auc=auc,per_class=per,images=len(y),studies=len(ys),
                patients=source.Subject_id.nunique(),oof_sha256=sha(path),rows_and_labels_verified=True)
    if meta is not None:
        delta=auc-meta['best_auc']
        result.update(pack_selected_auc=meta['best_auc'],best_epoch=meta['best_epoch'],
                      raw_minus_pack=delta,raw_pack_gap_within_0_003=abs(delta)<=.003,
                      score_in_document_reference_band=.785<=auc<=.820,
                      training_validation_seconds=sum(v['sec'] for v in meta['history']))
    return result


def package(plan):
    DELIVERY.mkdir(parents=True,exist_ok=True)
    idx=pd.read_csv(ROOT/'data/pack320/train_index.csv',dtype=str).fillna('')
    probabilities=np.empty((len(idx),10),np.float32);labels=np.empty_like(probabilities)
    subjects=idx.Subject_id.to_numpy(dtype=str);sids=idx.Study_id.to_numpy(dtype=str)
    assigned=np.zeros(len(idx),np.int16);fold_id=np.full(len(idx),-1,np.int8);scores=[]
    for fold in range(5):
        path=ROOT/f'runs/cv/oof_fold{fold}.npz'
        meta=None
        if fold in [3,4]:meta=json.loads((ROOT/f'runs/cv_v7_fold{fold}/meta.json').read_text('utf-8'))
        scores.append(validate_oof(fold,path,idx,meta))
        z=np.load(path,allow_pickle=False);rows=z['rows']
        assert not assigned[rows].any();assigned[rows]+=1;fold_id[rows]=fold
        probabilities[rows]=z['p'];labels[rows]=z['y']
    assert (assigned==1).all()
    assert idx.assign(fold=fold_id).groupby('Subject_id').fold.nunique().max()==1
    ys,ps=aggregate_study(labels,probabilities,sids)
    pooled,per=macro_auc(ys,ps)
    np.savez_compressed(D/'oof_all5.npz',rows=np.arange(len(idx)),sid=sids,subject=subjects,
                        y=labels,p=probabilities,fold=fold_id)
    summary=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),commit=COMMIT,
        fold_scores=scores,pooled_oof_auc=pooled,mean_fold_auc=float(np.mean([v['raw_oof_auc'] for v in scores])),
        pooled_per_class=per,images=len(idx),studies=len(ys),patients=len(set(subjects)),
        row_coverage_exactly_once=True,patient_fold_disjoint=True,
        caveats=['Each fold selected best epoch on the same fold; development OOF has model-selection optimism.',
                 'Cross-fold probability scales can differ. Pooled AUC and mean per-fold AUC are both reported.',
                 'No fixed 35x precision or 0.001 resolution guarantee; future candidate comparisons need patient-paired uncertainty.',
                 'CUDA13.0/Python3.10.20 differs from teammate CUDA12.6/Python3.10.11; remaining specified core library releases aligned.'])
    (D/'fivefold_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    required=[]
    for fold in [3,4]:
        required += [f'runs/cv_v7_fold{fold}/meta.json',f'runs/cv/oof_fold{fold}.npz']
        target=DELIVERY/f'models/fold{fold}';target.mkdir(parents=True,exist_ok=True)
        for name in ['best.pt','meta.json']:
            shutil.copy2(ROOT/f'runs/cv_v7_fold{fold}'/name,target/name)
    audit_files=['local_handoff/preflight.json','local_handoff/selfcheck.log','local_handoff/requirements.lock.txt',
                 'local_handoff/plan.json','local_handoff/fivefold_summary.json']
    audit_files += [f'local_handoff/fold{fold}_{step}.log' for fold in [3,4] for step in ['train','predict']]
    receipt=dict(commit=COMMIT,files={p:dict(sha256=sha(ROOT/p),bytes=(ROOT/p).stat().st_size) for p in required+audit_files},
                 local_optional_weights={f'fold{f}':dict(path=str(DELIVERY/f'models/fold{f}/best.pt'),
                     sha256=sha(DELIVERY/f'models/fold{f}/best.pt')) for f in [3,4]})
    (D/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    README=['# fold3/fold4交接包',f'\n固定提交：{COMMIT}',
        '\n按团队原始代码与指定超参数完成两折，各10轮，batch16，seed42。源代码未修改。',
        '\n必需文件保持仓库相对路径：两份meta.json、两份oof_foldN.npz。额外附环境、自检、日志、SHA及五折汇总。',
        '\n环境：Python3.10.20、torch2.14.0+cu130、torchvision0.29.0+cu130、numpy1.26.4、pandas2.3.3、OpenCV4.10.0、Pillow12.3.0、sklearn1.7.2。',
        '\n与队友差异为Python补丁版本及CUDA构建，CUDA13适配RTX5060；未改已有PyCharm环境。',
        '\n原始selfcheck仅报告缺少本任务不用的test.npy（交接说明§4明确不需要）；保留原始日志。训练环境、train数据、折文件检查通过，另核验索引/患者无交集、OOF行号标签、概率范围、完整覆盖与来源SHA。',
        '\nOOF沿用团队best-epoch选择协议，因此属于开发评估，存在选优偏差；不宣称独立外部测试或固定统计分辨率。',
        '\n未上传排行榜、未向他人发送消息或自动push。best.pt保存在本机独立models目录，未放入小交接ZIP。',
        '\n| fold | pack选优AUC | 原图OOF AUC | 原图减pack | 最佳轮次 |',
        '|---|---:|---:|---:|---:|']
    for s in scores[3:]:README.append(f"| {s['fold']} | {s['pack_selected_auc']:.6f} | {s['raw_oof_auc']:.6f} | {s['raw_minus_pack']:+.6f} | {s['best_epoch']} |")
    README += [f"\n五折拼接AUC：{pooled:.6f}；逐折AUC算术平均：{summary['mean_fold_auc']:.6f}。",'\n所有分数均按真实结果保留，未按验收区间筛除任何折。']
    (D/'README.md').write_text('\n'.join(README)+'\n',encoding='utf-8')
    zip_path=DELIVERY/'team_fold34_handoff.zip'
    if zip_path.exists():raise FileExistsError(zip_path)
    bundle_files=required+audit_files+['local_handoff/receipt.json','local_handoff/README.md']
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in bundle_files:z.write(ROOT/p,arcname=p)
    for p in required+audit_files+['local_handoff/README.md','local_handoff/receipt.json','local_handoff/oof_all5.npz']:
        target=DELIVERY/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        for p in bundle_files:
            import hashlib
            assert hashlib.sha256(z.read(p)).hexdigest()==sha(ROOT/p)
    for p,digest in plan['original_workspace_sources'].items():assert sha(ORIGINAL/p)==digest,p
    subprocess.run(['git','diff','--exit-code'],check=True,capture_output=True)
    completion=dict(status='Both team folds trained, raw OOF verified and delivery ZIP prepared',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),zip=str(zip_path),zip_sha256=sha(zip_path),
        zip_bytes=zip_path.stat().st_size,commit=COMMIT,worktree=str(ROOT),
        original_workspace_sources_unchanged=True,tracked_team_sources_unchanged=True,
        leaderboard_submitted=False,messages_sent=False,fold3=scores[3],fold4=scores[4],fivefold_summary=summary)
    (DELIVERY/'completion.json').write_text(json.dumps(completion,indent=2),encoding='utf-8')
    print(json.dumps(completion,indent=2),flush=True)


def main():
    os.chdir(ROOT);D.mkdir(exist_ok=True)
    plan=prepare()
    for c in plan['commands']:
        for p,digest in plan['source_sha256'].items():assert sha(ROOT/p)==digest,p
        assert sha(plan['pretrain']['path'])==plan['pretrain']['sha256']
        directory=ROOT/'runs'/c['tag']
        if directory.exists():
            meta=json.loads((directory/'meta.json').read_text('utf-8'))
            assert len(meta['history'])==10 and (directory/'best.pt').is_file(),'Partial run; refusing overwrite'
            print('REUSE completed',c['tag'],flush=True)
        else:
            print('TRAIN START',c['fold'],flush=True)
            run_logged(c['train'],D/f'fold{c["fold"]}_train.log')
            print('TRAIN DONE',c['fold'],flush=True)
        if not (ROOT/f'runs/cv/oof_fold{c["fold"]}.npz').exists():
            print('RAW OOF START',c['fold'],flush=True)
            run_logged(c['predict'],D/f'fold{c["fold"]}_predict.log')
            print('RAW OOF DONE',c['fold'],flush=True)
        idx=pd.read_csv(ROOT/'data/pack320/train_index.csv',dtype=str).fillna('')
        meta=json.loads((directory/'meta.json').read_text('utf-8'))
        check=validate_oof(c['fold'],ROOT/f'runs/cv/oof_fold{c["fold"]}.npz',idx,meta)
        (D/f'fold{c["fold"]}_audit.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
        print('FOLD AUDIT',json.dumps(check),flush=True)
    package(plan)


if __name__=='__main__':main()
