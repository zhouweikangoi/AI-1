"""Read-only team checkout/data audit plus disposable training compatibility smoke."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from data import PackDataset,parse_labels
from model import build_model,replace_head
from train import seed_all

COMMIT='55d70b347301a2c9b2d1e13ac7adb9001f28237a'
SOURCES=['code/train.py','code/data.py','code/model.py','code/predict.py','code/metrics.py',
         'code/xray_io.py','tools/selfcheck.py','tools/predict_oof.py']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def main():
    os.chdir(ROOT);out=ROOT/'local_handoff';out.mkdir(exist_ok=True)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==COMMIT
    subprocess.run(['git','diff','--exit-code'],check=True,capture_output=True)
    for path in SOURCES:
        expected=subprocess.check_output(['git','show',f'{COMMIT}:{path}'])
        assert Path(path).read_bytes().replace(b'\r\n',b'\n')==expected.replace(b'\r\n',b'\n'),path
    idx=pd.read_csv('data/pack320/train_index.csv',dtype=str).fillna('')
    raw=pd.read_csv('data/raw/cxr_first/train.csv',dtype=str).fillna('')
    assert all(idx[k].equals(raw[k]) for k in ['Subject_id','Study_id','Predict_class'])
    pack=Path('data/pack320/train.npy');arr=np.load(pack,mmap_mode='r')
    assert arr.shape==(30344,320,320,3) and arr.dtype==np.uint8
    h=hashlib.sha256()
    with pack.open('rb') as f:h.update(f.read(2**20));f.seek(pack.stat().st_size-2**20);h.update(f.read(2**20))
    h.update(str(pack.stat().st_size).encode());fingerprint=h.hexdigest()[:16]
    assert fingerprint=='cb131e89088a231c'
    folds={};seen=set()
    for k in range(5):
        path=Path(f'runs/cv/fold{k}.npz');z=np.load(path,allow_pickle=False)
        tr,va=z['train_rows'],z['valid_rows']
        assert np.array_equal(np.sort(np.concatenate([tr,va])),np.arange(len(idx)))
        assert not set(tr)&set(va)
        train_patients=set(idx.iloc[tr].Subject_id);valid_patients=set(idx.iloc[va].Subject_id)
        assert not train_patients&valid_patients
        assert not seen&valid_patients;seen.update(valid_patients)
        folds[str(k)]=dict(fold_sha256=sha(path),train_images=len(tr),valid_images=len(va),
            train_studies=idx.iloc[tr].Study_id.nunique(),valid_studies=idx.iloc[va].Study_id.nunique(),
            train_patients=len(train_patients),valid_patients=len(valid_patients),
            patient_overlap=0,valid_rows_sha8=hashlib.sha1(np.ascontiguousarray(va).tobytes()).hexdigest()[:8])
    assert len(seen)==11055
    assert folds['3']['valid_rows_sha8']=='3386beb8' and folds['4']['valid_rows_sha8']=='849c1e57'
    assert folds['3']['valid_images']==6097 and folds['4']['valid_images']==6029
    versions={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','pandas','opencv-python','pillow','scikit-learn']}
    assert sys.version_info[:2]==(3,10)
    for package,expected in [('torch','2.14.0+cu130'),('torchvision','0.29.0+cu130'),('numpy','1.26.4'),
                            ('pandas','2.3.3'),('opencv-python','4.10.0.84'),('pillow','12.3.0'),('scikit-learn','1.7.2')]:
        assert versions[package]==expected,(package,versions[package])
    assert torch.cuda.is_available()
    log=subprocess.run([sys.executable,'tools/selfcheck.py'],capture_output=True,text=True,encoding='utf-8',
                       env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    (out/'selfcheck.log').write_text(log.stdout+log.stderr,encoding='utf-8')
    failures=[s.strip() for s in log.stdout.splitlines() if '[FAIL]' in s]
    expected_missing_test='[FAIL] 缺 data\\pack320\\test.npy'
    assert log.returncode==0 and failures in ([],[expected_missing_test]),log.stdout
    subprocess.run([sys.executable,'-m','pip','check'],check=True,capture_output=True)
    seed_all(42);torch.backends.cudnn.benchmark=True
    rows=np.load('runs/cv/fold3.npz')['train_rows']
    ds=PackDataset('data/pack320','train',320,train=True,row_subset=rows)
    assert len(ds)==24247 and ds.n_study==14811
    x=torch.stack([ds[i][0] for i in range(16)]).cuda()
    y=torch.stack([ds[i][1] for i in range(16)]).cuda()
    m=replace_head(build_model('convnext_tiny',True),'convnext_tiny',dropout=.15).cuda().train()
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda');losses=[]
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x),y)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(float(loss))
    torch.cuda.synchronize()
    pretrain=Path(torch.hub.get_dir())/'checkpoints/convnext_tiny-983f1562.pth'
    result=dict(commit=COMMIT,python=platform.python_version(),executable=sys.executable,versions=versions,
        gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(),
        cuda_build=torch.version.cuda,torch_cuda_arches=torch.cuda.get_arch_list(),
        environment_difference='Python3.10.20 vs documented3.10.11; CUDA13.0 vs teammate12.6. Core framework and data library release versions aligned; CUDA variant adjusted for RTX5060 as handoff permits.',
        sources={p:sha(p) for p in SOURCES},pack=dict(shape=list(arr.shape),dtype=str(arr.dtype),
            bytes=pack.stat().st_size,head_tail_size_fingerprint=fingerprint,sha256=sha(pack),index_sha256=sha('data/pack320/train_index.csv'),
            source_csv_sha256=sha('data/raw/cxr_first/train.csv')),
        folds=folds,pretrain=dict(path=str(pretrain),sha256=sha(pretrain)),
        smoke=dict(steps=3,finite_losses=losses,seconds=time.perf_counter()-start,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,weights_discarded=True),
        selfcheck=dict(original_script_unmodified=True,failures=failures,
            disposition='Only missing unused test.npy accepted per handoff section 4; all training/fold checks pass.' if failures else 'All checks pass'),
        test_usage='No test images or predictions used. Original selfcheck reports missing optional test.npy; not needed for train-only CV.')
    (out/'preflight.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (out/'requirements.lock.txt').write_text(freeze,encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
