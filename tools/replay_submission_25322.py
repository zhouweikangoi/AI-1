"""Replay the frozen submission 25322; never retrain or search configurations."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import numpy as np
import torch
from data import XrayDataset
from metrics import aggregate_study, macro_auc
from predict import load_models, predict_file_ens, run_inference


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['valid', 'test'], required=True)
    ap.add_argument('--weights-root', type=Path, default=ROOT,
                    help='Root containing runs/<member>/best.pt and meta.json')
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    manifest_path = ROOT / 'runs/submissions/25322/manifest.json'
    manifest = json.loads(manifest_path.read_text('utf-8'))
    assert torch.cuda.is_available(), 'Original submission used CUDA FP16'
    torch.set_num_threads(4)
    ckpts = []
    for member in manifest['ensemble']['members']:
        path = args.weights_root / member['checkpoint']
        assert sha(path) == member['sha256'], path
        actual = json.loads(path.with_name('meta.json').read_text('utf-8'))
        expected = json.loads((ROOT / member['metadata']).read_text('utf-8'))
        assert actual == expected, path.with_name('meta.json')
        ckpts.append(str(path))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = args.out_dir / 'input_manifest.json'
    if snapshot.exists():
        assert snapshot.read_bytes() == manifest_path.read_bytes(), 'Output directory belongs to another manifest'
    else:
        snapshot.write_bytes(manifest_path.read_bytes())
    report_path = args.out_dir / f'{args.split}_replay.json'
    assert not report_path.exists(), f'Refusing to overwrite {report_path}'
    report = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  split=args.split, manifest_sha256=sha(manifest_path),
                  gpu=torch.cuda.get_device_name(0), python=sys.version,
                  versions={n: importlib.metadata.version(n) for n in
                            ['torch', 'torchvision', 'numpy', 'pandas', 'opencv-python', 'scikit-learn']},
                  source_sha256={n: sha(ROOT / 'code' / n) for n in
                                 ['predict.py', 'data.py', 'model.py', 'metrics.py', 'xray_io.py']})
    spec = ','.join(ckpts)
    if args.split == 'test':
        path = args.out_dir / 'submission_25322_replay.csv'
        assert not path.exists(), f'Refusing to overwrite {path}'
        run_inference(spec, args.data_root, path, split='test', amp=True)
        report.update(csv_sha256=sha(path),
                      expected_csv_sha256=manifest['submission']['sha256'])
        report['exact_csv_match'] = report['csv_sha256'] == report['expected_csv_sha256']
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        assert report['exact_csv_match'], 'CSV differs; do not claim exact reproduction'
    else:
        models, sizes, metas, device = load_models(spec, amp=True)
        ds = XrayDataset(args.data_root, split='valid', size=max(sizes), train=False)
        assert len(ds.rows) == 1422
        p = np.empty((len(ds.rows), 10), np.float32)
        y = np.empty_like(p)
        sids = []
        for i, (relative, sid, label) in enumerate(ds.rows):
            p[i] = predict_file_ens(models, device, ds.img_root / relative, sizes, amp=True)
            y[i] = label
            sids.append(sid)
            if (i + 1) % 200 == 0 or i + 1 == len(ds.rows):
                print(f'valid {i+1}/{len(ds.rows)}', flush=True)
        ys, ps = aggregate_study(y, p, sids)
        study = np.array(list(dict.fromkeys(sids)))
        reference = np.load(ROOT / 'runs/submissions/25322/official_valid_predictions.npz', allow_pickle=False)
        order = {str(s): i for i, s in enumerate(study)}
        rows = np.array([order[str(s)] for s in reference['study']])
        assert np.array_equal(ys[rows], reference['y'])
        maximum = float(np.max(np.abs(ps[rows] - reference['p'])))
        auc, per_class = macro_auc(ys, ps)
        np.savez_compressed(args.out_dir / 'valid_predictions.npz', study=study, y=ys, p=ps)
        report.update(images=len(p), studies=len(ps), macro_auc=auc, per_class=per_class,
                      historical_macro_auc=manifest['local_validation']['macro_auc'],
                      max_probability_difference_from_historical=maximum,
                      historical_predictions_match_within_1e_6=maximum <= 1e-6)
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        assert maximum <= 1e-6, 'Historical probabilities differ; inspect environment/source'
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
