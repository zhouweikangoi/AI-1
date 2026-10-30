"""Upload only the two frozen submission25322 checkpoints to a GitHub Release."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'zhouweikangoi/AI-1'
API = 'https://api.github.com/repos/' + REPO


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights-root', type=Path, required=True)
    args = ap.parse_args()
    directory = ROOT / 'runs/submissions/25322'
    m = json.loads((directory / 'manifest.json').read_text('utf-8'))
    assert sha(ROOT / m['submission']['path']) == m['submission']['sha256']
    for member in m['ensemble']['members']:
        assert sha(args.weights_root / member['checkpoint']) == member['sha256']
    credential = subprocess.run(['git', 'credential', 'fill'],
        input='protocol=https\nhost=github.com\n\n', capture_output=True, text=True, check=True)
    values = dict(s.split('=', 1) for s in credential.stdout.splitlines() if '=' in s)
    token = values.get('password')
    assert token, 'GitHub credential unavailable'
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'AI-1-submission25322'}

    def request(url, method='GET', payload=None, binary=False):
        assert urllib.parse.urlparse(url).hostname in ['api.github.com', 'uploads.github.com']
        h = dict(headers)
        if binary:
            h['Content-Type'] = 'application/octet-stream'
        elif payload is not None:
            h['Content-Type'] = 'application/json'
            payload = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=payload, headers=h, method=method)
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)

    tag = m['release']['tag']
    try:
        release = request(API + '/releases/tags/' + tag)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        body = ('Submission25322: submission_best_local.csv, user-reported score76.22 (AUC0.7622).\n\n'
                'Frozen B0@224 + ConvNeXt-Tiny@320, equal sigmoid-probability mean then Study mean; '
                'raw JPEG batch1 CUDA FP16, no TTA. Official-valid AUC0.8100250622749824.\n\n'
                'Exact full CSV SHA256 reproduced: ' + m['submission']['sha256'] + '\n\n'
                'Weights must be restored to the member checkpoint paths alongside their meta.json in git. '
                'See runs/submissions/25322/manifest.json and the submission25322 report in the repository.\n\n'
                'No leaderboard submission is performed by this release.')
        release = request(API + '/releases', method='POST', payload=dict(
            tag_name=tag, target_commitish='main', name='提交25322原始权重（线上76.22）',
            body=body, draft=False, prerelease=True))
        print('CREATED', release['html_url'], flush=True)
    assets = {a['name']: a for a in request(API + f'/releases/{release["id"]}/assets?per_page=100')}
    verified = []
    for member in m['ensemble']['members']:
        name = member['release_asset']
        if name in assets:
            asset = assets[name]
        else:
            path = args.weights_root / member['checkpoint']
            print('UPLOAD', name, path.stat().st_size, flush=True)
            url = release['upload_url'].split('{', 1)[0] + '?' + urllib.parse.urlencode({'name': name})
            asset = request(url, method='POST', payload=path.read_bytes(), binary=True)
        assert asset['state'] == 'uploaded'
        assert asset['size'] == member['bytes']
        assert asset.get('digest') == 'sha256:' + member['sha256'], 'Server digest differs/missing'
        verified.append({k: asset[k] for k in ['id', 'name', 'size', 'state', 'digest', 'browser_download_url']})
        print('VERIFIED', name, asset['digest'], flush=True)
    receipt = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   repository=REPO, release_id=release['id'], tag=tag, url=release['html_url'],
                   verification='GitHub server digest and size equal local frozen checkpoint SHA256 and bytes',
                   assets=verified)
    (directory / 'release_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('DONE', release['html_url'], flush=True)


if __name__ == '__main__':
    main()
