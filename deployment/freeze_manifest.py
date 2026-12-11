	#!/usr/bin/env python3
"""
Freeze manifest - records exactly what is deployed on one device, so results can be tied to it.
Standard library only; runs on Ubuntu (py3.12), Raspberry Pi (py3.13) and PYNQ (py3.6).

  python3 freeze_manifest.py --role ubuntu              # writes manifest_<hostname>.json
  python3 freeze_manifest.py --role pi --artifact ~/soil_npk/models/npk_n_fold1.onnx ...
  python3 freeze_manifest.py --compare manifest_a.json manifest_b.json manifest_c.json

Role defaults are best guesses of your paths: anything not found is printed as MISSING, so fix the
list with --artifact (repeatable) rather than trusting the defaults.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
import warnings

warnings.filterwarnings('ignore')
H = os.path.expanduser('~')
ROLE_DEFAULTS = {
    'ubuntu': [
        H + '/Soil_NPK/fyp_env/FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt',
        H + '/Soil_NPK/fyp_env/onnx_export/npk_fold1_deployment_bundle.joblib',
        H + '/Soil_NPK/fyp_env/onnx_export/npk_n_fold1.onnx',
        H + '/Soil_NPK/fyp_env/onnx_export/npk_p_fold1.onnx',
        H + '/Soil_NPK/fyp_env/onnx_export/npk_k_fold1.onnx',
        H + '/Soil_NPK/fyp_env/train_cnn_v3_5_hardened.py',
        H + '/Soil_NPK/fyp_env/fpga_npk_integration.py',
    ],
    'pi': [
        H + '/soil_npk/npk_fold1_deployment_bundle.joblib',
        H + '/soil_npk/models/npk_n_fold1.onnx',
        H + '/soil_npk/models/npk_p_fold1.onnx',
        H + '/soil_npk/models/npk_k_fold1.onnx',
        H + '/soil_npk/inference_npk.py',
    ],
    'pynq': [
        '/home/xilinx/jupyter_notebooks/soil_npk/soil_npk.bit',
        '/home/xilinx/jupyter_notebooks/soil_npk/soil_npk.hwh',
        '/home/xilinx/jupyter_notebooks/soil_npk/npk_fold1_deployment_bundle.joblib',
    ],
}
# (label, distribution names to try)
PACKAGES = [('numpy', ['numpy']), ('scipy', ['scipy']), ('scikit-learn', ['scikit-learn']),
            ('joblib', ['joblib']), ('pandas', ['pandas']),
            ('onnxruntime', ['onnxruntime', 'onnxruntime-gpu']), ('torch', ['torch']),
            ('flask', ['flask']), ('streamlit', ['streamlit']), ('pynq', ['pynq'])]
MUST_MATCH_PKGS = ['numpy', 'scipy', 'scikit-learn', 'joblib', 'onnxruntime']


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dist_version(names):
    for n in names:
        try:
            from importlib import metadata
            return metadata.version(n)
        except Exception:
            pass
        try:
            import pkg_resources
            return pkg_resources.get_distribution(n).version
        except Exception:
            pass
    return None


def read_first(path):
    try:
        with open(path, 'rb') as f:
            return f.read().replace(b'\x00', b'').decode('utf-8', 'replace').strip()
    except Exception:
        return None


def meminfo_mb():
    out = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                k, _, v = line.partition(':')
                if k in ('MemTotal', 'MemAvailable'):
                    out[k] = round(int(v.split()[0]) / 1024.0, 1)
    except Exception:
        pass
    return out


def build_manifest(role, artifacts):
    files = []
    for p in artifacts:
        p = os.path.expanduser(p)
        if os.path.isfile(p):
            files.append({'path': p, 'name': os.path.basename(p), 'size_bytes': os.path.getsize(p),
                          'sha256': sha256_of(p),
                          'mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(p)))})
        else:
            files.append({'path': p, 'name': os.path.basename(p), 'missing': True})
    return {'role': role, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'hostname': socket.gethostname(), 'platform': platform.platform(),
            'machine': platform.machine(), 'python': sys.version.split()[0],
            'board_model': read_first('/proc/device-tree/model'),
            'memory_mb': meminfo_mb(),
            'packages': {label: dist_version(names) for label, names in PACKAGES},
            'files': files}


def print_manifest(m):
    print('Role %s | host %s | %s | python %s' % (m['role'], m['hostname'], m['machine'], m['python']))
    if m.get('board_model'):
        print('Board:', m['board_model'])
    print('Memory (MB):', m['memory_mb'])
    for label, v in m['packages'].items():
        if v:
            print('  %-14s %s' % (label, v))
    for f in m['files']:
        if f.get('missing'):
            print('  MISSING  %s' % f['path'])
        else:
            print('  %s  %9d B  %s' % (f['sha256'][:12], f['size_bytes'], f['path']))


def compare(paths):
    ms = [json.load(open(p)) for p in paths]
    roles = [m['role'] for m in ms]
    print('Comparing:', ', '.join('%s(%s)' % (m['role'], m['hostname']) for m in ms))
    names = []
    for m in ms:
        for f in m['files']:
            if f['name'] not in names:
                names.append(f['name'])
    print('\nFiles (sha256 prefix per device)')
    bad = 0
    for n in names:
        cells, hashes = [], set()
        for m in ms:
            f = next((x for x in m['files'] if x['name'] == n), None)
            if f is None:
                cells.append('-')
            elif f.get('missing'):
                cells.append('MISSING')
            else:
                cells.append(f['sha256'][:12]); hashes.add(f['sha256'])
        present = [c for c in cells if c not in ('-', 'MISSING')]
        verdict = 'only on one device' if len(present) < 2 else ('identical' if len(hashes) == 1 else 'DIFFERENT')
        if verdict == 'DIFFERENT':
            bad += 1
        print('  %-42s %s   %s' % (n, '  '.join('%s=%s' % (r, c) for r, c in zip(roles, cells)), verdict))
    print('\nPackages that affect numerical results or unpickling')
    for label in MUST_MATCH_PKGS:
        vals = [m['packages'].get(label) for m in ms]
        flag = '' if len(set(v for v in vals if v)) <= 1 else '   <-- versions differ'
        print('  %-14s %s%s' % (label, '  '.join('%s=%s' % (r, v) for r, v in zip(roles, vals)), flag))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', choices=sorted(ROLE_DEFAULTS))
    ap.add_argument('--artifact', action='append', default=[])
    ap.add_argument('--out')
    ap.add_argument('--compare', nargs='+')
    a = ap.parse_args()
    if a.compare:
        sys.exit(1 if compare(a.compare) else 0)
    if not a.role:
        ap.error('--role is required unless --compare is used')
    m = build_manifest(a.role, a.artifact or ROLE_DEFAULTS[a.role])
    out = a.out or ('manifest_%s.json' % m['hostname'])
    with open(out, 'w') as f:
        json.dump(m, f, indent=2)
    print_manifest(m)
    print('\nWrote', out)


if __name__ == '__main__':
    main()
