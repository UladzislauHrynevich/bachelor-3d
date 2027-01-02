# Izba: MCMC (1,5 mil.) na pózach ALIKED, všetky snímky, seed 0 a 1; testovacích 33 pohľadov je rovnakých ako v sériách X a Y
import glob, os, subprocess, sys
W, IN, TMP = (os.environ.get(k, v) for k, v in (('W', '/kaggle/working'), ('IN', '/kaggle/input'), ('TMP_DIR', '/kaggle/temp')))
REPO, COMMIT = f'{TMP}/bachelor-3d', '9c60c9f'
os.makedirs(TMP, exist_ok=True)

def sh(command):
    subprocess.run(['bash', '-eo', 'pipefail', '-c', command], check=True)

if not os.path.isdir(REPO):
    sh(f'git clone -q https://github.com/UladzislauHrynevich/bachelor-3d.git {REPO} && git -C {REPO} checkout -q {COMMIT}')
found = glob.glob(f'{IN}/**/mask/sparse_default/0', recursive=True)
new = [p for p in found if 'aliked' in p]
old = [p for p in found if 'aliked' not in p]
print('POSES', new, old)
assert len(new) == 1 and len(old) == 1, found
frames = sorted(glob.glob(f'{IN}/**/vid_35ff98e6_f*.jpg', recursive=True))
IMAGES = os.path.dirname(frames[0])
sh('nvidia-smi --query-gpu=index,name --format=csv || true')
sh(f"{os.environ.get('PIP', sys.executable + ' -m pip')} install -q gsplat==1.5.3 pycolmap==4.2.1")
# testovacie mená = každá 8. registrovaná snímka rekonštrukcie SIFT; pycolmap v samostatnom procese
sh(f"""{sys.executable} - <<'P'
import pycolmap
names = lambda p: sorted(i.name for i in pycolmap.Reconstruction(p).images.values())
a, b = names('{old[0]}'), names('{new[0]}')
t = a[::8]
missing = [n for n in t if n not in b]
print('SIFT', len(a), 'ALIKED', len(b), 'TEST', len(t), 'MISSING', missing, 'LOST', [n for n in a if n not in b])
assert len(a) == 261 and len(t) == 33 and len(missing) <= 3
open('{TMP}/test_names.txt', 'w').write('\\n'.join(t))
P""")
path = f'{REPO}/gpu/train_3dgs.py'
code = open(path).read()
line = 'test_idx = set(range(0, len(items), 8))'
assert code.count(line) == 1
open(path, 'w').write(code.replace(line, f"test_idx = {{i for i, d in enumerate(items) if d['name'] in set(open('{TMP}/test_names.txt').read().split())}}"))
open(f'{TMP}/go.py', 'w').write(f"""import sys
sys.path.insert(0, '{REPO}/gpu')
import run_room
run_room.SERIES['X'] = [(f'expXM_mcmc_all_s{{s}}', s, 0, *run_room.CANDIDATES['mcmc']) for s in (0, 1)]
run_room.main('X', '{new[0]}', '{IMAGES}', '{W}')
""")
os.environ['UNDISTORT_DIR'] = f'{TMP}/undistorted'
os.environ['LIMIT_H'] = '3'
sh(f'{sys.executable} -u {TMP}/go.py')
