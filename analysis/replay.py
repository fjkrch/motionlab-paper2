"""Full archival replay in a new directory. No network, accelerator or original file edits.
python replay.py --archives PATH_TO_OUTPUTS --out NEW_DIRECTORY
Use --refit to train the 96 CPU affine models again. Default requires separately stored affine weights.
"""
from pathlib import Path
import os,subprocess,sys,shutil,argparse
p=argparse.ArgumentParser()
p.add_argument('--archives',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--refit',action='store_true')
a=p.parse_args()
base=Path(__file__).resolve().parent
dest=a.out.resolve()
z=a.archives.resolve()
if not z.is_dir():raise OSError(z)
if not a.refit and not all((base/'roots/results'/('affine_weights_%d.npz'%i)).is_file() for i in range(4)):
    raise FileNotFoundError('Model weights are excluded. To run an archival replay use --refit with the source archives and PyTorch.')
dest.mkdir(parents=True,exist_ok=False)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONUTF8='1')
def run(*args):subprocess.run([sys.executable,*args],cwd=dest,check=True)
for group in ['roots','noise','paired','early','sensor']:
    (dest/group).mkdir()
    for f in (base/group).glob('*.py'):shutil.copy2(f,dest/group/f.name)
for f in ['tabulate_paper.py','figures.py','check_results.py','map_claims.py']:
    shutil.copy2(base/f,dest/f)
for code,out in [('paired/paired.py','paired/tables'),('noise/noise.py','noise'),('sensor/applications.py','sensor/results'),('early/verify_early.py','early/results')]:
    run(code,'--archives',z,'--out',out)
from zipfile import ZipFile
import pandas as pd
with ZipFile(z/'MotionLab-Generalization-Evidence.zip') as arc:
    with arc.open('push/deliver/out/closed_episodes.csv') as f:
        pd.read_csv(f)[['reset','arm','success']].to_csv(dest/'sensor/results/pusht_outcomes.csv',index=False)
r='roots/results'
run('roots/root_control.py',z,'--out',r)
if a.refit:run('roots/matched.py',z,'--out',r,'--threads','2')
else:
    for f in ['affine_arms.csv','affine_qa.csv']+['affine_weights_%d.npz'%i for i in range(4)]:
        shutil.copy2(base/r/f,dest/r/f)
run('roots/compare.py','--out',r)
run('roots/sensitivity.py',z,'--out',r)
run('roots/oracle.py',z,'--out',r)
run('map_claims.py','--archives',z)
run('check_results.py')
run('tabulate_paper.py')
run('figures.py')
ref=pd.read_csv(base/'MotionLab_Evidence_Map_v5.csv')
now=pd.read_csv(dest/'MotionLab_Evidence_Map_v5.csv')
assert list(ref.claim_id)==list(now.claim_id)
diff=now.loc[ref.result_sha256!=now.result_sha256,'claim_id'].tolist()
print('Full replay finished. Claims with byte-level differences (timings and platform variation possible)',diff)

