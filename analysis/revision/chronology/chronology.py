"""Inspect local MotionLab records. Python 3.10+ and NumPy. No network or model runs."""
import csv, hashlib, io, json, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
def archive(stem):
    return ZipFile(root / ('MotionLab-' + stem + '.zip'))
g, a, b, p = map(archive, ['Generalization-Evidence','AD-A-E2','AD-B-E1-E2-F','Mechanism-Prediction'])
events = []
def sha(z,f):
    return hashlib.sha256(z.read(f)).hexdigest()
def check(z,f,h):
    assert sha(z,f)==h, (z.filename,f)
def read(z,f):
    return json.loads(z.read(f))
def event(z,f,k='utc'):
    r = read(z,f)
    events.append((r[k], Path(z.filename).name, f, k, sha(z,f)))
    return r
def table(name,cols,rows):
    with (dest/name).open('w',encoding='utf-8',newline='') as file:
        w=csv.writer(file)
        w.writerow(cols.split())
        w.writerows(rows)

t='train/deliver/results/'
gen=event(g,t+'initial_design.json','created')
event(g,t+'preregister.json','locked_utc')
event(g,'plan/preregister.json','created')
event(g,t+'probe_lock.json')
pred=event(g,t+'predictions_lock.json')
test=event(g,t+'test_lock.json')
check(g,t+'predictions_lock.json',test['prediction_lock_sha'])
check(g,t+'probe_lock.json',pred['probe_lock_sha'])
ad=event(a,'protocol_lock.json')
event(a,'pilot/selected.json','locked_utc')
check(a,'pilot/pilot_H.csv',ad['pilot']['pilot_H.csv'])
bank24=event(b,'deliver/bank_lock.json','created')
early=event(b,'deliver/protocol_lock.json')
for f in ['common.py','bank_lock.json','direction_bank.npy','coefficients.csv']:
    check(b,'deliver/'+f,early['inputs'][f])
s=event(b,'deliver/main/seal.json')
check(b,'deliver/protocol_lock.json',s['protocol_sha256'])
check(b,'deliver/direction_bank.npy',s['bank_sha256'])
for f,h in s['files'].items():
    check(b,'deliver/main/'+f,h)
for f in a.namelist():
    if f.startswith('raw/A_') and f.endswith('/color.json'):
        assert event(a,f)['utc'] > s['utc']
records=[f for f in b.namelist() if f.startswith('raw/results/') and f.endswith('/receipt.json') and '/E2_' not in f]
assert len(records)==16
for f in records:
    assert event(b,f,'start')['start']>s['utc']
    event(b,f,'complete')
    for j in ['Hstar'] + [f'F{i:02d}' for i in range(1,25)]:
        q=read(b,f.replace('receipt.json',j+'.json'))
        check(b,'deliver/main/seal.json',q['seal'])

bank=event(p,'bank.json')
for f,h in bank['files'].items():
    check(p,f,h)
check(p,'actual_previous_24.npy',bank24['matrix_sha'])
protocol=event(p,'protocol.json')
for key in ['local','gpu_files']:
    for f,h in protocol[key].items():
        check(p,f,h)
for cohort in ['dev','old','new']:
    d='sealed/'+cohort+'/'
    seal=event(p,d+'seal.json')
    check(p,'bank.json',seal['bank'])
    check(p,'candidate_bank.npz',seal['canonical'])
    for f,h in seal['files'].items():
        check(p,d+f,h)
    assert bank['utc']<seal['utc']<protocol['utc']
pilot=set()
dev_seeds=set()
for f in p.namelist():
    if f.startswith('devcolor/') and f.endswith('.json'):
        r=event(p,f)
        check(p,'sealed/dev/seal.json',r['seal'])
        check(p,'pilot_colors.py',r['code'])
        assert r['utc']<protocol['utc']
        data=np.load(io.BytesIO(p.read(f[:-5]+'.npz')))
        assert data['order'].tolist()==bank['order_index0'][:24]
        assert data['Q3'].shape==(16,24,2,256,2)
        pilot.update(data['order'].tolist())
        dev_seeds.update(int(x.split('_')[2]) for x in data['model_id'])
    if f.startswith(('out/main/','out/orientation/')) and f.endswith('.json'):
        r=event(p,f,'started')
        event(p,f)
        check(p,'protocol.json',r['protocol'])
        assert protocol['utc'] < r['started'] < r['utc']
assert dev_seeds=={817091+113*i for i in range(4)}
assert pilot=={25*j+i for j in range(4) for i in range(6)}
if len(sys.argv)>3:
    plans=Path(sys.argv[3])
    for doc,h in [(gen['source_plan'],gen['plan_sha256']),('MotionLab_Paper2_NeurIPS_AD_Plan_TH.md',ad['proposal_sha256'])]:
        assert hashlib.sha256((plans/doc).read_bytes()).hexdigest()==h
    with ZipFile(plans/'MotionLab_Paper2_Mechanism_Kit.zip') as kit:
        assert kit.read('candidate_bank.npz')==p.read('candidate_bank.npz')
        assert kit.read('SHA256SUMS')==p.read('evidence/kit_SHA256SUMS')
        for line in kit.read('SHA256SUMS').decode().splitlines():
            h,f=line.split()
            check(kit,f,h)

# Regenerate proposals independently. The stored matrices remain authoritative.
lag=abs(np.subtract.outer(np.arange(32),np.arange(32)))
H=.05*(lag==2)+.30*(lag==3)
old=np.load(io.BytesIO(p.read('actual_previous_24.npy')))
new=np.load(io.BytesIO(p.read('candidate_bank.npz')))
assert new['group'].tolist()==np.repeat(['mixed','long','far','nonstationary'],25).tolist()
rows=[]
for seed,stored in [(431003481,old),(406271,new['K'])]:
    rng=np.random.default_rng(seed)
    accepted=[H]
    for i,k in enumerate(stored):
        family=('mixed' if i<12 else 'long') if len(stored)==24 else str(new['group'][i])
        for trial in range(1,10001):
            if family=='nonstationary':
                m=np.zeros((32,32))
                for j in range(4,17):
                    v=rng.normal(size=32-j)
                    m+=np.diag(v-v.mean(),j)
                m=m+m.T
            else:
                v=np.zeros(32)
                if family=='far':
                    v[17:29]=rng.normal(size=12)
                else:
                    v[4:17]=rng.normal(size=13)
                    if family=='mixed':
                        v[3]=rng.normal()
                        v[2]=v[3]/6
                        if len(stored)==24 and abs(v[3])<.10:
                            continue
                m=v[lag]
            m*=np.sign(m.flat[np.flatnonzero(m)[0]])*.60/max(abs(np.linalg.eigvalsh(m)))
            if all(abs(np.vdot(m,u))<=.95*np.linalg.norm(m)*np.linalg.norm(u) for u in accepted):
                break
        else:
            raise ValueError(i)
        np.testing.assert_allclose(m,k,rtol=0,atol=1e-12)
        accepted.append(m)
        rows.append((len(stored),seed,i,family,trial,int(i>=50),int(i in pilot) if len(stored)==100 else ''))
def units(m):
    v=m.reshape(len(m),-1)
    return v/np.linalg.norm(v,axis=1,keepdims=True)
u=units(new['K'])
c=np.abs(u@units(old).T)
assert c.max()<=.95 and c[50:].max()<1e-12 and abs(u@u.T-np.eye(100)).max()<=.95
table('directions.csv','bank_size rng_seed index0 family proposal primary50 devcolor',rows)
table('timeline.csv','utc archive member field sha256',sorted(events))
print('Verified both banks, seals and recorded ordering.',len(events),'timestamps.')
print('Extra proposals per bank', [sum(r[4]-1 for r in rows if r[0]==n) for n in [24,100]])
