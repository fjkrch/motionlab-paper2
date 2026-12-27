"""Extra controls requested during simulated review. Gaussian conditional means
are population solutions evaluated analytically. No training, no fitted tuning.
Usage: python oracle.py PATH_TO_OUTPUTS --out results
"""
from root_control import Source, root, N, lag, I, H, q, metric
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
import argparse, hashlib, json, io
p=argparse.ArgumentParser()
p.add_argument('base',type=Path)
p.add_argument('--out',type=Path,default=Path('results'))
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
def save(r,name):pd.DataFrame(r).to_csv(args.out/(name+'.csv'),index=False)

def local(S,method,b):
    A=I.copy()
    for j in range(32):
        if method=='flow':
            t=j/32
            C=t*t*S+(1-t)**2*I
            B=C+(t*S-(1-t)*I)/32
        else:
            t=1.53*(1-j/32)
            u=1.53*(1-(j+1)/32)
            C=np.cos(t)**2*S+np.sin(t)**2*I
            B=np.cos(t)*np.cos(u)*S+np.sin(t)*np.sin(u)*I
        L=np.zeros_like(C)
        for i in range(N):
            J=np.where(lag[i]<=b)[0]
            L[i,J]=np.linalg.solve(C[np.ix_(J,J)],B[i,J])
        assert np.max(abs((L@C-B)[lag<=b]))<2e-12
        if b==31:assert np.max(abs(L-B@np.linalg.inv(C)))<2e-12
        A=L@A
    return A
out=[]
for a in [.8,-.8]:
    S=a**lag
    for method,b in [('root',31)]+[(m,t) for m in ['flow','ddpm'] for t in [2,16,31]]:
        A=root(S) if method=='root' else local(S,method,b)
        G=metric(0)
        def score(k):return 200*np.trace(G@A@k@A.T)/q(a)
        y=score(H)
        u=score(.05*(lag==2));v=score(.3*(lag==3))
        assert abs(u+v-y)<1e-10
        assert abs(y-100*np.trace(G@((A@(I+H)@A.T)-(A@(I-H)@A.T)))/q(a))<1e-10
        out.append(dict(a=a,method=method,b=b,Y=y,lag2=u,lag3=v,
          rel_cov_pct=100*np.linalg.norm(A@A.T-S)/np.linalg.norm(S),white_q_ratio=np.trace(G@A@A.T)/q(a)))
save(out,'gaussian')
print(pd.DataFrame(out).round(5).to_string(index=False))
s=Source(args.base)
f=s.csv('tables/A_arms.csv')
rows=[]
for label,g in f.groupby('label'):
    C=s.arr('tables/covariance/'+label+'.npz')['cov']
    for r in g[g.p.isin([.2,.8])].itertuples():
        S=r.a**lag
        A=root(C[r.i])
        vals=200*np.trace(metric(0)@A@H@A,axis1=1,axis2=2)/q(r.a)
        l2=200*np.trace(metric(0)@A[0]@(.05*(lag==2))@A[0])/q(r.a)
        opp=g[(g.slot==r.slot)&(g.radius!=r.radius)].i.item()
        gap=100*np.linalg.norm(C[r.i,1]-C[opp,1])/np.linalg.norm(S)
        rows.append(dict(gap_pct=gap,lag2=l2,lag3=vals[0]-l2,a=r.a,method=r.method,arch=r.arch,p=r.p,radius=r.radius,seed=r.seed,
           rel_cov_pct=100*np.linalg.norm(C[r.i,1]-S)/np.linalg.norm(S),white_q_ratio=r.audit/q(r.a),
           Y=r.Y,cal_root=vals[0],audit_root=vals[1]))
keys=['a','method','arch','p','radius']
w=pd.DataFrame(rows)
assert len(w)==768 and not w.duplicated(keys+['seed']).any()
save(w,'audit_seed')
d=w.groupby(keys).mean().drop(columns='seed').reset_index()
assert len(d)==32
save(d,'audit_arm')
print(d[d.a==.8].round(3).to_string(index=False))
print(d.groupby(['a','radius']).mean(numeric_only=True).round(3))
for field in ['cal_root','audit_root']:
    print(field,((d[d.a==.8][field]*d[d.a==.8].Y)>0).sum())
anch=f[f.a==.8].pivot(index=['seed','method','arch'],columns=['p','radius'],values='Y')
assert len(anch)==96
q1=anch[1,8]-anch[1,1];q0=anch[1,8]-anch[0,1]
assert (round(q1.mean(),2),round(q0.mean(),2))==(.24,14.60)
save(pd.DataFrame({'wide_only_change':q1,'separately_trained':q0}).reset_index(),'anchors')
z=ZipFile(args.base/'MotionLab-Mechanism-Prediction.zip')
bank=z.read('candidate_bank.npz')
K=np.load(io.BytesIO(bank),allow_pickle=False)['K']
assert K.shape==(100,32,32)
assert hashlib.sha256(K.tobytes()).hexdigest()==json.loads(z.read('bank.json'))['matrix_sha']
assert np.allclose(K,K.transpose(0,2,1)) and np.allclose(np.diagonal(K,axis1=1,axis2=2),0)
assert np.allclose(abs(np.linalg.eigvalsh(K)).max(axis=1),.6)
for i in [1,3]:
    D=np.diff(I,n=i,axis=0)
    assert np.max(abs(np.trace(D@K@D.T,axis1=1,axis2=2)))<1e-9
(args.out/'candidate_bank.npz').write_bytes(bank)


from root_control import ci
sums=[]
for a,g in w.groupby('a'):
    ind=g.groupby(['seed','radius']).mean(numeric_only=True).unstack()
    for key in ['rel_cov_pct','gap_pct','white_q_ratio','lag2','lag3','Y']:
        for lab,v in [('short',ind[key][1]),('wide',ind[key][8]),('difference',ind[key][8]-ind[key][1])]:
            est,lo,hi=ci(v)
            sums.append(dict(a=a,key=key,stat=lab,mean=est,lo=lo,hi=hi))
save(sums,'audit_summary')
na=pd.DataFrame(sums);print(na.query("stat=='difference' or (key=='gap_pct' and stat=='wide') or key in ['lag2','lag3']").round(3).to_string(index=False))
z1=ZipFile(args.base/'MotionLab-Mechanism-Attention.zip')
data=[]
for addr in sorted(t for t in z1.namelist() if t.startswith('raw/cal_') and t.endswith('/white.npz')):
    pref=addr[:-9]
    frame=pd.read_csv(io.BytesIO(z1.read(pref+'ids.csv')))
    x=np.load(io.BytesIO(z1.read(addr)),allow_pickle=False)
    assert frame.group.eq('WR').all() and x['long_y'].shape==(24,4096,32)
    for b in ['short','long']:
        y=x[b+'_y'].astype('d')
        for r in frame.itertuples():
            S=r.a**lag
            v=y[r.Index]
            data.append(dict(a=r.a,p=r.p,method=r.method,seed=r.seed,mode=b,rel_cov_pct=100*np.linalg.norm(np.cov(v.T)-S)/np.linalg.norm(S),white_q_ratio=np.mean(np.diff(v,3,axis=1)**2)/q(r.a)))
assert len(data)==384
save(data,'routing_white')
print(pd.DataFrame(data).groupby(['a','mode'])[['rel_cov_pct','white_q_ratio']].mean())
for cohort in ['old','new']:
    addr='sealed/'+cohort+'/'
    dest=args.out/'sealed'/cohort
    dest.mkdir(parents=True,exist_ok=True)
    seal=json.loads(z.read(addr+'seal.json'))
    (dest/'seal.json').write_bytes(z.read(addr+'seal.json'))
    for k in ['ids.csv','forecast.npz']:
        b=z.read(addr+k)
        assert hashlib.sha256(b).hexdigest()==seal['files'][k]
        (dest/k).write_bytes(b)
    ids=pd.read_csv(dest/'ids.csv')
    out=[]
    for g in ids.group.unique():
        raw=z.read('out/main/'+g+'.npz')
        assert hashlib.sha256(raw).hexdigest()==json.loads(z.read('out/main/'+g+'.json'))['sha']
        arr=np.load(io.BytesIO(raw),allow_pickle=False)
        a=arr['raw']
        out.extend(zip(arr['model_id'],a.reshape(len(a),100,2,-1).mean(-1)))
    assert len(out)==len(ids)
    np.savez_compressed(dest/'halves.npz',model_id=np.asarray([m for m,_ in out]),raw=np.stack([v for _,v in out]))

