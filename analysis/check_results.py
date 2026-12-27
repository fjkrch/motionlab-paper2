"""Portable checks from the complete V5 package."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import t, beta
base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Do not use -O')
def read(s):return pd.read_csv(base/(s+'.csv'))
def near(x,y):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def conf(x,k):
    a=x.mean();w=x.sem()*t.ppf(1-.025/k,len(x)-1)
    return [a,a-w,a+w]
e=read('MotionLab_Evidence_Map_v5')
for row in e.itertuples():
    assert sha(base/row.replay_script)==row.script_sha256
    if '!' not in row.result:assert sha(base/row.result)==row.result_sha256
print('Evidence links and distributed result hashes',len(e))
m=read('paired/tables/mixed_rows')
m['effect']=100*(m.plus-m.minus)/(20-30*m.a+12*m.a**2-2*m.a**3)
near(m.effect,m.Y)
q=m.pivot(index=['a','seed','arch','method'],columns=['p','radius'],values='effect')
assert len(q)==192 and q.size==768 and not q.isna().any().any()
c=m.pivot(index=['a','seed','arch','method','p'],columns='radius',values='effect')
assert (c.loc[.8,8]>0).sum()==183 and (c.loc[.8,1]<0).all()
assert (c.loc[-.8,8]<c.loc[-.8,1]).all() and (c.loc[-.8,1]<0).all()
a,b,h,j=[q[k] for k in [(.2,1),(.2,8),(.8,1),(.8,8)]]
v=pd.DataFrame(dict(M=(b-a+j-h)/2,T=(h-a+j-b)/2,J=(j-h)-(b-a))).groupby(['a','seed']).mean()
for row in read('paired/tables/mixed_primary').itertuples():
    x=v.loc[row.a,row.endpoint]
    assert len(x)==24
    near(conf(x,6),[row.mean,row.lo,row.hi])
    print('Primary',row.a,row.endpoint,np.round(conf(x,6),4))
w=read('paired/tables/mixed_arms').query('a>0')
assert len(w)==16
for r in w.itertuples():
    x=m[(m.a==r.a)&(m.p==r.p)&(m.method==r.method)&(m.arch==r.arch)&(m.radius==r.radius)]
    near(conf(x.effect,16),[r.mean,r.lo,r.hi])
    assert r.lo*r.hi>0
r=read('roots/results/audit_arm').query('a>0')
assert len(r)==16 and (r.Y*r.cal_root>0).all() and (r.Y*r.audit_root>0).all()
print('Smooth adjusted arms and both root checks',len(r))
z=read('paired/tables/routes_rows').query("a>0 and group=='five'")
near(z.W-z.R,(z.W-z.S)+(z.S-z.R))
for k in ['W-R','W-S','S-R','W-Wperm','S-Sperm','I_perm']:
    x=z.groupby('seed')[k].mean();assert len(x)==24
    print('Routing',k,np.round(conf(x,4),4))
h=base/'roots/results'
K=np.load(h/'candidate_bank.npz',allow_pickle=False)['K']
assert hashlib.sha256(K.astype('<f8').tobytes()).hexdigest()=='bdbe8ce84cc35df430c0f0f21401ab3e8f3a209d0c6b8821da5b131ac11ba0d1'
for cohort in ['old','new']:
    p=h/'sealed'/cohort
    s=json.loads((p/'seal.json').read_text())
    for f in ['forecast.npz','ids.csv']:assert sha(p/f)==s['files'][f]
    f=np.load(p/'forecast.npz',allow_pickle=False)
    x=np.load(p/'halves.npz',allow_pickle=False)
    ids=pd.read_csv(p/'ids.csv').set_index('model_id').loc[f['model_id']]
    idx=pd.Index(x['model_id']).get_indexer(ids.index)
    assert len(ids)==len(set(idx)) and min(idx)==0
    a=ids.a.to_numpy()
    u,v=(x['raw'][idx,50:100]*100/(20-30*a+12*a*a-2*a**3)[:,None,None]).transpose(2,0,1)
    true=read('noise/forecasts')
    ref=true[(true.cohort==cohort)&(true.family=='Far+Nonstationary')&(true.draws==4096)]
    for k in ['ridge_map','quadratic','zero']:
        b=f['pred'][-1,:,50:100,list(f['methods']).index(k)]
        for tag,y in [('MAE',abs(b-(u+v)/2)),('split_mse',(b-u)*(b-v))]:
            byseed=pd.Series(y.mean(axis=1),index=ids.seed).groupby(level=0).mean()
            assert len(byseed)==24
            rr=ref[(ref.method==k)&(ref.metric==tag)].iloc[0]
            near(conf(byseed,1),[rr.estimate,rr.lo,rr.hi])
            print(cohort,k,tag,round(byseed.mean(),6))
har=read('sensor/results/har_denominators')
A,B,C,D=[har[k] for k in ['D_intact','Q_intact','D_surrogate','Q_surrogate']]
print('HAR',np.round([100*(A/B-C/D).mean(),100*(A.mean()/B.mean()-C.mean()/D.mean()),200*((A-C)/(B+D)).mean()],4))
near(100*(A/B-C/D).mean(),34.55200125278372)
near(100*(A.mean()/B.mean()-C.mean()/D.mean()),6.256391210762506)
v=read('sensor/results/wisdm_tests')
assert len(v)==64 and (v.upper<0).sum()==3
u=read('sensor/results/pusht_outcomes').pivot(index='reset',columns='arm',values='success')
assert (len(u),u.iid.sum(),u.AR04.sum(),(u.iid*u.AR04).sum())==(200,114,115,109)
lo=lambda k:beta.ppf(.0125,k,201-k)
hi=lambda k:beta.ppf(.9875,k+1,200-k)
ci=100*np.array([lo(6)-hi(5),hi(6)-lo(5)])
near(ci,read('sensor/results/pusht')[['lo','hi']].values[0])
print('PushT',len(u),ci)
print('Portable checks passed')

