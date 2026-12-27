"""Paired neural operator contrasts, bank geometry and pilot exclusions.
All post hoc. Rerun after directions.py in the same directory."""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse,hashlib
from scipy.stats import t
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=base/'results')
d=p.parse_args().out; d.mkdir(exist_ok=True,parents=True)
src=base/'inputs'
def save(x,k): pd.DataFrame(x).to_csv(d/(k+'.csv'),index=False)
def ci(s,n=1):
    s=np.array(s)
    assert len(s)==24
    m=s.mean();se=s.std(ddof=1)/np.sqrt(len(s))
    h=t.isf(.025/n,23)*se
    return dict(mean=m,se=se,lo=m-h,hi=m+h,tests=n,p_two=t.sf(abs(m/se),23)*2)
def holm(v):
    v=np.asarray(v)
    ix=np.argsort(v)
    res=np.zeros(len(v))
    res[ix]=np.minimum(1,np.maximum.accumulate(v[ix]*(len(v)-np.arange(len(v)))))
    return res
arms=pd.read_csv(src/'mixed_rows.csv')
s=arms.pivot(index=['a','method','seed','arch'],columns=['p','radius'],values='Y')
assert not s.isna().any().any() and s.shape==(192,4)
# Verify recovered H endpoints against an independently saved seed table.
x,y,u,v=[s[k] for k in [(.2,1),(.2,8),(.8,1),(.8,8)]]
m=pd.DataFrame(dict(M=(y-x+v-u)/2,T=(u-x+v-y)/2,J=(v-u)-(y-x),M20=y-x,M80=v-u,
                    short20=x,wide20=y,short80=u,wide80=v))
keys=['a','method','seed','arch']
g=pd.read_csv(src/'mixed_seed_cells.csv').pivot(index=keys,columns='endpoint',values='Y')
np.testing.assert_allclose(m[g.columns.intersection(m.columns)],g[g.columns.intersection(m.columns)],atol=1e-10)
delta=m.xs('conv',level='arch')-m.xs('transformer',level='arch')
assert delta.shape==(96,9) and not delta.isna().any().any()
z=delta.groupby(['a','seed']).mean().reset_index();z['method']='pooled'
byseed=pd.concat([delta.reset_index(),z],ignore_index=True)
save(byseed,'operator_seed')
stats=[]
for (a,method),rows in byseed.groupby(['a','method']):
    for k in m.columns:
        n=30 if k in ['M','T','J','M20','M80'] else 24
        y=rows[k]
        xx=m.xs(a,level='a')
        if method!='pooled':xx=xx.xs(method,level='method')
        raw=ci(y*(20-30*a+12*a*a-2*a**3)/100,n)
        stats.append(dict(a=a,method=method,contrast=k,conv=xx.xs('conv',level='arch')[k].mean(),
               attention=xx.xs('transformer',level='arch')[k].mean(),n=24,**ci(y,n),
               raw=raw['mean'],raw_lo=raw['lo'],raw_hi=raw['hi'],positive=(y>0).sum()))
stats=pd.DataFrame(stats)
for fam,sub in stats.groupby('tests'):
    assert len(sub)==fam
    stats.loc[sub.index,'p_holm']=holm(sub.p_two)
np.testing.assert_allclose(stats.conv-stats.attention,stats['mean'],atol=1e-12)
save(stats,'operators')
print(stats[stats.tests==30][['a','method','contrast','mean','lo','hi','p_holm']].round(4).to_string(index=False))
# Exact bank geometry. H is the original direction, not a member of the 100.
K=np.load(src/'candidate_bank.npz',allow_pickle=False)
B=K['K'];fam=K['group']
H=sum(c*(abs(np.arange(32)[:,None]-np.arange(32))==l) for l,c in [(2,.05),(3,.3)])
Z=B.reshape(100,-1);norms=np.linalg.norm(Z,axis=1)
cosH=Z@H.flatten()/norms/np.linalg.norm(H)
pilot=np.arange(100)%25<6
geometry=pd.DataFrame(dict(direction0=np.arange(100),family=fam,pilot=pilot,cosine_H=cosH,frobenius=norms))
for k in [1,2,3]:
    D=np.diff(np.eye(32),k,axis=0)
    geometry['q%d_diff'%k]=2*np.trace(D@B@D.T,axis1=1,axis2=2)/len(D)
assert max(abs(geometry.q1_diff))<1e-10 and max(abs(geometry.q3_diff))<1e-10
assert min(geometry.q2_diff[:25])>0 and max(abs(geometry.q2_diff[25:]))<1e-10
save(geometry,'geometry')
print('Ranks',[np.linalg.matrix_rank(mat,tol=1e-10) for mat in [Z,Z[50:],Z[:25],Z[25:50],Z[50:75],Z[75:]]])
print('cosH',geometry.iloc[[2,5,17,21]].round(4).to_string(index=False))
print('Q2 differential range',geometry.q2_diff[:25].min(),geometry.q2_diff[:25].max())
dirs=pd.read_csv(d/'directions.csv')
f=pd.read_csv(d/'direction_cells.csv')
old=dirs[dirs.cohort=='old'].copy()
# In each cell an opposite-sign alternative is the union of two orthants.
# The all-cell alternative is the intersection over cells. No independence between cells assumed.
ix=f[f.cohort=='old'].copy()
for col in ['short','wide']:ix[col+'_t']=ix[col]/ix['mean_se_'+col]
ix['p_cross']=np.minimum(1,2*np.minimum(np.maximum(t.cdf(ix.short_t,23),t.sf(ix.wide_t,23)),
                                      np.maximum(t.sf(ix.short_t,23),t.cdf(ix.wide_t,23))))
separate=ix[ix.method!='pooled'].groupby(['a','direction0']).p_cross.max()
pooled=ix[ix.method=='pooled'].set_index(['a','direction0']).p_cross
out=pd.concat([separate,pooled],axis=1,keys=['p_all','p_pool']).reset_index()
for k in ['p_all','p_pool']:
    out[k+'_holm200']=holm(out[k])
    print(k,'rejections',out.groupby('a')[k+'_holm200'].apply(lambda x:(x<.05).sum()).to_dict())
save(out,'crossing_tests')
# Forecast sensitivity. Relabel by checkpoint before applying the sign difference.
f=src/'forecast.npz'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='1875ff8823aad4ee0447e6d8e15735f54f311fda594538c28e4340b3a0aea075'
pred=np.load(f,allow_pickle=False);mats=np.load(src/'old_means.npz',allow_pickle=False)
ids=pd.read_csv(src/'old_ids.csv').set_index('model_id').loc[pred['model_id']]
idx=pd.Index(mats['model_id']).get_indexer(ids.index)
assert idx.min()==0 and len(set(idx))==384
Y=mats['means'][idx].mean(axis=3);a=ids.a.to_numpy()
response=(Y[:,:,1,0]-Y[:,:,1,1]-Y[:,:,0,0]+Y[:,:,0,1])*100/(20-30*a+12*a*a-2*a**3)[:,None]
scores=[];counts=[]
for name,select in [('all',np.ones(100,bool)),('no_pilot',~pilot),('primary',np.arange(100)>=50),
                    ('primary_no_pilot',(np.arange(100)>=50)&~pilot)]:
    sub=old[old.direction0.isin(np.where(select)[0])]
    for aa,g in sub.groupby('a'):
        counts.append(dict(bank=name,a=aa,n=len(g),all_cells=g.all_crossing.sum(),pooled=(g.pooled_orientation!=0).sum(),
            stable_all=g.all_stable.sum(),stable_pooled=g.pooled_half_stable.sum(),any_cell=g.any_crossing.sum()))
    vals={}
    for k in ['zero','ridge_map','quadratic']:
        error=np.abs(pred['pred'][-1,:,:100,list(pred['methods']).index(k)]-response)
        vals[k]=pd.Series(error[:,select].mean(axis=1),index=ids.seed).groupby(level=0).mean()
    for k in ['zero','ridge_map']:vals[k+'_minus_quadratic']=vals[k]-vals['quadratic']
    for k,x in vals.items():
        scores.append(dict(bank=name,n=select.sum(),method=k,**ci(x)))
save(counts,'no_pilot_crossing');save(scores,'no_pilot_mae')
print(pd.DataFrame(counts).to_string(index=False))
print(pd.DataFrame(scores).tail(10).round(5).to_string(index=False))

