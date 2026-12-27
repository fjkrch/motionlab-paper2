"""Paired reanalysis of measured sequences and robot evidence. Python 3.12."""
from pathlib import Path
from zipfile import ZipFile
from argparse import ArgumentParser
import numpy as np, pandas as pd, json, hashlib, re
from scipy.stats import beta,t,binomtest
p=ArgumentParser()
p.add_argument('--archives',type=Path,required=True)
p.add_argument('--out',type=Path,default=Path('results'))
args=p.parse_args()
out=args.out
out.mkdir(exist_ok=True,parents=True)
lookup={}
def read(z,f):
    k='MotionLab-'+z+'.zip'
    with ZipFile(args.archives/k) as src:data=src.read(f)
    lookup[k,f]=hashlib.sha256(data).hexdigest()
    return data
def df(z,f):
    from io import BytesIO
    return pd.read_csv(BytesIO(read(z,f+'.csv')))
def save(x,k):
    pd.DataFrame(x).to_csv(out/(k+'.csv'),index=False)
def ints(v,level=.95):
    x=np.asarray(v);n=len(x)
    se=x.std(ddof=1)/n**.5;dx=se*t.ppf((1+level)/2,n-1)
    return dict(n=n,mean=x.mean(),se=se,level=level,lo=x.mean()-dx,hi=x.mean()+dx)
A='AR-vs-H-Evidence';C='AD-C';D='AD-D';G='Generalization-Evidence'
def dom(x,s):return df(A,'arh/domains/'+x+'/'+s)
# Axis ordering explicit. Each cell retains the two originally paired training arms.
u=dom('old_har','domain_seeds').query("method=='flow' and arch=='transformer'").copy()
assert len(u)==144 and u.seed.nunique()==12 and u.label.nunique()==6 and (u.Q>0).all()
assert np.allclose(u.q_plus-u.q_minus,u.D) and np.allclose(100*u.D/u.Q,u.G)
u=u.pivot(index=['seed','label'],columns='target',values=['D','Q','G'])
u.columns=['_'.join(b) for b in u.columns]
u['contrast']=u.G_intact-u.G_surrogate
u['joint_scale']=200*(u.D_intact-u.D_surrogate)/(u.Q_intact+u.Q_surrogate)
save(u.reset_index(),'har_denominators')
s=u.groupby(level=0).mean()
s['pooled_activity_ratio']=100*(s.D_intact/s.Q_intact-s.D_surrogate/s.Q_surrogate)
save(s.reset_index(),'har_seeds')
a=u.groupby(level=1).mean()
a['intact_share']=a.Q_intact/a.Q_intact.sum()
a['surrogate_share']=a.Q_surrogate/a.Q_surrogate.sum()
save(a.reset_index(),'har_activities')
rng=np.random.default_rng(5718363)
ix=rng.integers(0,12,(50000,12))
def ratio_ci(q1,d1,q2=None,d2=None):
    def ratio(q,d):
        return np.asarray(q).mean()/np.asarray(d).mean(), np.asarray(q)[ix].mean(1)/np.asarray(d)[ix].mean(1)
    r,b=ratio(q1,d1);h,w=(1.,np.ones_like(b)) if q2 is None else ratio(q2,d2)
    v=100*(w-b) if q2 is None else 100*(b-w)
    return dict(n=12,mean=100*(1-r) if q2 is None else 100*(r-h),se=v.std(ddof=1),level=.95,lo=np.quantile(v,.025),hi=np.quantile(v,.975))
rows=[dict(estimand=k,**ints(s[k])) for k in ['contrast','pooled_activity_ratio','joint_scale']]
rows.append(dict(estimand='pooled',**ratio_ci(s.D_intact,s.Q_intact,s.D_surrogate,s.Q_surrogate)))
save(rows,'har_aggregation')
assert round(rows[0]['mean'],2)==34.55 and round(rows[-1]['mean'],2)==6.26
more=[]
for name in ['old_har','har','motion','elec']:
    t1=dom(name,'contrasts')
    keep=(t1['group'].isin(['all','moving','static']))&t1.metric.isin(['shared','own','joint','raw'])&t1.contrast.isin(['T','Tr_minus_Conv','Conv_minus_row'])
    more.append(t1.loc[keep])
save(pd.concat(more,ignore_index=True),'applications_contrasts')
m=dom('motion','domain_seeds').query("arch!='row' and target=='intact'")
f=dom('motion','fidelity_groups').query("arch!='row' and target=='intact' and cov=='ar' and group=='all'")
rows=[];byact=[]
for (method,arch),grp in m.groupby(['method','arch']):
    assert len(grp)==60 and grp.seed.nunique()==12
    assert np.allclose(100*(1-grp.q_AR/grp.Q),grp.ar_reduction)
    seed=grp.groupby('seed').mean(numeric_only=True)
    red=ratio_ci(seed.q_AR,seed.Q);avg=ints(seed.ar_reduction)
    for label,g in grp.groupby('label'):
        byact.append(dict(method=method,arch=arch,label=label,**ints(g.ar_reduction),Q=g.Q.mean(),AR=g.q_AR.mean()))
    v=f[(f.method==method)&(f.arch==arch)].iloc[0]
    rows.append(dict(method=method,arch=arch,**red,local=avg['mean'],local_lo=avg['lo'],local_hi=avg['hi'],psd=v.PSD_dB_change,peak=100*v.peak_gap_change,
        psd_lo=v.PSD_dB_change_lo95,psd_hi=v.PSD_dB_change_hi95,peak_lo=100*v.peak_gap_change_lo95,peak_hi=100*v.peak_gap_change_hi95))
save(rows,'motion');save(byact,'motion_activities')
assert len(rows)==4 and all(r['mean']>0>r['local'] and min(r['peak'],r['psd'])>0 for r in rows)
# WISDM: separate parameter slots even for a paired initial state.
names=ZipFile(args.archives/('MotionLab-'+D+'.zip')).namelist()
cfg=[]
for path in sorted(n for n in names if re.match('d[1-4]/results/w(attn|conv)[1-4]/train.json$',n)):
    rec=json.loads(read(D,path))
    for i,item in enumerate(rec['cfg']):cfg.append(dict(file=path,slot=i,**item))
assert len(cfg)==192 and pd.DataFrame(cfg).groupby(['op','arm','method','seed']).radius.nunique().eq(2).all()
save(cfg,'wisdm_training')
f=df(D,'evidence/d4_fidelity').query("family=='primary'")
assert len(f)==64 and f.cleared.sum()==3 and (f.upper<0).equals(f.cleared)
save(f,'wisdm_tests')
s=df(D,'evidence/d5_paired_seeds').query("order==3")
assert np.allclose(s.RD,(s.attn+s.conv)/2)
save([dict(method=m,group=g,measure=k,**ints(f.RD,.9875)) for (m,g,k),f in s.groupby(['method','group','measure'])],'wisdm')
# LIBERO. Group by held-out resets within task before comparing tasks.
def rob(s):return df(C,'C_VLA/deliver/evaluation/'+s)
x=rob('E4_episodes');z=rob('tasks');tr=rob('contrasts');e=rob('summary')
gate=json.loads(read(A,'arh/analysis/forecast_lock.json'))['R3_gate']
assert (x.groupby(['model','direction','task']).size()==8).all()
rows=[]
for (model,dr),v in x.groupby(['model','direction']):
    tsk=v.groupby('task').measured.mean()
    pred=z[(z.model==model)&(z.direction==dr)].set_index('task').sort_index()
    assert len(tsk)==35 and np.allclose(tsk,pred.actual,atol=1e-13)
    est=tr[(tr.model==model)&(tr.direction==dr)&(tr.endpoint=='effect')&(tr.design=='tasks')].iloc[0]
    assert np.isclose(tsk.mean(),est.estimate,atol=1e-13)
    row=dict(model=model,direction=dr,tasks=len(tsk),effect=1e6*tsk.mean(),lo=1e6*est.lo95,hi=1e6*est.hi95,scene_r=pred.scene_a.corr(pred.scene_b))
    if dr!='P':
        bench=e[(e.model==model)&(e.direction==dr)].iloc[0]
        for key,key2 in [('score_cv','score'),('zero','zero'),('scalar','scalar'),('ridge','ridge'),('other_score','other')]:
            val=(tsk-pred[key]).abs().mean()
            assert np.isclose(val,bench['MAE_'+key2],atol=1e-13)
            row[key2]=1e6*val
        row.update({'screen_'+k:w for k,w in gate[model][dr].items()})
    rows.append(row)
save(rows,'libero');save(rob('P_minus_A'),'libero_lag')
# PushT. Simultaneous exact 97.5% Clopper-Pearson intervals for two discordant cells.
r=df(G,'push/deliver/out/closed_episodes')
x=r.pivot(index='reset',columns='arm',values='success')
assert len(x)==200 and not x.isna().any().any()
gain=int(((x.AR04==1)&(x.iid==0)).sum());loss=int(((x.iid==1)&(x.AR04==0)).sum())
both=int((x.iid*x.AR04).sum())
def ci(n):return beta.ppf(.0125,n,201-n),beta.ppf(.9875,n+1,200-n)
lo=100*(ci(gain)[0]-ci(loss)[1]);hi=100*(ci(gain)[1]-ci(loss)[0])
b=json.loads(read(G,'push/deliver/out/closed_summary.json'))['binary']
assert np.allclose([lo,hi],b['exact_intervals_pp']['0.95'])
assert (gain,loss,both)==(6,5,109)
save([dict(n=len(x),white=x.iid.sum(),AR=x.AR04.sum(),shared=both,AR_only=gain,white_only=loss,neither=200-gain-loss-both,
    pp=(x.AR04-x.iid).mean()*100,lo=lo,hi=hi,McNemar=binomtest(gain,gain+loss).pvalue)],'pusht')
save([dict(archive=z,member=f,sha256=v) for (z,f),v in lookup.items()],'provenance')
print('Verified',len(lookup),'inputs')

