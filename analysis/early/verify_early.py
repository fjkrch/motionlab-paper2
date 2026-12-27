"""Recompute historical MotionLab summaries. Invoke with --archives PATH --out PATH."""
from pathlib import Path
from zipfile import ZipFile
from argparse import ArgumentParser
from io import BytesIO
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import t

p=ArgumentParser()
p.add_argument('--archives',type=Path,required=True)
p.add_argument('--out',type=Path,default=Path('early_results'))
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
index={}
def read(z,path):
    fn='MotionLab-'+z+'.zip'
    with ZipFile(args.archives/fn) as f:
        b=f.read(path)
    index[fn,path]=hashlib.sha256(b).hexdigest()
    return b
def csv(z,path):
    return pd.read_csv(BytesIO(read(z,path+'.csv')))
def save(name,rows):
    pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False)
def check(vals,ref):
    np.testing.assert_allclose(vals,ref,rtol=1e-8,atol=1e-10)
def bounds(x,tests):
    s=x.std(ddof=1)/len(x)**.5
    w=t.ppf(1-.025/tests,len(x)-1)*s
    return dict(n=len(x),mean=x.mean(),lo=x.mean()-w,hi=x.mean()+w,tests=tests)
E='Evidence'
C='Core-Evidence'
G='Generalization-Evidence'
A='AR-vs-H-Evidence'
F='AD-A-E2'
B='AD-B-E1-E2-F'
M='Mechanism-Attention'
S='arh/synth/deliver/'

# Fixed-radius deviations and paired changes under mixtures.
j=csv('AD-Audit','joint')
s=csv(B,'deliver/summary/seeds')
rows=[]
for k in ['Vo','Ve']:
    r=bounds(s[k],2)
    q=j[j.endpoint==k].iloc[0]
    check([r['mean'],r['lo'],r['hi']],[q.estimate,q.lo,q.hi])
    rows.append(dict(endpoint=k,**r))
save('fixed_curvature',rows)
mae=csv(B,'deliver/summary/accuracy').query("set=='F'").set_index('predictor')
rows=[]
for base in ['zero','achieved_root','ridge','convolution']:
    d=bounds(s[base+'-quadratic'],4)
    check(d['mean'],mae.at[base,'mae']-mae.at['quadratic','mae'])
    rows.append(dict(baseline=base,**d))
save('fixed_forecast_gains',rows)
a=csv(F,'tables/A_arms')
g=a[((a.p==0)&(a.radius==1))|((a.p==1)&(a.radius==8))]
m=csv(F,'tables/E2_arms')
assert len(m)==384 and m.seed.nunique()==12
x=pd.concat([m,g[g.seed.isin(m.seed)]])
x=x.pivot(index=['a','seed','method','arch','dist'],columns='radius',values='Y')
y=(x[8]-x[1]).groupby(level=['a','seed','dist']).mean().unstack()
ref=csv(F,'tables/E2_seed_pooled').set_index(['a','seed','endpoint']).sort_index()
rows=[]
for k in ['skew','symmetric']:
    v=y[k]-y.gaussian
    check(v,ref.xs(k,level='endpoint').Y)
    for a,x in v.groupby(level='a'):
        rows.append(dict(a=a,distribution=k,**bounds(x,4)))
save('mixture',rows)
q=csv(F,'tables/E2_quality_summary').query("space=='whitened' and dist!='gaussian' and reference!='matchedGaussian'")
save('mixture_classifier',q.groupby(['reference','dist','radius']).accuracy.mean().reset_index())
counts=csv(M,'tables/cells09')
assert counts.groupby('width').size().tolist()==[48,48]
counts=counts.groupby('width')[['ok','ok_accuracy','ok_skew_error','ok_excess_error','ok_cov_error']].sum()
check(counts,csv(M,'tables/counts09').set_index('width'))
save('mixture_followup',counts.reset_index())

# Each context has four draws. Reuse the documented context bootstrap weights.
f=csv(E,'tables/paired_E')
assert len(f)==1024 and f.groupby(['model','context']).seed.nunique().eq(4).all()
h=csv(E,'tables/H1').set_index('model')
stats=json.loads(read(E,'tables/statistics.json'))
w=np.random.default_rng(98011).multinomial(64,np.ones(64)/64,size=50000)/64
rows=[]
for k,v in f.groupby('model'):
    v=v.groupby('context',sort=False)[['gL0','gH0','q0','q4']].mean()
    assert len(v)==64
    l,r,q0,q4=v.mean()
    db=10*np.log10(l/r)
    pct=100*(q4/q0-1)
    lo,hi=np.quantile(10*np.log10((w@v.gL0.values)/(w@v.gH0.values)),[.00625,.99375])
    check([l,r,db,pct,lo,hi],h.loc[k,['low','high','S','pct','lo9875','hi9875']].to_numpy(float))
    diff,dl,du=stats[k]['I_target_vs_control']
    assert dl<0<du
    rows.append(dict(model=k,S=db,lo=lo,hi=hi,change_pct=pct,low=l,high=r,
                     target_minus_control=diff,archived_lo95=dl,archived_hi95=du))
save('frequency',rows)
f=csv(C,'train/analysis/paired_results').query("step==2400 and stage==16 and units=='raw' and (gate==1 or arch=='mlp')")
assert len(f)==84 and f.groupby(['arch','target']).seed.nunique().eq(12).all()
for arm in ['N','R']:
    check(f['B_'+arm],100*(1-f['q_'+arm+'4']/f['q_'+arm+'0']))
save('flow',f.groupby(['arch','target'])[['S_N','S_R','q_N0','q_R0','B_N','B_R']].mean().reset_index())

# The cut contrast must use the precut evaluation as its paired reference.
main=csv(G,'train/deliver/tables/seed_responses')
extra=csv(G,'extra/seed_responses').query("dataset=='A'").assign(stage='length64',family='H')
rows=[]
for (method,stage,probe),v in pd.concat([main,extra]).groupby(['method','stage','family']):
    check(v.G,100*(v.q_plus-v.q_minus)/v.q_iid)
    x=v.pivot(index=['seed','arch'],columns='target',values='G')
    k=(x.smooth-x.alternating).unstack()
    T=(k.conv+k.transformer)/2-k.row
    assert len(T)==12 and T.notna().all()
    rows.append(dict(method=method,stage=stage,probe=probe,K_conv=k.conv.mean(),K_transformer=k.transformer.mean(),
                     K_row=k.row.mean(),**bounds(T,6 if stage=='raw' and probe=='H' else 1)))
save('training_contrast',rows)
save('primary_means',main.query("stage=='raw' and family=='H'").groupby(['method','arch','target'])[['G','D','q_iid']].mean().reset_index())
save('pilot',csv(G,'cpu_pilot').groupby(['gate','target']).G.mean().reset_index())

# Use raw D for the four interactions and G for cell means and curves.
x=csv(A,S+'response_means')
x['D']=x.H_p10-x.H_m10
x['G']=100*x.D/x.iid
assert x.kind.value_counts().to_dict()==dict(new=288,anchor=144,long=96,short=96)
fac=x.query("cohort=='factorial'")
cells=fac.groupby(['method','kind','arch','a'])[['D','G']].mean()
z=csv(A,S+'factorial_cells').pivot(index=['method','kind','arch','a'],columns='measure',values='mean')
check(cells,z[['D','G']])
save('radius_cells',cells.join(z[['cov_rmse','ERF_4_8_pct']]).reset_index())
pri=csv(A,S+'paired_tests').query("effect=='interaction' and measure=='D'").set_index(['method','a'])
rows=[]
for (method,a),v in fac.groupby(['method','a']):
    d=v.pivot(index=['seed','arch'],columns='kind',values='D')
    d=(d.long-d.short).unstack()
    for tests in [4,20]:
        r=bounds(d.transformer-d.conv,tests)
        if tests==4:
            check([r['mean'],r['lo'],r['hi']],pri.loc[(method,a),['mean','lo_adj','hi_adj']].values)
        rows.append(dict(method=method,a=a,**r))
save('interaction',rows)
curves=csv(A,S+'curve_bands').query("measure=='G'")
rows=[]
for (method,op),v in x.query("cohort=='sweep'").groupby(['method','arch']):
    d=v.pivot(index='seed',columns='a',values='G')
    y=d.values
    assert y.shape==(12,9) and np.isfinite(y).all()
    rng=np.random.default_rng(7379301)
    maxima=[]
    for _ in range(50):
        b=y[rng.integers(0,12,(1000,12))]
        maxima.extend((abs(b.mean(1)-y.mean(0))*np.sqrt(12)/np.maximum(b.std(1,ddof=1),1e-14)).max(1))
    w=np.quantile(maxima,.95)*d.sem()
    ref=curves[(curves.method==method)&(curves.arch==op)].sort_values('a')
    check(d.mean()-w,ref.lo_max)
    check(d.mean()+w,ref.hi_max)
    n=int((y[:,0]*y[:,-1]<0).sum())
    for a,m in d.mean().items():
        rows.append(dict(method=method,arch=op,a=a,G=m,lo=m-w[a],hi=m+w[a],endpoint_reversals=n))
save('curves',rows)

# Ratio of task means, after averaging resets within each task.

# In these archives "tasks" also resamples episodes within each selected task.
def task_replicates(e,arms,k):
    frame=e[e.arm.isin(arms)].pivot(index=['task','ctx'],columns=['arm','cov'],values=['q','V']).sort_index()
    values=frame.to_numpy()
    rng=np.random.default_rng(585105)
    parts=[]
    for _ in range(100):
        i=k*rng.integers(0,40,(500,40,1))+rng.integers(0,k,(500,40,k))
        parts.append(values[i].mean(axis=(1,2)))
    return pd.DataFrame(np.vstack(parts),columns=frame.columns)
def verify_ci(values,source):
    l,u=np.quantile(values,[.025,.975])
    check([l,u],[source.lo95,source.hi95])
    return dict(lo95=l,hi95=u)
draws={}
e2=[];r2=[];ctrl=[];screen=[]
for name in ['smol','pi']:
    path='stats/'+name+'/'
    for stage,n in [('E2',240),('R2',160)]:
        e=csv(G,path+stage+'_episodes')
        assert e.ctx.nunique()==n and e.task.nunique()==40
        assert e.groupby(['arm','task','cov']).size().eq(n//40).all()
        a=e.groupby(['arm','cov','task'])[['q','V']].mean().groupby(level=[0,1]).mean()
        base=a.xs('I',level='cov')
        ar=a.xs('AR4',level='cov')
        q=base.q
        bv=100*(1-ar.V/base.V)
        ref=csv(G,path+stage+'_stats')
        ref=ref[(ref['resample']=='tasks')&(ref.stage==stage)].set_index('metric')
        if stage=='E2':
            e2eps=e.copy()
            boot=task_replicates(e,['N','R'],6)
            interval=verify_ci(100*(boot['q','R','I']/boot['q','N','I']-1),ref.loc['R_vs_N'])
            for arm in q.index:
                b=100*(1-ar.q[arm]/q[arm])
                check([q[arm],b,bv[arm]],ref.loc[['q_'+arm,'B_'+arm,'BV_'+arm],'estimate'])
                e2.append(dict(system=name,arm=arm,q1000=1000*q[arm],B=b,Bv=bv[arm],
                    rise_from_native_pct=100*(q[arm]/q.N-1),**(interval if arm=='R' else {})))
        else:
            branch='Residual' if name=='smol' else 'MLP'
            assert (e.loc[e.arm=='Full','vs_N_MSE']==0).all()
            L=(abs(q.MLP-q.N)-abs(q.Residual-q.N))/q.N
            gain=abs(bv[branch+'Random']-bv.N)-abs(bv[branch]-bv.N)
            boot=task_replicates(e,['N','Residual','MLP',branch+'Random'],4)
            q0=boot['q'].xs('I',axis=1,level='cov')
            v0=boot['V'].xs('I',axis=1,level='cov')
            va=boot['V'].xs('AR4',axis=1,level='cov')
            bb=100*(1-va/v0)
            draws[name]=(abs(q0.MLP-q0.N)-abs(q0.Residual-q0.N))/q0.N
            bd=abs(bb[branch+'Random']-bb.N)-abs(bb[branch]-bb.N)
            for key,value in [('Lq',L),('BV_gain_'+branch+'_vs_'+branch+'Random',gain)]:
                check(value,ref.loc[key,'estimate'])
                r2.append(dict(system=name,metric=key,value=value,
                    **verify_ci(draws[name] if key=='Lq' else bd,ref.loc[key])))
    d1=json.loads(read(C,name+'/deliver/out/decision.json'))
    d2=json.loads(read(G,name+'/deliver/out/decision.json'))
    assert d1['target']==d2['target']
    groups=json.loads(read(C,name+'/deliver/out/ranking.json'))['candidates']
    assert len(groups)==12
    for g in groups:
        assert all(h['q_R']>max(h['q_N'],h['q_C']) for h in g['halves'])==g['eligible']
        check(g['score'],min(h['A'] for h in g['halves']))
    assert max((g for g in groups if g['eligible']),key=lambda g:g['score'])['index']==d1['selected_index']
    controls=csv('AD-C','C_VLA/deliver/controls/'+name+'_audit').dropna(subset=['selected_for'])
    assert len(controls)==3 and not controls.all_pass.any()
    for c in d2['controls']:
        screen.append(dict(system=name,target=json.dumps(d1['target']),control=c['label'],
            rms_ratio=c['ratio'][0],mass_ratio=c['ratio'][1],eligible=c['eligible'],
            roughness_match_label=d2['qmatch']['label']))
    old=csv(G,path+'E2old_episodes')
    assert old.ctx.nunique()==80
    sub=pd.concat([old,e2eps[e2eps.ctx.isin(old.ctx)&(e2eps.arm=='R')]])
    v=sub.groupby(['arm','cov','task']).V.mean().groupby(level=[0,1]).mean().unstack()
    b=100*(1-v.AR4/v.I)
    ref=csv(G,path+'controls_stats').query("resample=='tasks' and metric=='JV'").set_index('stage')
    for group,estimate in [('E2old',b.loc[['Old1','Old2','Old3','Old4']].mean()-b.R),('Qmatch',b.Qmatch-b.R)]:
        check(estimate,ref.loc[group,'estimate'])
        ctrl.append(dict(system=name,group=group,JV=estimate))
save('E2',e2)
diff=csv(G,'stats/difference').query("stage=='R2' and resample=='tasks' and metric=='Lq'").iloc[0]
check(r2[0]['value']-r2[2]['value'],diff.estimate)
r2.append(dict(system='smol-pi',metric='Lq',value=r2[0]['value']-r2[2]['value'],
               **verify_ci(draws['smol']-draws['pi'],diff)))
save('R2',r2)
save('controls',ctrl)
save('screen',screen)
save('E3_controls_archived',csv(A,'arh/control/intervals').query("outcome=='JV'"))
w2=csv(A,'arh/old/W2_tasks')
check(abs(w2.pred-w2.actual)/w2.reference,w2.scaled_error)
ar=w2.query("family=='AR' and method=='score'")
assert (ar.pred<0).all() and (ar.actual<0).sum()==79
save('W2',w2.groupby(['system','family','method']).agg(tasks=('task','size'),
    episodes_per_task=('episodes_E','first'),MAE=('scaled_error','mean')).reset_index())
s3=csv(A,'arh/analysis/evaluation/task_errors').query("method=='score_cv' and direction in ['A','H']")
ref=csv(A,'arh/analysis/evaluation/planned_tests').query("family=='primary'").set_index(['system','direction'])
rows=[]
for key,v in s3.groupby(['system','direction']):
    assert len(v)==35
    S3=2*v.predicted.cov(v.actual)
    q=ref.loc[key]
    check(1e12*S3,1e12*q.estimate)
    rows.append(dict(system=key[0],direction=key[1],S=S3,archived_lo=q.adjusted_low,archived_hi=q.adjusted_high))
save('W3',rows)
r3=csv(A,'arh/analysis/recovery/task_distances').query("direction=='A' and arm in ['Residual','MLP']")
save('R3',r3.assign(improvement=r3.gain_vs_R>0).groupby(['system','arm']).improvement.sum().reset_index())
v='C_VLA5/deliver/evaluation/'
err=csv('Mechanism-Robotics',v+'task_errors')
check(abs(err.pred-err.target),err.abs_error)
save('development',err.assign(error_1e6=1e6*err.abs_error).groupby(['model','draws','method']).error_1e6.mean().reset_index())
rows=[]
for tab,key in [('offline_contexts','q3'),('closed_episodes','full_q3'),('closed_episodes','full_seam_q3')]:
    x=csv(G,'push/deliver/out/'+tab)
    if key=='q3':
        x=x[x.region=='sent8']
    x=x.pivot(index='reset',columns='arm',values=key)
    assert len(x)==200
    rows.append(dict(sample=tab,metric=key,reduction_pct=100*(1-x.AR04.mean()/x.iid.mean())))
save('push',rows)
save('sampler_archived',csv(A,'arh/reverse/out/diagnostics').query("domain=='normalized_state' and arm=='initial_only'"))
save('inputs',[dict(archive=a,member=b,sha256=c) for (a,b),c in index.items()])
print('Completed checks using',len(index),'archive members.')

