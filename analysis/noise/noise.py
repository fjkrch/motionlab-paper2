"""Re-score locked predictions using original pairs, without loading any checkpoint.
Usage: python noise.py --archives /path/to/outputs --out results
Requires NumPy, pandas, SciPy. Python 3.10+.
"""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import t

def sha(b):
    return sha256(b).hexdigest()

def loadz(b):
    return np.load(BytesIO(b),allow_pickle=False)

def read(z,name):
    return pd.read_csv(BytesIO(z.read(name)))

def ci(x,coverage=.95):
    x=np.array(x);n=len(x)
    m=x.mean();se=x.std(ddof=1)/np.sqrt(n)
    d=t.ppf((1+coverage)*.5,n-1)*se
    return dict(n=n,estimate=m,se=se,lo=m-d,hi=m+d,coverage=coverage)

def ratio(x,y):
    # Delete-one-training-seed jackknife for ratio of moments.
    r=x.mean()/y.mean()
    reps=(x.sum()-x)/(y.sum()-y)
    se=reps.std(ddof=0)*np.sqrt(len(y)-1)
    d=t.ppf(.975,len(y)-1)*se
    return dict(n=len(x),estimate=r,se=se,lo=r-d,hi=r+d,coverage=.95)

def mix_losses(z,c,files):
    pre=f'sealed/{c}/'
    seal=json.loads(z.read(pre+'seal.json'))
    plan_bytes=z.read('protocol.json');plan=json.loads(plan_bytes)
    for k,h in seal['files'].items():
        assert sha(z.read(pre+k))==h
    for k,h in seal['source_code'].items():assert sha(z.read(k))==h
    assert sha(z.read('candidate_bank.npz'))==seal['canonical']==plan['gpu_files']['candidate_bank.npz']
    assert sha(z.read('bank.json'))==seal['bank']
    cal=loadz(z.read('candidate_bank.npz'))
    groups=cal['group'];K=cal['K']
    assert K.shape==(100,32,32) and sha(K.astype('<f8').tobytes())=='bdbe8ce84cc35df430c0f0f21401ab3e8f3a209d0c6b8821da5b131ac11ba0d1'
    meta=read(z,pre+'ids.csv').set_index('model_id')
    f=loadz(z.read(pre+'forecast.npz'))
    assert len(meta)==meta.index.nunique()==seal['slots']==(384 if c=='old' else 192)
    assert set(meta.index)==set(f['model_id']) and np.array_equal(f['direction'][:100],groups)
    meta=meta.loc[f['model_id']];seeds=meta.seed.unique()
    assert len(seeds)==24 and meta.groupby('seed').size().nunique()==1
    assert meta.reset_index().groupby(['seed','a','p','arch','method']).size().eq(1).all()
    assert set(meta.a)=={-.8,.8} and set(meta.p)=={.2,.8} and set(meta.method)=={'flow','ddpm'}
    assert set(meta.arch)==({'conv','transformer'} if c=='old' else {'transformer'})
    m=len(meta); n=plan['pairs'][c]
    assert n==(512 if c=='old' else 256)
    # Compute per-checkpoint, per-probe statistics in raw units before scaling.
    halves=np.zeros((m,100,2));varmean=np.zeros((m,100))
    method=list(f['methods']);pred=f['pred'][:,:,:100].copy()
    gpred=np.zeros((3,m,100));seen=set()
    for group in meta.group.unique():
        path='out/main/'+group
        rec=json.loads(z.read(path+'.json'))
        raw_bytes=z.read(path+'.npz')
        assert sha(raw_bytes)==rec['sha'] and sha(plan_bytes)==rec['protocol']
        assert seal['utc']<plan['utc']<rec['started']<rec['utc']
        x=loadz(raw_bytes)
        idx=meta.index.get_indexer(x['model_id'])
        assert (idx>=0).all() and len(set(idx))==len(idx) and not set(idx)&seen and (meta.group.iloc[idx]==group).all()
        seen.update(idx)
        v=x['raw'];assert v.shape==(len(idx),100,n) and np.isfinite(v).all()
        h=v.reshape(len(idx),100,2,n//2).mean(axis=-1)
        # Difference in wide +/- minus difference in short +/- for each half.
        a=x['means']
        np.testing.assert_allclose(h,a[:,:,1,:,0]-a[:,:,1,:,1]-a[:,:,0,:,0]+a[:,:,0,:,1],rtol=1e-11,atol=1e-10)
        # The archive keeps complete generated signals at a stride of 96.
        q=np.square(np.diff(x['replay'].astype(float),n=3,axis=-1)).mean(-1)
        err=np.max(abs(q[:,:,1,:,0]-q[:,:,1,:,1]-q[:,:,0,:,0]+q[:,:,0,:,1]-v[:,:,::96]))
        assert err<1e-9
        halves[idx]=h;varmean[idx]=v.var(axis=2,ddof=1)/n
        if c=='old':
            name='gradient/'+group+'.npz';b=z.read(name)
            assert sha(b)==plan['local'][name]
            g=loadz(b);assert np.array_equal(g['model_id'],x['model_id'])
            gpred[:,idx,:]=g['pred'][:,:,:100]
        files.append(dict(cohort=c,shard=group,n_pairs=n,slots=len(idx),q3_replay_max_error=err,forecast_sha=seal['files']['forecast.npz'],eval_sha=rec['sha'],sealed=seal['utc'],protocol=plan['utc'],start=rec['started']))
    assert len(seen)==m
    if c=='old':
        method+=['pathwise']
        pred=np.concatenate((pred,gpred[...,None]),-1)
    assert np.array_equal(f['draws'],[1024,2048,4096] if c=='old' else [4096]) and np.isfinite(pred).all()
    a=meta.a.to_numpy();scale=100/(20-30*a+12*a**2-2*a**3)
    return meta,seeds,groups,K,halves,varmean,pred,method,scale

def experiment(z,c,data):
    meta,seeds,groups,K,halves,varmean,pred,methods,scale=mix_losses(z,c,data['integrity'])
    def byseed(x):
        assert x.shape[0]==len(meta)
        # No assumption on the row ordering within or across batches.
        flat=x.reshape(len(meta),-1).mean(1)
        return np.array([flat[idx].mean() for idx in indices])
    indices=[np.flatnonzero(meta.seed.to_numpy()==s) for s in seeds]
    check=read(z,'summary/primary_vectors.csv').query('cohort==@c').set_index('seed').loc[seeds]
    accuracy=read(z,'tables/accuracy.csv')
    n=512 if c=='old' else 256
    ref=accuracy[(accuracy.cohort==c)&(accuracy.pairs==n)].set_index(['draws','family','method','metric']).estimate
    labels={'Mixed':groups=='mixed','Long':groups=='long','Far':groups=='far','Nonstationary':groups=='nonstationary','Far+Nonstationary':np.isin(groups,['far','nonstationary']),'All':np.ones(100,bool)}
    assert [sum(i) for i in labels.values()]==[25,25,25,25,50,100]
    for family,mask in labels.items():
        u,v=(halves[:,mask]*scale[:,None,None]).transpose(2,0,1)
        y=(u+v)/2
        signal=byseed(u*v);noise=byseed(.25*(u-v)**2)
        var=byseed(varmean[:,mask]*scale[:,None]**2)
        hh=dict(cohort=c,family=family,n_pairs=n)
        for metric,values in dict(signal2=signal,noise2=noise,noise2_all=var,signal2_all=byseed(y*y)-var).items():
            data['noise'].append(dict(**hh,metric=metric,**ci(values)))
        data['noise'].append(dict(**hh,metric='SNR',**ratio(signal,noise)))
        data['noise'].append(dict(**hh,metric='SNR_all',**ratio(byseed(y*y)-var,var)))
        for j,d in enumerate([1024,2048,4096] if c=='old' else [4096]):
            results={}
            for mi,name in enumerate(methods):
                b=pred[j,:, :,mi][:,mask]
                r=(b-u)*(b-v);e=b-y
                loss=byseed(r);sq=byseed(e*e);mae=byseed(abs(e));bias=byseed(e)
                assert np.max(abs(sq-noise-loss))<1e-9
                assert abs(ref.loc[(d,family,name,'split_MSE')]-loss.mean())<1e-9
                assert abs(ref.loc[(d,family,name,'MAE')]-mae.mean())<1e-9
                header=dict(**hh,draws=d,method=name)
                metrics={'MAE':mae,'split_mse':loss,'observed_mse':sq,'all_pairs_mse':sq-var,
                         'raw_MAE':byseed(abs(e)/scale[:,None]),'raw_split_mse':byseed(r/scale[:,None]**2),'bias':bias}
                results[name]=metrics
                for field,values in metrics.items():
                    data['forecasts'].append(dict(**header,metric=field,**ci(values)))
                if name!='zero':
                    slope=ratio(byseed(b*y),byseed(b*b))
                    data['calibration'].append(dict(**header,metric='slope_through_zero',**slope))
                    data['calibration'].append(dict(**header,metric='prediction_power',**ci(byseed(b*b))))
                if d==4096:
                    for i,s in enumerate(seeds):
                        data['seed_scores'].append(dict(**header,seed=s,**{name:value[i] for name,value in metrics.items()},signal2=signal[i],noise2=noise[i],noise2_all=var[i]))
            for base in ('ridge_map','zero','score_cv','achieved_root'):
                for metric in ('MAE','split_mse','raw_MAE','raw_split_mse'):
                    gain=results[base][metric]-results['quadratic'][metric]
                    reg=family=='Far+Nonstationary' and d==4096 and base in ('ridge_map','zero') and metric=='MAE'
                    if family=='Far+Nonstationary' and d==4096 and metric=='MAE' and base!='achieved_root':
                        col={'ridge_map':'ridge','zero':'zero','score_cv':'score'}[base]+'_minus_quadratic'
                        np.testing.assert_allclose(gain,check[col],rtol=0,atol=1e-11)
                    if metric=='split_mse':
                        np.testing.assert_allclose(gain,results[base]['observed_mse']-results['quadratic']['observed_mse'],rtol=0,atol=1e-10)
                    data['contrasts'].append(dict(**hh,draws=d,contrast=base+'_minus_quadratic',metric=metric,
                                                 **ci(gain,.9875 if reg else .95)))
                for name in ['quadratic','ridge_map'] if c=='old' and base=='zero' and j<2 else []:
                    mi=methods.index(name)
                    p=pred[j+1,:,:,mi][:,mask]-pred[j,:,:,mi][:,mask]
                    data['calibration'].append(dict(**hh,draws=d,method=name,metric='squared_change_when_doubling',**ci(byseed(p*p))))
    # Quantify input energy changes and geometry of the directions.
    for idx,k in enumerate(K):
        distances=np.abs(np.subtract.outer(np.arange(32),np.arange(32)))
        q=[2*np.trace(d@k@d.T)/len(d) for j in (1,2,3) for d in [np.diff(np.eye(32),n=j,axis=0)]]
        assert abs(q[0])<1e-12 and abs(q[2])<1e-12
        u,v=(halves[:,idx]*scale[:,None]).T
        h=dict(cohort=c,index_0=idx,family=groups[idx],input_Q1=q[0],input_Q2=q[1],input_Q3=q[2],frobenius2=(k*k).sum(),
               lag_energy_center=(distances*k*k).sum()/(k*k).sum(),signal2=(u*v).mean(),noise2=.25*((u-v)**2).mean())
        for name in ('zero','ridge_map','quadratic'):
            b=pred[-1,:,idx,methods.index(name)]
            h[name+'_mae']=abs(b-(u+v)/2).mean()
            h[name+'_split_mse']=((b-u)*(b-v)).mean()
        data['directions'].append(h)
    return set(seeds)


def earlier_comparison(z,data):
    # Earlier fixed-radius cohort, disjoint training seeds and a different target.
    pre='arh/synth/deliver/'
    frames=[read(z,pre+k+'.csv') for k in ('response_means','iid_predictions','predictor_by_cohort')]
    obs,pred,ref=frames
    obs=obs[obs.cohort=='factorial']
    key=['seed','model','a']
    assert len(obs)==192 and obs.seed.nunique()==12
    for f,metric,col1,col2,den in [('A','AR','ar','iid',1),('H','H10','H_p10','H_m10',2),('A','A025','A_p025','A_m025',.5),('H','H025','H_p025','H_m025',.5)]:
        q=obs.merge(pred[pred.family==f][key+['q_ref','ridge','scalar','zero','quadratic_cv','score_cv']],on=key,validate='1:1')
        assert len(q)==192
        test=(q[col1]-q[col2])/den
        for name in ('zero','scalar','ridge','quadratic_cv','score_cv'):
            loss=100*(test-q[name]).abs()/q.q_ref
            est=ci(loss.groupby(q.seed).mean())
            point=ref[(ref.cohort=='factorial')&(ref.outcome==metric)&(ref.predictor==name)&(ref.measure=='normalized')]['mean'].item()
            assert abs(point*100-est['estimate'])<1e-7
            data['earlier_ar'].append(dict(metric=metric,method=name,**est))

def orientation(z,data):
    # H and phase-zero OHO used common bases within each paired draw.
    meta=read(z,'sealed/old/ids.csv').set_index('model_id')
    f=loadz(z.read('sealed/old/forecast.npz'));meta=meta.loc[f['model_id']]
    assert f['direction'][-2:].tolist()==['H','OHO']
    coeff=f['pred'][-1,:,-2:,:]
    raw=np.zeros((384,2,2048))
    protocol=sha(z.read('protocol.json'))
    seen=set()
    for g in meta.group.unique():
        path='out/orientation/'+g;rec=json.loads(z.read(path+'.json'))
        a=z.read(path+'.npz')
        assert rec['sha']==sha(a) and protocol==rec['protocol']
        x=loadz(a);ix=meta.index.get_indexer(x['model_id'])
        assert (ix>=0).all() and not set(ix)&seen
        raw[ix]=x['raw'];seen.update(ix)
    assert len(seen)==384
    scale=100/(20-30*meta.a+12*meta.a**2-2*meta.a**3)
    y=raw.reshape(384,2,2,1024).mean(axis=-1)*scale.to_numpy()[:,None,None]
    assert (y[:,0]*y[:,1]<0).all()
    for a in (.8,-.8):
        idx=np.flatnonzero(meta.a.to_numpy()==a)
        def s(x):return pd.Series(x[idx]).groupby(meta.seed.iloc[idx].to_numpy()).mean().to_numpy()
        m=y.mean(-1)
        for metric,val in [('M_H',m[:,0]),('M_OHO',m[:,1]),('shift',m[:,1]-m[:,0]),('phase_residual',m[:,1]+.6*m[:,0]),('phase_residual2',(y[:,1]+.6*y[:,0]).prod(axis=-1))]:
            data['phase'].append(dict(a=a,metric=metric,**ci(s(val))))
        for name in ('quadratic','ridge_map','achieved_root'):
            b=coeff[:,:,list(f['methods']).index(name)]
            d=b[:,1]+.6*b[:,0]
            data['phase'].append(dict(a=a,metric=name+'_Kstar_derivative_times_two',**ci(s(d))))
            u,v=(y[:,1]+.6*y[:,0]).T
            data['phase'].append(dict(a=a,metric=name+'_phase_split_mse',**ci(s((d-u)*(d-v)))))

def theory(data):
    # Exact checks via integer matrices B=4I+U1 with A=B/sqrt(18).
    from fractions import Fraction as F
    n=32;d=np.abs(np.subtract.outer(np.arange(n),np.arange(n)));I=np.eye(n,dtype=np.int64)
    U=lambda i:(d==i).astype(np.int64)
    H20=U(2)+6*U(3)
    b=4*I+U(1)
    wide=b[:,np.arange(n).reshape(4,8)[:,[7,5,3,1,6,4,2,0]].ravel()]
    assert np.array_equal(b@b.T,wide@wide.T)
    assert (d[b!=0].max(),d[wide!=0].max())==(1,8)
    signs=np.array([1,-1,-1,1,1]);O=[np.diag(signs[(np.arange(n)+j)%5]) for j in range(5)]
    assert np.array_equal(sum(o@H20@o for o in O),-3*H20)
    K100=5*O[0]@H20@O[0]+3*H20
    assert np.abs(K100).sum(axis=-1).max()<=70
    for j in (1,2,3):
        L=np.diff(I,n=j,axis=0)
        assert np.trace(L@K100@L.T)==0
    G29=L.T@L
    D=(wide.T@G29@wide-b.T@G29@b)
    def effect(P,f):return F(2*int(np.trace(D@P)),29*18*f)
    for label,P,f,ex in [('H',H20,20,[F(-443,145),F(2617,1305)]),('Kstar',K100,100,[F(1124,6525),F(-4028,2175)])]:
        p=effect(P,f);q=effect(O[0]@P@O[0],f)
        assert [p,q]==ex
        vals,V=np.linalg.eigh(D/(29*18));ks,W=np.linalg.eigh(P/f)
        extrema=[]
        for r in (np.arange(n)[::-1],np.arange(n)):
            A=V@W[:,r].T
            bound=2*(vals@ks[r])
            np.testing.assert_allclose(bound,2*np.trace(D@A@P@A.T)/(29*18*f))
            extrema.append(bound)
        assert extrema[0]<=min(p,q)<max(p,q)<=extrema[1]
        data['analytic'].append(dict(probe=label,m0=str(p),m1=str(q),lower_bound_MAE=str(abs(p-q)/2),unrestricted_min=extrema[0],unrestricted_max=extrema[1]))
    g3=lambda k:10*(12*F(1,20)**k-2*F(3,10)**k)
    h3=lambda k:10*(-30*F(1,10)**k+12*F(1,4)**k)
    assert g3(1)==h3(1)==0 and g3(3)==F(-525,1000) and h3(3)==F(1575,1000)
    for k in range(3,102,2):assert g3(k)<g3(k+2)<0<h3(k+2)<h3(k)

if __name__=='__main__':
    from collections import defaultdict
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    data=defaultdict(list)
    theory(data)
    with ZipFile(args.archives/'MotionLab-Mechanism-Prediction.zip') as z:
        old=experiment(z,'old',data)
        new=experiment(z,'new',data)
        assert not old.intersection(new)
        orientation(z,data)
    with ZipFile(args.archives/'MotionLab-AR-vs-H-Evidence.zip') as z:
        earlier_comparison(z,data)
    args.out.mkdir(parents=True,exist_ok=True)
    for k,v in sorted(data.items()):
        print(k,len(v))
        pd.DataFrame(v).to_csv(args.out/(k+'.csv'),index=False)

