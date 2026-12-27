"""Validate trained affine PyTorch models against a second NumPy implementation.
Reports precise paired neural-versus-control and polar-decomposition diagnostics.
Usage: python compare.py [--out results]
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from root_control import H,I,lag,metric,bcoef,ci,cs,root,q
def direct(w,k,r):
    # Column i in the affine transfer is F(e_i) - F(0), using direct Euler trajectories.
    x=np.concatenate([np.zeros((1,32)),I],axis=0)
    delta=np.arange(32)[None]-np.arange(32)[:,None]
    z={name:v[k].astype('d') for name,v in w.items()}
    for j in range(32):
        t=j/32
        inp=np.zeros((33,32,16))
        inp[:,:,0]=x;inp[:,:,3]=t*x
        inp[:,:,6:10]=[t,t*t,math.sin(math.pi*t),math.cos(math.pi*t)]
        h=inp@z['input']+z['ib']
        for b in ['a','b']:
            y=(h-h.mean(-1,keepdims=True))@z[b+'v']
            V=[]
            for i in range(2):
                W=z[b+'pos'][i][np.clip(8+delta,0,16)]*(abs(delta)<=r)
                V.append(W@y[:,:,16*i:16*(i+1)])
            h=h+np.concatenate(V,axis=2)@z[b+'pr']
            h=h+.5*(h@z[b+'w']+z[b+'b'])@z[b+'o']+z[b+'d']
        x=x+(h@z['out']+z['ob'])[:,:,0]/32
    return (x[1:]-x[0]).T,x[0]
def polar(A,H,G):
    U,sv,V=np.linalg.svd(A,full_matrices=False)
    S=(U*sv)@U.T;O=U@V
    assert np.allclose(A,S@O,atol=1e-12)
    B=S@G@S
    residual=2*np.sum(G*(A@H@A.T-S@H@S))
    via_polar=2*np.sum(B*(O@H@O.T-H))
    bound=2*np.linalg.norm(B-np.trace(B)*I/32)*np.linalg.norm(O@H-H@O)
    assert abs(residual-via_polar)<1e-11 and abs(residual)<=bound+1e-11
    return residual,bound
def circular():
    Hc=.05*(np.minimum(lag,32-lag)==2)+.30*(np.minimum(lag,32-lag)==3)
    A=np.roll(I,1,axis=0)
    for crop in [0,8]:
        G=metric(crop)
        assert abs(polar(A,Hc,G)[0])<1e-12
        for j in range(30):
            w=np.random.default_rng(j).normal(size=32)/np.sqrt(32)
            C=np.stack([np.roll(w,k) for k in range(32)])
            assert abs(polar(C,Hc,G)[0])<1e-10
    # A two-tap zero-padded finite convolution need not commute with H.
    # Even with exact population white covariance and no nonlinearity the root predictor can fail.
    shift=A.copy();shift[0]=0
    A2=I+.5*shift
    error=polar(A2,H,metric(0))[0]
    assert abs(error-.02904924711724)<1e-10
    print('Finite two-tap convolution',error)
def verify(df,out):
    extra=[];errors=[]
    for shard in range(4):
        w=dict(np.load(out/('affine_weights_%d.npz'%shard)))
        for k in range(24):
            row=df.iloc[shard*24+k]
            item={}
            for r in [1,8]:
                A,c=direct(w,k,r)
                qa=q(row.a);T=row.a**lag
                cov=A@A.T
                Y=bcoef(A,0,row.a)
                err=polar(A,H,metric(0))[0]*100/qa
                pred=bcoef(root(cov),0,row.a)
                checks=[
                    Y-row['Y'+str(r)],
                    np.sum(metric(0)*(cov+np.outer(c,c)))-row['Qwhite'+str(r)],
                    np.linalg.norm(cov-T)/np.linalg.norm(T)-row['CovRel'+str(r)],
                    Y-pred-err,
                ]
                errors.append(max(abs(v) for v in checks))
                item['pred'+str(r)]=pred
                item['err'+str(r)]=err
            extra.append(item)
    print('max error in independent inference',max(errors),flush=True)
    assert max(errors)<1e-9
    return pd.concat([df,pd.DataFrame(extra)],axis=1)
def summarize(out):
    df=pd.read_csv(out/'affine_arms.csv')
    assert len(df)==96 and df.seed.nunique()==24 and df.groupby(['a','seed','p']).size().max()==1
    df=verify(df,out)
    df.to_csv(out/'affine_verified.csv',index=False)
    neural=pd.read_csv(out/'root_seed.csv').query("crop==0 and method=='flow'")
    r=[]
    for (a,s),d in df.groupby(['a','seed']):
        d=d.sort_values('p')
        f=cs(d[['Y1','Y8']].to_numpy().flatten())
        g=cs(d[['pred1','pred8']].to_numpy().flatten())
        for key,x in f.items():
            n=neural.query('a==@a and seed==@s and effect==@key')
            assert len(n)==2
            v=n.set_index('arch').measured.to_dict()
            r.append(dict(a=a,seed=s,effect=key,affine=x,root=g[key],root_error=x-g[key],neural_conv=v['conv'],conv_diff=v['conv']-x,neural_attn=v['transformer'],attn_diff=v['transformer']-x))
    D=pd.DataFrame(r);D.to_csv(out/'affine_seed.csv',index=False)
    result=[]
    for (a,k),d in D.groupby(['a','effect']):
        row=dict(a=a,effect=k)
        for col in D.columns[3:]:
            row.update(dict(zip([col,col+'_lo',col+'_hi'],ci(d[col]))))
        result.append(row)
    tab=pd.DataFrame(result);tab.to_csv(out/'affine_effects.csv',index=False)
    df.groupby(['a','p']).mean().to_csv(out/'affine_means.csv')
    print(tab.iloc[:,:18].round(4).to_string())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('results'));args=ap.parse_args()
    circular();summarize(args.out)

