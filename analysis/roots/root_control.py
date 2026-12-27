"""Reproduce V5 white-root analysis and independently reconstructed population control.
Usage: python root_control.py path/to/outputs [--out results]
Default includes raw FP32 replay with no extraction. --tables skips raw-array cross-checks only.
"""
from pathlib import Path
import argparse,io,hashlib,json,zipfile
import numpy as np
import pandas as pd
from scipy.stats import t as student
N=32
I=np.eye(N)
lag=abs(np.subtract.outer(np.arange(N),np.arange(N)))
H=.05*(lag==2)+.30*(lag==3)
def metric(crop):
    V=np.diff(I[crop:N-crop],n=3,axis=0)
    return V.T@V/len(V)
def q(a):return 20-30*a+12*a*a-2*a**3
def root(C):
    lam,U=np.linalg.eigh(C)
    assert lam.min()>0
    A=(U*np.sqrt(lam)[...,None,:])@U.swapaxes(-1,-2)
    assert np.max(abs(A@A-C))<2e-11
    return A
def bcoef(A,crop,a):
    return 200*np.sum((A@H@A.swapaxes(-1,-2))*metric(crop),axis=(-1,-2))/q(a)
class Source:
    def __init__(self,base):
        self.z=zipfile.ZipFile(Path(base)/'MotionLab-AD-A-E2.zip')
        self.ref={k:v for v,k in [s.split(maxsplit=1) for s in self.z.read('SHA256SUMS').decode().splitlines()]}
    def read(self,k):
        b=self.z.read(k)
        assert hashlib.sha256(b).hexdigest()==self.ref[k],k
        return io.BytesIO(b)
    def csv(self,k):return pd.read_csv(self.read(k))
    def arr(self,k):return np.load(self.read(k),allow_pickle=False)
def ci(v):
    v=np.asarray(v);n=len(v);m=v.mean();se=v.std(ddof=1)/np.sqrt(n);h=student.ppf(.975,n-1)*se
    return [m,m-h,m+h]
def cs(x):
    a,b,c,d=x
    return dict(short20=a,wide20=b,short80=c,wide80=d,M20=b-a,M80=d-c,M=(b-a+d-c)/2,T=(c+d-a-b)/2,J=(d-c)-(b-a))
def getrows(s,raw):
    arms=s.csv('tables/A_arms.csv')
    result=[]
    for label,z in arms.groupby('label'):
        arm=z.sort_values('i').reset_index(drop=True);key='raw/'+label+'/'
        ids=s.csv(key+'ids.csv')
        pd.testing.assert_frame_equal(ids,arm[ids.columns])
        assert len(arm)==84 and np.array_equal(arm.i,np.arange(84))
        m=json.load(s.read(key+'calibration.json'));r=json.load(s.read(key+'color.json'))
        assert m['weight_sha']==r['weights']==s.ref[key+'train/2400.pt'] and m['steps']==2400
        assert m['cal_sha']==s.ref[key+'cal.npy']
        C=s.arr('tables/covariance/'+label+'.npz')['cov']
        assert C.shape==(84,2,32,32)
        if raw:
            for j,nm in enumerate(['cal','audit','plus','minus']):
                mat=s.arr(key+nm+'.npy')
                if j<2:
                    assert mat.shape==(84,4096,32)
                    err=max(np.max(abs(np.cov(row.T)-cov)) for row,cov in zip(mat,C[:,j]))
                    assert err<1e-12
                else:
                    assert mat.shape==(84,2048,32)
                    assert s.ref[key+nm+'.npy']==r['sha256'][nm+'.npy']
                    for crop,k in [(0,nm),(8,nm+'_center')]:
                        v=np.mean(np.diff(mat[:,:,crop:32-crop].astype('d'),3,axis=-1)**2,axis=(1,2))
                        assert max(abs(v-arm[k]))<1e-10
                del mat
        for crop,nm in [(0,''),(8,'_center')]:
            arm2=arm[ids.columns].copy();arm2['crop']=crop;arm2['label']=label
            arm2['measured']=100*(arm['plus'+nm]-arm['minus'+nm])/q(arm.a)
            assert max(abs(arm['Y'+nm]-arm2.measured))<1e-10
            vals=bcoef(root(C),crop,arm.a.to_numpy()[:,None])
            arm2['predicted']=vals[:,0];arm2['audit_predicted']=vals[:,1]
            arm2['residual']=arm2.measured-arm2.predicted
            arm2['audit_residual']=arm2.measured-arm2.audit_predicted
            result.append(arm2[arm2.p.isin([.2,.8])])
    df=pd.concat(result,ignore_index=True)
    assert len(df)==1536 and df.seed.nunique()==24
    return df
def metrics(arms):
    keys=['crop','method','arch','a','seed']
    vals=['measured','predicted','residual','audit_predicted','audit_residual']
    rows=[]
    for k,df in arms.groupby(keys):
        ordered=df.sort_values(['p','radius'])
        assert ordered.slot.nunique()==2
        assert list(zip(ordered.p,ordered.radius))==[(.2,1),(.2,8),(.8,1),(.8,8)]
        for effect,v in cs(ordered[vals].to_numpy()).items():
            rows.append(dict(zip(keys+['effect']+vals,[*k,effect,*v])))
    block=pd.DataFrame(rows);agg=[]
    for (c,a,e),sub in block.groupby(['crop','a','effect']):
        for m in ['all','ddpm','flow']:
            for ar in ['all','conv','transformer']:
                f=sub[(sub.method==m if m!='all' else sub.method!='all')&(sub.arch==ar if ar!='all' else sub.arch!='all')]
                v=f.groupby('seed')[vals].mean()
                assert len(v)==24
                r=dict(crop=c,a=a,effect=e,method=m,arch=ar)
                for k in vals:
                    r.update(dict(zip([k,k+'_lo',k+'_hi'],ci(v[k]))))
                r['rmse']=np.mean(v.residual**2)**.5
                r['pooled_seed_r']=np.corrcoef(v.measured,v.predicted)[0,1]
                r['rmse_zero']=np.mean(v.measured**2)**.5
                agg.append(r)
    return block,pd.DataFrame(agg)
def lin(a,p,u,v):
    # At each Euler time, population MSE of linear prediction of X-Z from (1-t)Z+tX.
    # Explicit normal equations over finite shifts, verified against a second construction.
    d=np.arange(-v,v+1);m=abs(d)<=u
    w=p+(1-p)*np.outer(m,m);w0=p+(1-p)*m
    od=abs(d[:,None]-d)
    count=N-np.maximum(0,np.maximum.outer(d,d))+np.minimum(0,np.minimum.outer(d,d))
    S=np.stack([np.eye(N,k=int(j)) for j in d])
    C=a**lag
    A=np.stack([I.copy(),I.copy()])
    for t in np.arange(32)/32:
        c=(1-t)**2*(od==0)+t*t*a**od
        b=t*a**abs(d)-(1-t)*(d==0)
        g=np.linalg.solve(count*w*c,w0*(N-abs(d))*b)
        U=(1-t)**2*I+t*t*C;V=t*C-(1-t)*I
        L=np.zeros((len(d),len(d)));rhs=np.zeros(len(d));P=[]
        for z,weight in [(S*m[:,None,None],1-p),(S,p)]:
            L+=weight*((z@U).reshape(len(d),-1)@z.reshape(len(d),-1).T)
            rhs+=weight*(z*V).sum((1,2))
            P.append((z*g[:,None,None]).sum(0))
        assert np.max(abs(g-np.linalg.solve(L,rhs)))<1e-11
        A=(I+np.stack(P)/32)@A
    return bcoef(A,0,a)
def analytical():
    rows=[]
    for a in [.8,-.8]:
        for u,v in [(1,8),(2,16)]:
            y=cs(np.concatenate([lin(a,p,u,v) for p in [.2,.8]]))
            rows.append(dict(a=a,short=u,wide=v,**y))
    return pd.DataFrame(rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('base');ap.add_argument('--tables',action='store_true');ap.add_argument('--out',type=Path,default=Path('results'));args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pop=analytical()
    pop.to_csv(args.out/'linear_population.csv',index=False)
    print(pop.to_string(index=False),flush=True)
    arms=getrows(Source(args.base),not args.tables)
    blocks,summary=metrics(arms)
    for name,f in [('root_arms',arms),('root_seed',blocks),('root_effects',summary)]:f.to_csv(args.out/(name+'.csv'),index=False)
    print(summary.query("method=='all' and arch=='all' and effect in ['M','J']").to_string(index=False))

