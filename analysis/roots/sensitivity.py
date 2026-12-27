"""Secondary checks with the same finite evaluation samples as the learned neural model.
Usage: python sensitivity.py PATH_TO_OUTPUTS [--out results].
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from root_control import Source,I,H,lag,q,root,bcoef,ci,cs
from compare import direct
def check(args):
    z=Source(args.base)
    d=pd.read_csv(args.out/'affine_arms.csv')
    prev=pd.read_csv(args.out/'root_arms.csv')
    prev=prev[(prev.method=='flow')&(prev.arch=='conv')&(prev.crop==0)].set_index(['seed','a','p','radius'])
    cal={};rows=[]
    for shard in range(4):
        label='A_flow_conv_%02d'%shard
        wt=dict(np.load(args.out/('affine_weights_%d.npz'%shard)))
        ids=z.csv('raw/'+label+'/ids.csv')
        prior=z.arr('tables/covariance/'+label+'.npz')['cov'][:,0]
        for k in range(24):
            arm=d.iloc[shard*24+k]
            seed=int(arm.seed);a=arm.a;p=arm.p
            u=np.random.default_rng(seed+2_000_000*16).standard_normal((2048,32)).astype('f')
            v=np.random.default_rng(seed+2_000_000*8).standard_normal((4096,32)).astype('f')
            pert=[(u.astype('d')@root(I+sign*H)).astype('f') for sign in [1,-1]]
            target=a**lag
            for r in [1,8]:
                A,c=direct(wt,k,r)
                finite=[np.diff(Z@A.T+c,3,axis=-1).__pow__(2).mean(-1) for Z in pert]
                mask=(ids.seed==seed)&(ids.a==a)&(ids.p==p)&(ids.radius==r)
                assert mask.sum()==1
                cov_neural=prior[mask][0];cov_affine=np.cov((v@A.T+c).T)
                exact=arm['Y'+str(r)]
                assert abs(bcoef(A,0,a)-exact)<1e-9
                neural=prev.loc[(seed,a,p,r)].measured
                shared=100*(finite[0]-finite[1]).mean()/q(a)
                rows.append(dict(a=a,seed=seed,p=p,r=r,neural=neural,exact=exact,shared=shared,
                                 conv_cov=np.linalg.norm(cov_neural-target)/np.linalg.norm(target),
                                 affine_cov=np.linalg.norm(cov_affine-target)/np.linalg.norm(target)))
    f=pd.DataFrame(rows);f.to_csv(args.out/'affine_crn_arms.csv',index=False)
    vec=[]
    for (a,s),group in f.groupby(['a','seed']):
        for key,x in cs(group.sort_values(['p','r'])[['neural','exact','shared']].to_numpy()).items():
            vec.append(dict(a=a,seed=s,effect=key,neural=x[0],exact=x[1],shared=x[2],diff_exact=x[0]-x[1],diff_shared=x[0]-x[2]))
    v=pd.DataFrame(vec);out=[]
    for (a,k),d in v.groupby(['a','effect']):
        r=dict(a=a,effect=k)
        for m in ['neural','exact','shared','diff_exact','diff_shared']:
            r.update(dict(zip([m,m+'_lo',m+'_hi'],ci(d[m]))))
        out.append(r)
    g=pd.DataFrame(out)
    g.to_csv(args.out/'affine_crn_effects.csv',index=False)
    print(g.round(4).to_string(index=False))
    print(f.groupby(['a','p','r'])[['conv_cov','affine_cov']].mean())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('base');ap.add_argument('--out',type=Path,default=Path('results'))
    check(ap.parse_args())

