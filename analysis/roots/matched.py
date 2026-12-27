"""Post hoc local-CPU linear-in-data Conv Flow sensitivity analysis. No adaptation to H.
Reads original initialization tensors, training seed IDs and complete masks.
Usage: python matched.py PATH_TO_OUTPUTS [--out results] [--threads 2]
"""
import argparse, math,time,io
from pathlib import Path
import numpy as np
import pandas as pd
import torch as th
from root_control import Source,I,H,N,lag,root,bcoef,ci,cs,q
def params(archive,j):
    z='raw/A_flow_conv_%02d/train/'%j
    rows=archive.csv(z+'slots.csv')
    assert len(rows)==48
    ids=rows[rows.p.isin([.2,.8])].copy()
    hist=archive.arr(z+'radii.npy')[ids.index].T
    assert np.allclose((hist==8).mean(0),ids.p)
    w=th.load(archive.read(z+'0.pt'),map_location='cpu',weights_only=True)
    names=list(w);sz=[w[k][0].numel() for k in names]
    p=th.nn.Parameter(th.cat([w[k][ids.index.to_numpy().copy()].flatten(1) for k in names],dim=1))
    assert p.shape==(24,8965)
    def unpack(p):return {k:v.reshape(len(p),*w[k].shape[1:]) for k,v in zip(names,p.split(sz,dim=1))}
    assert np.all(ids.a==np.tile([.8,.8,-.8,-.8],6))
    assert np.all(ids.p==np.tile([.2,.8,.2,.8],6))
    return p,unpack,ids,th.from_numpy(np.ascontiguousarray(hist))
def batch(seeds,block):
    # Same default_rng ID, stream 20 (source), 21 (target), 23 (time), block size 100*64.
    gen=lambda s,j:np.random.default_rng([int(s)+(20+j)*2000000,block])
    n=6400
    r=lambda j:th.from_numpy(np.stack([gen(s,j).standard_normal((n,N)).astype('f') for s in seeds]))
    Z=r(0).repeat_interleave(4,0)
    A=th.from_numpy(np.stack([root(a**lag).astype('f') for a in [.8,-.8]]))
    X=(r(1)[:,None]@A[None]).repeat_interleave(2,1).reshape(-1,n,N)
    t=th.from_numpy(np.stack([gen(s,3).random(n,dtype='f') for s in seeds])).repeat_interleave(4,0)[...,None]
    perm=lambda x:x.reshape(len(x),100,64,-1).transpose(0,1).contiguous()
    return map(perm,[(1-t)*Z+t*X,X-Z,t])
index=th.arange(32)[None,:]-th.arange(32)[:,None]
rel=(index+8).clamp(0,16).flatten()
dist=index.abs().flatten()
def kmask(p,b,r):
    return (p[b+'pos'].index_select(-1,rel)*(dist[None,:]<=r[:,None])[:,None]).view(-1,2,32,32)
def fields(t):return th.cat([th.ones_like(t),t,t.square(),th.sin(math.pi*t),th.cos(math.pi*t)],dim=-1)
def explicit(p,x,t,r):
    """Direct model for independent numerical checks. Mean-centering is linear, SiLU'(0)=1/2."""
    h=x[...,None]*(p['input'][:,None,None,0]+t[...,None]*p['input'][:,None,None,3])
    h=h+(p['ib']+fields(t)[:,:,1:]@p['input'][:,6:10])[:,:,None]
    for b in ['a','b']:
        v=((h-h.mean(-1,keepdim=True))@p[b+'v'][:,None]).reshape(len(x),x.shape[1],32,2,16).transpose(2,3)
        y=kmask(p,b,r)[:,None]@v
        h=h+y.transpose(2,3).flatten(-2)@p[b+'pr'][:,None]
        h=h+.5*(h@p[b+'w'][:,None]+p[b+'b'][:,None])@p[b+'o'][:,None]+p[b+'d'][:,None]
    return (h@p['out'][:,None]+p['ob'][:,None])[...,0]
def equivalent(p,r):
    """Factor linear maps over the 3 x 3 temporal paths (identity + two heads per block)."""
    s=len(r)
    eye=th.eye(32,dtype=p['out'].dtype).expand(s,-1,-1)
    def block(b):
        T=th.cat([eye[:,None],kmask(p,b,r)],1)
        P=eye+.5*(p[b+'w']@p[b+'o'])
        bias=p[b+'d']+.5*(p[b+'b']@p[b+'o'])
        V=p[b+'v'];V=(V-V.mean(1,keepdim=True)).reshape(s,32,2,16).transpose(1,2)
        U=(p[b+'pr']@P).reshape(s,2,16,32)
        return T,th.cat([P[:,None],V@U],1),bias
    A,Pa,ba=block('a');B,Pb,bb=block('b')
    # Channel paths: every B head readout by each A head.
    ob=(Pb.flatten(1,2)@p['out']).view(s,3,32).transpose(1,2)
    oa=(Pa.flatten(1,2)@ob).reshape(s,3,32,3).transpose(1,2).reshape(s,32,9)
    # A temporal path followed by B, indices ordered [A,B].
    K=(B[:,None]@A[:,:,None]).flatten(1,2)
    stage1=th.cat([p['input'][:,0:1],p['input'][:,3:4],p['ib'],p['input'][:,6:10]],1)
    coeff=stage1@oa
    L=coeff[:,:2]@K.flatten(2)
    bias=coeff[:,2:]@K.sum(-1)
    extra=(ba@ob)@B.sum(-1)+bb@p['out']+p['ob']
    return L.reshape(s,2,32,32),th.cat([bias[:,0:1]+extra,bias[:,1:]],1)
def pred(p,x,t,r):
    L,b=equivalent(p,r)
    return x@L[:,0].transpose(1,2)+t*(x@L[:,1].transpose(1,2))+fields(t)@b
def verify(p,split,x,t,r):
    p=p.detach().double().requires_grad_()
    x=x[:,:3].double();t=t[:,:3].double()
    A=explicit(split(p),x,t,r); B=pred(split(p),x,t,r)
    d=float((A-B).abs().max().item())
    grad=lambda u:th.autograd.grad(u.square().sum(),p)[0]
    g=float((grad(A)-grad(B)).abs().max().item())
    assert d<1e-10 and g<1e-8,(d,g)
    return d,g
@th.no_grad()
def evaluate(w,split,ids):
    p=split(w.double())
    result=ids[['seed','a','p']].copy()
    for r in [1,8]:
        L,b=equivalent(p,th.full((len(ids),),r))
        A=th.eye(32,dtype=th.float64).expand(len(ids),-1,-1)
        c=th.zeros((len(ids),1,32),dtype=th.float64)
        for step in range(32):
            t=step/32;F=L[:,0]+t*L[:,1]
            bias=fields(c[:,:,:1]*0+t)@b
            c=c+(c@F.transpose(1,2)+bias)/32
            A=A+(F@A)/32
        A=A.numpy();c=c.numpy()[:,0]
        result['Y'+str(r)]=bcoef(A,0,ids.a.to_numpy())
        from root_control import metric
        result['Qwhite'+str(r)]=(metric(0)*(A@A.swapaxes(1,2)+c[:,:,None]*c[:,None,:])).sum((1,2))
        result['Qratio'+str(r)]=result['Qwhite'+str(r)]/q(ids.a.to_numpy())
        T=ids.a.to_numpy()[:,None,None]**lag
        result['CovRel'+str(r)]=np.linalg.norm(A@A.swapaxes(1,2)-T,axis=(1,2))/np.linalg.norm(T,axis=(1,2))
    return result
def train(archive,j,args):
    w,split,ids,hist=params(archive,j)
    opt=th.optim.Adam([w],lr=.0015)
    start=time.perf_counter()
    trace=[]
    for block in range(24):
        if block==16:opt.param_groups[0]['lr']=.0006
        xs,ys,ts=batch(ids.seed.unique(),block)
        for i in range(100):
            step=block*100+i
            opt.zero_grad(set_to_none=True)
            x,t,y=xs[i],ts[i],ys[i]
            if step==0:
                d,g=verify(w,split,x,t,hist[step])
                print('QA',j,d,g,flush=True)
            v=pred(split(w),x,t,hist[step])
            loss=(v-y).square().mean((1,2)).sum()
            loss.backward()
            opt.step()
        sec=time.perf_counter()-start
        print(j,step+1,loss.item()/24,round(sec,2),flush=True)
        assert th.isfinite(w).all().item()
        if args.smoke:break
    d1,g1=verify(w,split,x,t,hist[step])
    target=evaluate(w,split,ids)
    report=dict(shard=j,updates=step+1,initial_value=d,initial_gradient=g,final_value=d1,final_gradient=g1,seconds=sec)
    if not args.smoke:
        np.savez_compressed(args.out/('affine_weights_%d.npz'%j),**{k:v.detach().numpy() for k,v in split(w).items()})
    return target,report
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('base');ap.add_argument('--smoke',action='store_true');ap.add_argument('--out',type=Path,default=Path('results'));ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args()
    th.set_num_threads(args.threads)
    s=Source(args.base)
    args.out.mkdir(exist_ok=True,parents=True)
    results=[];qa=[]
    for j in range(4):
        rows,diagnostic=train(s,j,args)
        if args.smoke:print(diagnostic);break
        results.append(rows);qa.append(diagnostic)
        pd.concat(results,ignore_index=True).to_csv(args.out/'affine_arms.csv',index=False)
        pd.DataFrame(qa).to_csv(args.out/'affine_qa.csv',index=False)


