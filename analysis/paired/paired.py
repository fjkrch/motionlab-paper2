"""Regenerate the mixed-mask and routing analyses from two intact archives, without a GPU.
python paired.py --archives path/to/outputs --out path/to/tables
Required: Python 3.11+, numpy, scipy, pandas. No PyTorch checkpoint deserialization.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd
from scipy.stats import t

class Records:
    """Check SHA-256 against archived manifests on every member that is read."""
    def __init__(self,f):
        self.f=f
        self.z=zipfile.ZipFile(f)
        lines=self.z.read('SHA256SUMS').decode().splitlines()
        self.hashes={n:h for h,n in [x.split(maxsplit=1) for x in lines]}
        self.touched=set()
    def read(self,n):
        r=self.z.read(n)
        assert hashlib.sha256(r).hexdigest()==self.hashes[n],n
        self.touched.add(n)
        return r
    def js(self,n):return json.loads(self.read(n))
    def csv(self,n):return pd.read_csv(io.BytesIO(self.read(n)))
    def data(self,n):return np.load(io.BytesIO(self.read(n)),allow_pickle=False)
    def check(self,n,h):
        self.read(n)
        assert self.hashes[n]==h
    def lock(self,n):
        lock=self.js(n)
        for key,h in lock['source'].items():self.check(key,h)
        return lock
    def save(self):
        return pd.DataFrame([dict(archive=self.f.name,member=n,sha256=self.hashes[n]) for n in sorted(self.touched)])

def q3(y):
    # Apply the stencil directly instead of using np.diff like the original analysis.
    u=y.astype('d')
    z=(u[...,3:]-u[...,:-3])+3*(u[...,1:-2]-u[...,2:-1])
    return np.mean(z*z,axis=-1)
def qtarget(a):return 20-30*a+12*a**2-2*a**3
def generator(s,v):return np.random.default_rng(int(s)+2_000_000*v)
def delta(x,y,tol=1e-9):
    d=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    assert d<tol,d
    return d
def compare(new,old,keys,cols,tol=1e-9):
    z=new.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_original'))
    assert len(z)==len(new)==len(old)
    return max(delta(z[k+'_new'],z[k+'_original'],tol) for k in cols)

def mixed(A):
    lock=A.lock('protocol_lock.json')
    assert lock['updates']==2400 and lock['seeds_A']==24
    assert set(lock['A'])==set(931501+113*i for i in range(24))
    assert A.csv('pilot/white_gate_2400.csv').passed.all()
    assert A.js('pilot/selected.json')['steps']==2400
    A.read('pilot.py')
    auth=A.js('A_clearance.json')
    A.check('color_eval.py',auth['program'])
    A.check('protocol_lock.json',auth['protocol'])
    rows=[];count=[]
    for method in ('flow','ddpm'):
        for arch in ('conv','transformer'):
            for i in range(4):
                lab=f'A_{method}_{arch}_{i:02d}'
                b=f'raw/{lab}/'
                ids=A.csv(b+'ids.csv')
                stat=A.csv(b+'train/slots.csv')
                radius=A.data(b+'train/radii.npy')
                assert len(ids)==84 and len(stat)==48 and radius.shape==(48,2400)
                assert (ids.arch==arch).all() and (ids.method==method).all()
                assert (ids.dist=='gaussian').all()
                assert set(ids.seed)==set(lock['A'][i*6:i*6+6])
                keys=['method','arch','seed','a','p','dist']
                assert ids[keys].reset_index(drop=True).equals(stat.loc[ids.slot,keys].reset_index(drop=True))
                assert (stat.steps==2400).all() and (stat.wide==stat.p*2400).all()
                assert (stat.allocated==(8965 if arch=='conv' else 13061)).all()
                assert ((stat.allocated-stat.nonzero_gradient_first100)==320+(stat.p==0)*56).all()
                for j,r in stat.iterrows():
                    perm=generator(r.seed,3).random((120,20)).argsort(axis=1).reshape(-1)
                    assert np.array_equal(np.where(perm<int(20*r.p),8,1),radius[j])
                meta=A.js(b+'color.json');cal=A.js(b+'calibration.json')
                assert meta['weights']==cal['weight_sha'] and meta['authorization']==A.hashes['A_clearance.json']
                A.check(b+'train/2400.pt',meta['weights'])
                assert cal['steps']==2400 and cal['protocol_sha']==A.hashes['protocol_lock.json']
                for name in ['plus','minus']:
                    arr=A.data(b+name+'.npy')
                    assert arr.shape==(84,2048,32)
                    assert meta['sha256'][name+'.npy']==A.hashes[b+name+'.npy']
                    ids[name]=q3(arr).mean(axis=1)
                    ids[name+'_center']=q3(arr[...,8:-8]).mean(axis=1)
                    del arr
                w=A.data(b+'audit.npy')
                assert w.shape==(84,4096,32)
                assert A.js(b+'audit.json')['files'][b+'audit.npy']==A.hashes[b+'audit.npy']
                ids['audit']=np.concatenate([q3(piece).mean(axis=1) for piece in np.split(w,7)])
                del w
                ids['D']=ids.plus-ids.minus
                ids['Y']=100*ids.D/qtarget(ids.a)
                ids['Y_center']=100*(ids.plus_center-ids.minus_center)/qtarget(ids.a)
                ids['label']=lab;ids['weight_sha256']=meta['weights']
                count.append(stat)
                rows.append(ids)
    full=pd.concat(rows,ignore_index=True)
    original=A.csv('tables/A_arms.csv')
    error=compare(full,original,['label','slot','method','arch','radius','seed','a','p'],['plus','minus','D','Y','Y_center','audit'])
    full['G']=100*full.D/full.audit
    data=full[full.p.isin([.2,.8])].copy()
    assert len(full)==1344 and len(data)==768 and data.seed.nunique()==24
    assert (data.groupby(['label','slot']).radius.nunique()==2).all()
    assert len(data.drop_duplicates(['label','slot']))==384
    assert len(data.drop_duplicates(['a','seed','method','arch','p','radius']))==768
    print('Recomputed all 1,344 Gaussian evaluation rows from archived raw sequences, maximum absolute discrepancy',error,flush=True)
    return data,pd.concat(count,ignore_index=True),error

def attention(B):
    B.lock('eval2.json')
    B.check('eval2.json',B.js('approval2.json')['protocol'])
    x=[];num_checked=0;peak=0.;assigned=[]
    step=np.abs(np.subtract.outer(np.arange(32),np.arange(32)))
    g0=(((step<=8)&(step>1)).sum(axis=1)/(step<=8).sum(axis=1)).mean()
    for m in ['ddpm','flow']:
        for i in range(4):
            b=f'raw/color_{m}_{i:02d}/';f=f'raw/fit_{m}_{i:02d}/'
            ids=B.csv(b+'ids.csv')
            pd.testing.assert_frame_equal(ids,B.csv(f+'ids.csv'))
            summary=B.js(b+'summary.json'); fit=B.js(f+'fit.json')
            assert fit['final_sha']==summary['weights'] and fit['steps']==2400
            assert summary['approval']==B.hashes['approval2.json'] and summary['stream']==84
            B.check(f+'model.pt',summary['weights'])
            modes=summary['modes']
            q=B.data(b+'q.npy');g=B.data(b+'gmean.npy');sample=B.data(b+'sample.npy')
            routes=B.data(f+'routes.npy')
            assert q.shape==(11,48,2,2048) and g.shape==(64,48,2,32)
            assert sample.shape==(11,48,2,21,32) and routes.shape==(48,2400)
            for j,r in ids.iterrows():
                sel=generator(r.seed,87)
                draws=[sel.choice(v) for v in np.array_split(np.arange(2048),21)]
                peak=max(peak,delta(q3(sample[:,j]),q[:,j][:,:,draws]))
                num_checked+=11*2*21
                perm=generator(r.seed,81).random((80,30)).argsort(axis=1).reshape(-1)
                k=int(r.p*30);u=(30-k)//3
                design=[0]*k+[1]*(30-k) if r.group=='WR' else [0]*(k//2)+[4]*(k//2)+[1]*u+[2]*u+[3]*u
                assert np.array_equal(np.array(design)[perm],routes[j])
                shift=generator(r.seed,86).integers(1,2048)
                assert 1<=shift<2048
                assigned.append(dict(seed=r.seed,shift=shift))
            out=ids.copy()
            out['label']=f.split('/')[1];out['slot']=np.arange(len(out));out['weight_sha256']=fit['final_sha']
            out['cal_W_mass']=g.mean(axis=(0,2,3),dtype=np.float64)
            out['count_mass']=g0
            for j,n in enumerate(modes):
                out[n]=(q[j,:,0].mean(axis=1)-q[j,:,1].mean(axis=1))*100/qtarget(ids.a)
            x.append(out)
    a=pd.concat(x,ignore_index=True)
    assert len(a)==a.model_id.nunique()==384 and set(a.seed)==set(1210001+157*i for i in range(24))
    reference=B.csv('tables/responses.csv').pivot(index='model_id',columns='name',values='Y').reset_index()
    error=compare(a,reference,['model_id'],modes)
    gdiff=compare(a,B.csv('tables/gate_level.csv'),['model_id'],['cal_W_mass','count_mass'],1e-6)
    a['W-R']=a.W-a.R;a['W-S']=a.W-a.S;a['S-R']=a.S-a.R
    a['S-S0']=a.S-a.S0;a['S0-R']=a.S0-a.R
    for setting in ['0','mean','white','perm']:
        a['W-W'+setting]=a.W-a['W'+setting];a['S-S'+setting]=a.S-a['S'+setting]
        a['W'+setting+'-S'+setting]=a['W'+setting]-a['S'+setting]
        a['I_'+setting]=a['W-S']-a['W'+setting+'-S'+setting]
        delta(a['I_'+setting],a['W-W'+setting]-a['S-S'+setting])
    delta(a['W-R'],a['W-S']+a['S-R'])
    print(f'Recomputed all 384 x 11 response means, discrepancy {error}. Verified {num_checked} stratified Q3 scores, maximum error {peak}. Gate precision difference {gdiff}.',flush=True)
    return a,pd.DataFrame(assigned).drop_duplicates(),dict(response_max_abs=error,gate_max_abs=gdiff,draws_verified=num_checked,draw_max_abs=peak)


def report(v,k,boot=False):
    x=np.asarray(v,dtype=float)
    assert x.shape==(24,) and np.isfinite(x).all()
    a=.05/(2*k)
    n=len(x);m=x.mean();se=x.std(ddof=1)/np.sqrt(n)
    margin=t.ppf(1-a,n-1)*se
    p=2*t.sf(abs(m/se),n-1) if se>1e-14 else np.nan
    loo=(x.sum()-x)/(n-1)
    lo=hi=np.nan
    if boot and se>1e-14:
        idx=np.random.default_rng([241101,n]).integers(n,size=(50000,n))
        z=x[idx];s=z.std(axis=1,ddof=1)/np.sqrt(n)
        assert np.min(s)>1e-14
        lo,hi=m-se*np.quantile((z.mean(axis=1)-m)/s,[1-a,a])
    return dict(n=n,level=1-2*a,mean=m,sd=se*np.sqrt(n),se=se,lo=m-margin,hi=m+margin,
                t_p=p,boot_lo=lo,boot_hi=hi,loo_seed_min=loo.min(),loo_seed_max=loo.max(),n_positive=int((x>0).sum()))

def scaled(r,qa):
    return {'raw_'+k:r[k]*qa/100 for k in ['mean','lo','hi','boot_lo','boot_hi']}

def write(dst,filename,rows):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(dst/(filename+'.csv'),index=False)
    return df

def summarize_mixed(d,root,A):
    keys=['method','arch','a','seed']
    rows=[];arms=[];cells=[]
    for (m,arch,a,p,r),g in d.groupby(['method','arch','a','p','radius']):
        z=g.sort_values('seed')
        k=16 if a==.8 else 1
        t0=report(z.Y,k,boot=True)
        arms.append(dict(a=a,method=m,arch=arch,p=p,radius=r,endpoint=f'p{p:g}_r{r}',status='locked' if a==.8 else 'descriptive',
                         **t0,p_bonf=min(1.,16*t0['t_p']) if a==.8 else np.nan,**scaled(t0,qtarget(a))))
    arms=write(root,'mixed_arms',arms)
    for (m,arch,a,s),g in d.groupby(keys):
        assert len(g)==4
        v=g.pivot(index='p',columns='radius',values=['Y','D','Y_center','G']).sort_index()
        def contrasts(x):
            m=x[8]-x[1];t=x.loc[.8]-x.loc[.2]
            return dict(M=m.mean(),T=t.mean(),J=m.loc[.8]-m.loc[.2],M20=m.loc[.2],M80=m.loc[.8],T1=t.loc[1],T8=t.loc[8])
        c={k:contrasts(v[k]) for k in ['Y','D','Y_center','G']}
        for name in c['Y']:
            cells.append(dict(method=m,arch=arch,a=a,seed=s,endpoint=name,**{k:c[k][name] for k in c}))
    f=write(root,'mixed_seed_cells',cells)
    base=f.groupby(['a','endpoint','seed'])[['Y','D','Y_center','G']].mean().reset_index()
    write(root,'mixed_seed_pooled',base)
    ref=A.csv('tables/A_seed_pooled.csv')
    check=compare(base,ref[ref.endpoint.isin(base.endpoint)],['a','endpoint','seed'],['Y','D','Y_center','G'])
    for (a,e),sub in f.groupby(['a','endpoint']):
        def add(q,kind,recipe='all',op='all'):
            b=q.groupby('seed')[['Y','D','Y_center','G']].mean().sort_index()
            role='locked' if kind=='pool' and e in ['M','T','J'] else 'descriptive'
            k=6 if e in ['M','T','J'] else 1
            t0=report(b.Y,k,boot=kind=='pool')
            raw=report(b.D,k)
            delta([t0[z]*qtarget(a)/100 for z in ['mean','lo','hi']],[raw[z] for z in ['mean','lo','hi']])
            rows.append(dict(a=a,endpoint=e,scope=kind,method=recipe,arch=op,status=role,**t0,
                            p_bonf=min(1.,6*t0['t_p']) if role=='locked' else np.nan,**scaled(t0,qtarget(a))))
        add(sub,'pool')
        for m,method in sub.groupby('method'):add(method,'recipe',m)
        for ar,op in sub.groupby('arch'):add(op,'operator','all',ar)
        for (m,ar),c in sub.groupby(['method','arch']):
            add(c,'cell',m,ar)
            add(sub[~((sub.method==m)&(sub.arch==ar))],'omit',m,ar)
    effects=write(root,'mixed_effects',rows)
    primary=effects[effects.status=='locked']
    assert len(primary)==6
    ref=A.csv('tables/A_contrasts.csv')
    fields=['mean','lo','hi','boot_lo','boot_hi']
    check=max(check,compare(primary,ref.query("family=='A' and scale=='Y'"),['a','endpoint'],fields))
    check=max(check,compare(arms[arms.status=='locked'],ref.query("family=='A_fixed' and scale=='Y'"),['a','method','arch','endpoint'],fields))
    write(root,'mixed_primary',primary)
    secondary=[]
    for (a,e),g in base.groupby(['a','endpoint']):
        if e not in ('M','J','T'):continue
        for metric in ('G','Y_center'):
            secondary.append(dict(a=a,endpoint=e,scale=metric,**report(g[metric],6,True)))
    write(root,'mixed_alternative_scales',secondary)
    # The pooled shifts can be driven by one arm. Count actual reversals, sign shifts and concordance.
    signs=[]
    v=d.pivot(index=keys+['p'],columns='radius',values='Y').reset_index()
    for (target,method,op,p),g in v.groupby(['a','method','arch','p']):
        signs.append(dict(a=target,method=method,arch=op,p=p,n=len(g),
                          neg_to_pos=int(((g[1]<0)&(g[8]>0)).sum()),pos_to_neg=int(((g[1]>0)&(g[8]<0)).sum()),
                          both_negative=int(((g[1]<0)&(g[8]<0)).sum()),both_positive=int(((g[1]>0)&(g[8]>0)).sum()),
                          positive_shift=int((g[8]>g[1]).sum())))
    write(root,'mixed_observed_signs',signs)
    print('Reference seed/CI/bootstrap maximum absolute difference:',check,flush=True)
    return check

def summarize_routes(a,root,B):
    cols=['W','R','S','W0','S0','W-R','W-S','S-R','S-S0','S0-R','W0-S0','I_0','I_mean','I_white','I_perm','W-Wperm','S-Sperm','cal_W_mass']
    v=a.groupby(['group','a','seed'])[cols].mean().reset_index()
    write(root,'routes_seed_pooled',v)
    raw=B.csv('tables/paired_seeds.csv')
    key=['group','a','seed']
    reference=raw.pivot(index=key,columns='name',values='Y').reset_index().rename(columns={'M':'W-R','destination':'W-S','gate':'S-S0','self_weight':'S0-R','clamp_destination':'W0-S0','Ig':'I_0','Ig_perm':'I_perm','Ig_mean':'I_mean','Ig_white':'I_white','W_shift_perm':'W-Wperm','S_shift_perm':'S-Sperm'})
    check=compare(v,reference,key,[c for c in cols if c not in ('S-R','cal_W_mass')])
    rows=[]
    for (g,target),sub in a.groupby(['group','a']):
        for med in ['all','flow','ddpm']:
            piece=sub if med=='all' else sub[sub.method==med]
            groups=piece.groupby(['seed','p'])[cols].mean()
            p2,p8=[groups.xs(p,level='p') for p in [.2,.8]]
            for p,y in [('pooled',(p2+p8)/2),('0.2',p2),('0.8',p8),('0.8-0.2',p8-p2)]:
                for e in cols:
                    locked=(g=='five' and target==.8 and e=='I_0' and med=='all' and p=='pooled')
                    boot=(g=='five' and target==.8 and med=='all' and p in ['pooled','0.8-0.2'])
                    stats=report(y[e],4,boot)
                    unit='fraction' if e=='cal_W_mass' else 'pp'
                    paired=scaled(stats,qtarget(target)) if unit=='pp' else {}
                    rows.append(dict(group=g,a=target,method=med,p=p,endpoint=e,status='locked_estimation' if locked else 'descriptive',
                                    unit=unit,**stats,**paired))
    r=write(root,'routes_effects',rows)
    write(root,'routes_smooth_five',r[(r.a==.8)&(r.group=='five')])
    perm=pd.DataFrame([{'seed':s,'p':p,'W-Wperm':g['W-Wperm'].mean(),'S-Sperm':g['S-Sperm'].mean(),'W-S':g['W-S'].mean(),'S-R':g['S-R'].mean(),'I_perm':g['I_perm'].mean()} for (s,p),g in a[(a.group=='five')&(a.a==.8)].groupby(['seed','p'])])
    write(root,'routes_smooth_donor_seeds',perm)
    # Paired change of interaction across training curricula; exploratory.
    diff=[]
    for target,sub in a.groupby('a'):
        for m in ['all','ddpm','flow']:
            tab=(sub if m=='all' else sub[sub.method==m]).pivot_table(
                index='seed',columns=['group','p'],values='W-R')
            change1=tab['five',.2]-tab['WR',.2]
            change2=tab['five',.8]-tab['WR',.8]
            for e,vals in [('M20',change1),('M80',change2),('M',(change1+change2)/2),('J',change2-change1)]:
                stats=report(vals,4,boot=m=='all')
                diff.append(dict(a=target,method=m,endpoint=e,contrast='five minus WR',status='descriptive',
                                 **stats,**scaled(stats,qtarget(target))))
    write(root,'routes_curriculum_difference',diff)
    return check

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('tables'))
    args=p.parse_args()
    dst=args.out;dst.mkdir(parents=True,exist_ok=True)
    A=Records(args.archives/'MotionLab-AD-A-E2.zip')
    B=Records(args.archives/'MotionLab-Mechanism-Attention.zip')
    d,counts,err=mixed(A)
    write(dst,'mixed_rows',d)
    write(dst,'training_slots',counts)
    stats_error=summarize_mixed(d,dst,A)
    a,shifts,check=attention(B)
    write(dst,'routes_rows',a)
    write(dst,'routes_donor_offsets',shifts)
    route_error=summarize_routes(a,dst,B)
    assert set(a.seed).isdisjoint(d.seed)
    write(dst,'members',pd.concat([A.save(),B.save()],ignore_index=True))
    report0=dict(mixed_arm_max_abs=err,mixed_stat_max_abs=stats_error,mixed_seeds=24,mixed_checkpoints=384,
                 mixed_rows=768,all_Gaussian_rows=1344,route_seeds=24,route_checkpoints=384,route_stat_max_abs=route_error,
                 **check)
    (dst/'checks.json').write_text(json.dumps(report0,indent=2),encoding='utf8')
if __name__=='__main__':main()
