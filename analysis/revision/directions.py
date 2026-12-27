"""Recover both signs under both masks using the actual archived half means.
Run python directions.py --archives /path/to/original/outputs for full recovery.
Run python directions.py with distributed compact inputs for the offline checks.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse,io,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import t
BASE=Path(__file__).resolve().parent
pa=argparse.ArgumentParser()
pa.add_argument('--archives',type=Path)
pa.add_argument('--out',type=Path,default=BASE/'results')
args=pa.parse_args()
d=args.out
d.mkdir(exist_ok=True,parents=True)
inputs=BASE/'inputs'
inputs.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,a):pd.DataFrame(a).to_csv(d/(name+'.csv'),index=False)
def recover():
 with ZipFile(args.archives/'MotionLab-Mechanism-Prediction.zip') as z:
    plan=z.read('protocol.json')
    checked=[]
    for f in ['candidate_bank.npz','measure.py','base.py','device.py','bank.json']:
        assert sha(z.read(f))==json.loads(plan)['gpu_files'][f]
    bank=z.read('candidate_bank.npz')
    (inputs/'candidate_bank.npz').write_bytes(bank)
    for cohort,n in [('old',512),('new',256)]:
        pre='sealed/'+cohort+'/'
        meta=z.read(pre+'ids.csv'); lock=json.loads(z.read(pre+'seal.json'))
        assert sha(meta)==lock['files']['ids.csv'] and sha(bank)==lock['canonical']
        frame=pd.read_csv(io.BytesIO(meta)).set_index('model_id')
        means=np.empty((len(frame),100,2,2,2))
        seen=set()
        for group in sorted(frame.group.unique()):
            stem='out/main/'+group
            log=json.loads(z.read(stem+'.json'))
            b=z.read(stem+'.npz')
            assert sha(b)==log['sha'] and log['protocol']==sha(plan)
            assert lock['utc']<json.loads(plan)['utc']<log['started']
            x=np.load(io.BytesIO(b),allow_pickle=False)
            idx=frame.index.get_indexer(x['model_id'])
            assert len(idx)==len(set(idx)) and min(idx)>=0 and not seen.intersection(idx)
            assert frame.group.iloc[idx].eq(group).all()
            seen.update(idx)
            # Axes: checkpoint, direction, radius (1,8), half (first,last), sign (+,-).
            m=x['means'];u=x['raw']
            assert u.shape==(len(idx),100,n) and m.shape==(len(idx),100,2,2,2)
            mdelta=m[...,0]-m[...,1]
            err=np.max(abs(mdelta[:,:,1]-mdelta[:,:,0]-u.reshape(len(idx),100,2,n//2).mean(-1)))
            # Generated outputs were retained only at stride 96. Verify those contrasts independently.
            q=np.mean(np.diff(x['replay'].astype(float),3,axis=-1)**2,axis=-1)
            r=q[...,0]-q[...,1]
            check=np.max(abs(r[:,:,1]-r[:,:,0]-u[:,:,::96]))
            assert max(err,check)<1e-9
            checked.append(dict(cohort=cohort,member=stem+'.npz',sha256=sha(b),pairs=n,
              n_fits=len(idx),max_half_discrepancy=err,max_stride_discrepancy=check,started=log['started']))
            means[idx]=m
        assert len(seen)==len(frame)==lock['slots']
        np.savez_compressed(inputs/(cohort+'_means.npz'),means=means,model_id=frame.index.to_numpy(dtype=str))
        (inputs/(cohort+'_ids.csv')).write_bytes(meta)
 save('archive_checks',checked)
if args.archives:recover()
bank=np.load(inputs/'candidate_bank.npz',allow_pickle=False)
K=bank['K'];family=bank['group'].astype(str)
assert sha(K.astype('<f8').tobytes())=='bdbe8ce84cc35df430c0f0f21401ab3e8f3a209d0c6b8821da5b131ac11ba0d1'
assert list(family)==list(np.repeat(['mixed','long','far','nonstationary'],25))
def orientation(x):
    a,b=x[...,0],x[...,1]
    return ((a<0)&(b>0)).astype(int)-((a>0)&(b<0)).astype(int)
def sign(x):
    v=orientation(x.mean(axis=-1))
    return (v!=0)&(orientation(x[...,0])==v)&(orientation(x[...,1])==v)
def calc(cohort):
    ids=pd.read_csv(inputs/(cohort+'_ids.csv'))
    x=np.load(inputs/(cohort+'_means.npz'),allow_pickle=False)
    assert np.array_equal(ids.model_id,x['model_id'])
    a=ids.a.to_numpy()
    raw=x['means'][...,0]-x['means'][...,1]
    yy=raw*100/(20-30*a+12*a**2-2*a**3)[:,None,None,None]
    seeds=np.sort(ids.seed.unique())
    assert len(seeds)==24 and len(ids)==(384 if cohort=='old' else 192)
    nc=8 if cohort=='old' else 4
    cells=[];targets=[];summary=[];bycell=[];scores=[]
    for aa in [.8,-.8]:
        keys=[];items=[]
        for key,g in ids[ids.a==aa].groupby(['method','arch','p']):
            idx=g.sort_values('seed').index
            assert np.array_equal(ids.seed.iloc[idx],seeds)
            keys.append(key);items.append(yy[idx])
        x0=np.stack(items,axis=1) # seed x cell x direction x radius x half
        assert x0.shape==(24,nc,100,2,2)
        yy0=x0.mean(-1)
        checked=sign(x0)
        vv=orientation(yy0)
        # Family of arm intervals covers both targets, both arms, every direction and all cells per cohort.
        # A separate family covers the two targets after pooling the cells within seed.
        calc_stats=[]
        for i,(k,u) in enumerate(list(zip(keys,items))+[(('pooled','pooled','all'),x0.mean(axis=1))]):
            pool=i==nc
            v=u.mean(-1);avg=v.mean(axis=0)
            ntest=400 if pool else 400*nc
            tcrit=t.isf(.025/ntest,23)
            se=v.std(0,ddof=1)/np.sqrt(24)
            lo=avg-tcrit*se;hi=avg+tcrit*se
            sig=(lo>0).astype(int)-(hi<0).astype(int)
            codes=orientation(avg)
            stable=sign(u.mean(axis=0))
            opp=orientation(sig)
            same=sig[:,0]*sig[:,1]>0
            assert np.all((opp==0)|(opp==codes))
            assert not np.any(same&(codes!=0))
            frame=pd.DataFrame(dict(cohort=cohort,a=aa,method=k[0],arch=k[1],p=k[2],
                direction0=np.arange(100),family=family,short=avg[:,0],wide=avg[:,1],
                short_lo=lo[:,0],short_hi=hi[:,0],wide_lo=lo[:,1],wide_hi=hi[:,1],
                wide_minus_short=avg[:,1]-avg[:,0],orientation=codes,half_stable=stable,
                opposite_resolved=opp!=0,same_resolved=same,unresolved=(opp==0)&~same,
                across_twice=ntest,mean_se_short=se[:,0],mean_se_wide=se[:,1]))
            cells.append(frame)
            calc_stats.append((codes,stable,opp,same))
            for fam in ['all','mixed','long','far','nonstationary','primary50']:
                keep=np.ones(100,bool) if fam=='all' else (np.arange(100)>=50 if fam=='primary50' else family==fam)
                bycell.append(dict(cohort=cohort,a=aa,method=k[0],arch=k[1],p=k[2],family=fam,n=keep.sum(),
                    either=(codes[keep]!=0).sum(),up=(codes[keep]>0).sum(),down=(codes[keep]<0).sum(),
                    stable=stable[keep].sum(),lower=(opp[keep]!=0).sum(),upper=(~same[keep]).sum()))
        codes,stable,opp,same=(np.stack(v) for v in zip(*calc_stats))
        row=pd.DataFrame(dict(cohort=cohort,a=aa,direction0=np.arange(100),family=family,
            n_cells=nc,negative_to_positive=(codes[:-1]>0).sum(0),positive_to_negative=(codes[:-1]<0).sum(0),
            crossing_cells=(codes[:-1]!=0).sum(0),half_stable=stable[:-1].sum(0),
            opposite_resolved=(opp[:-1]!=0).sum(0),same_resolved=same[:-1].sum(0),
            any_crossing=(codes[:-1]!=0).any(0),all_crossing=(codes[:-1]!=0).all(0),
            all_up=(codes[:-1]>0).all(0),all_down=(codes[:-1]<0).all(0),
            all_stable=stable[:-1].all(0),all_resolved=(opp[:-1]!=0).all(0),
            all_possible=~same[:-1].any(0),pooled_orientation=codes[-1],pooled_half_stable=stable[-1],
            pooled_resolved=opp[-1]!=0,pooled_same=same[-1],
            crossing_fits=(vv!=0).sum((0,1)),stable_fits=checked.sum((0,1))))
        targets.append(row)
        for fam in ['all','mixed','long','far','nonstationary','primary50']:
            f=row if fam=='all' else (row[row.direction0>=50] if fam=='primary50' else row[row.family==fam])
            summary.append(dict(cohort=cohort,a=aa,family=fam,directions=len(f),n_cells=nc*len(f),
                  pooled=(f.pooled_orientation!=0).sum(),pooled_up=(f.pooled_orientation>0).sum(),
                  pooled_down=(f.pooled_orientation<0).sum(),pooled_stable=f.pooled_half_stable.sum(),
                  pooled_lower=f.pooled_resolved.sum(),pooled_upper=len(f)-f.pooled_same.sum(),
                  any_cell=f.any_crossing.sum(),all_cells=f.all_crossing.sum(),all_up=f.all_up.sum(),all_down=f.all_down.sum(),
                  all_stable=f.all_stable.sum(),all_lower=f.all_resolved.sum(),all_upper=f.all_possible.sum(),
                  cells=f.crossing_cells.sum(),up=f.negative_to_positive.sum(),down=f.positive_to_negative.sum(),
                  cells_stable=f.half_stable.sum(),cells_lower=f.opposite_resolved.sum(),cells_upper=nc*len(f)-f.same_resolved.sum(),
                  fits_crossing=f.crossing_fits.sum(),fits_stable=f.stable_fits.sum(),fits_total=24*nc*len(f)))
    return pd.concat(cells,ignore_index=True),pd.concat(targets,ignore_index=True),pd.DataFrame(summary),pd.DataFrame(bycell)
combined=[pd.concat(x,ignore_index=True) for x in zip(calc('old'),calc('new'))]
for nm,data in zip(['direction_cells','directions','direction_summary','by_cell'],combined):save(nm,data)
print(combined[2].to_string(index=False))

