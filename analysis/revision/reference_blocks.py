"""Compare H in four disjoint blocks of the same size as a bank measurement."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np, pandas as pd
import argparse, io, hashlib
base=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--archive',type=Path)
ap.add_argument('--out',type=Path,default=base/'results')
args=ap.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
keys=['method','arch','a','p','seed','radius']
src=base/'inputs'/'H_blocks.csv'
if args.archive:
    frames=[]
    with ZipFile(args.archive) as z:
        hashes={name:h for h,name in (line.split(maxsplit=1) for line in z.read("SHA256SUMS").decode().splitlines())}
        def load(f):
            b=z.read(f)
            assert hashlib.sha256(b).hexdigest()==hashes[f]
            return io.BytesIO(b)
        for path in sorted(x for x in z.namelist() if x.startswith('raw/A_') and x.endswith('/ids.csv')):
            ids=pd.read_csv(load(path))
            use=ids.p.isin([.2,.8])
            rows=ids.loc[use,keys].copy()
            a=rows.a.to_numpy()
            def q3(sign):
                y=np.load(load(path[:-7]+sign+'.npy'),allow_pickle=False)[use].astype(float)
                assert y.shape==(48,2048,32)
                return (np.diff(y,3,axis=2)**2).mean(2).reshape(48,4,2,256).mean(3)
            y=100*(q3('plus')-q3('minus'))/(20-30*a+12*a*a-2*a**3)[:,None,None]
            for i in range(4):
                for j in range(2):rows[f'b{i+1}h{j+1}']=y[:,i,j]
            frames.append(rows)
    assert len(frames)==16
    pd.concat(frames,ignore_index=True).to_csv(src,index=False)
f=pd.read_csv(src).set_index(keys).sort_index()
h=pd.read_csv(base/'inputs'/'mixed_rows.csv').set_index(keys).sort_index()
assert f.index.equals(h.index) and len(f)==768
np.testing.assert_allclose(f.mean(axis=1),h.Y,atol=1e-9,rtol=0)
rows=[]
for (m,arch,a,p),g in f.groupby(level=keys[:4]):
    xy=g.to_numpy().reshape(24,2,4,2).mean(axis=0)
    for j,y in enumerate(xy.transpose(1,0,2)):
        x,z=y.mean(axis=1)
        rows.append(dict(method=m,arch=arch,a=a,p=p,block=j+1,short=x,wide=z,
            opposite=x*z<0,both_halves=x*z<0 and bool((x*y[0]>0).all() and (z*y[1]>0).all())))
r=pd.DataFrame(rows)
r.to_csv(args.out/'H_by_block.csv',index=False)
print(r.groupby(['a','block'])[['opposite','both_halves']].sum())
print(r.groupby('a')[['short','wide']].agg(['min','max']))
