"""Recover native and recolored measurements from first and second moments.

The optional archive path is only needed for creating the moment file.
Each row stores four mean vectors and lower triangles of sample covariances.
No subject data are used. All observations here are synthetic.
"""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / "analysis"
N = 32
TRIANGLE = np.tril_indices(N)
SPLITS = ("cal", "audit", "plus", "minus")
COUNTS = [4096, 4096, 2048, 2048]
LABEL = ["label","i","seed","a","method","arch","p","radius"]
G = np.diff(np.eye(N), 3, axis=0)
G = G.T @ G / (N-3)


def extract(archive, path):
    means, covs, labels, indices = [], [], [], []
    with ZipFile(archive) as z:
        hashes = {f:h for h,f in (line.split(maxsplit=1) for line in z.read("SHA256SUMS").decode().splitlines())}
        for name in sorted(k for k in z.namelist() if k.startswith("raw/A_") and k.endswith("/ids.csv")):
            label = name.split("/")[1]
            mu, tri = [], []
            for split, n in zip(SPLITS, COUNTS):
                f = "raw/" + label + "/" + split + ".npy"
                raw = z.read(f)
                assert hashlib.sha256(raw).hexdigest() == hashes[f]
                x = np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float64)
                assert x.shape == (84, n, N) and np.isfinite(x).all()
                m = x.mean(1)
                x -= m[:,None,:]
                c = x.transpose(0,2,1) @ x / (n-1)
                mu.append(m)
                tri.append(c[:,TRIANGLE[0],TRIANGLE[1]])
            means.append(np.stack(mu,axis=1))
            covs.append(np.stack(tri,axis=1))
            labels.extend([label]*84)
            indices.extend(range(84))
    assert len(labels)==1344
    path.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,label=labels,i=indices,means=np.concatenate(means),
                        covariance_lower=np.concatenate(covs),splits=SPLITS,n=COUNTS)


def sqrtm(x, power):
    eig, vec = np.linalg.eigh(x)
    assert eig.min() > 0
    return (vec*eig[...,None,:]**power) @ vec.swapaxes(-1,-2)


def rebuild(path, out):
    r = ANALYSIS / "revision/recolor"
    rows = pd.read_csv(r/"recolor_arms.csv")
    with np.load(path,allow_pickle=False) as z:
        assert tuple(z["splits"]) == SPLITS and list(z["n"]) == COUNTS
        assert np.array_equal(z["label"],rows.label) and np.array_equal(z["i"],rows.i)
        mu = z["means"]
        tri = z["covariance_lower"]
    assert mu.shape == (1344,4,N) and tri.shape == (1344,4,len(TRIANGLE[0]))
    cov = np.empty((len(rows),4,N,N))
    cov[:,:,TRIANGLE[0],TRIANGLE[1]] = tri
    cov[:,:,TRIANGLE[1],TRIANGLE[0]] = tri
    a = rows.a.to_numpy()
    target = a[:,None,None]**np.abs(np.subtract.outer(np.arange(N),np.arange(N)))
    denominator = np.linalg.norm(target,axis=(1,2))
    q = 20 - 30*a + 12*a**2 - 2*a**3
    cal, audit, plus, minus = cov.transpose(1,0,2,3)
    delta = (plus-minus)*(2047/2048)
    target_root = sqrtm(target,.5)
    ridge = 1e-6*np.trace(cal,axis1=1,axis2=2)/N
    result = rows[LABEL].copy()
    def outer(x):
        return x[:,:,None]*x[:,None,:]
    def energy(x):
        return np.einsum("nij,ij->n",x,G)
    def lag8(x):
        sd = np.sqrt(np.diagonal(x,axis1=1,axis2=2))
        return np.diagonal(x/outer(sd),offset=8,axis1=1,axis2=2).mean(1)
    def relative(x):
        return 100*np.linalg.norm(x,axis=(1,2))/denominator

    result["cal_q"] = energy(cal*(4095/4096)+outer(mu[:,0]))
    result["cal_err_pct"] = relative(cal-target)
    result["cal_lag8"] = lag8(cal)
    result["pre_lag8"] = lag8(audit)
    reference_pairs = pd.read_csv(r/"caliper_pairs.csv")
    key = pd.MultiIndex.from_frame(rows[["label","i"]])
    assert key.is_unique
    def index(col):
        ix = key.get_indexer(list(zip(reference_pairs.label,reference_pairs[col])))
        assert (ix>=0).all()
        return ix
    ix, jx = index("i"), index("j")
    assert len(ix) == 4032
    # Re-evaluate every matching criterion on both white draws.
    recovered_pairs = reference_pairs.drop(columns=["cal_pass","pre_pass","pass_both","same_mixed_fit"]).copy()
    for stage, mat in (("cal",cal), ("pre",audit)):
        err = relative(mat-target)
        lag = lag8(mat)
        val = energy(mat*(4095/4096)+outer(mu[:,int(stage=="pre")]))
        gap = 100*np.linalg.norm(mat[ix]-mat[jx],axis=(1,2))/denominator[ix]
        valid = ((np.maximum(err[ix],err[jx])<=10) & (gap<=5) &
                 (100*abs(val[ix]-val[jx])/q[ix]<=5) & (abs(lag[ix]-lag[jx])<=.03))
        recovered_pairs[stage+"_pass"] = valid
        np.testing.assert_array_equal(valid, reference_pairs[stage+"_pass"])
    same = ((rows.seed.to_numpy()[ix]==rows.seed.to_numpy()[jx]) &
            (rows.slot.to_numpy()[ix]==rows.slot.to_numpy()[jx]) &
            rows.p.isin([.2,.8]).to_numpy()[ix])
    np.testing.assert_array_equal(same,reference_pairs.same_mixed_fit)
    assert same.sum()==384
    recovered_pairs["same_mixed_fit"] = same
    recovered_pairs["pass_both"] = recovered_pairs.cal_pass & recovered_pairs.pre_pass
    np.testing.assert_array_equal(recovered_pairs.pass_both, reference_pairs.pass_both)
    wide = np.where(rows.radius.to_numpy()[ix[same]]==8,ix[same],jx[same])
    for stage, factor in (("pre",0),("post",1),("ridge10",10)):
        center = mu[:,0] if factor else 0.
        contrast = delta + outer(mu[:,2]-center)-outer(mu[:,3]-center)
        white = audit*(4095/4096)+outer(mu[:,1]-center)
        transformed = audit
        if factor:
            W = target_root @ sqrtm(cal+np.eye(N)*(factor*ridge)[:,None,None],-.5)
            WT = W.transpose(0,2,1)
            contrast = W @ contrast @ WT
            white = W @ white @ WT
            transformed = W @ audit @ WT
            result[stage+"_ridge"] = factor*ridge
        result[stage+"_D"] = energy(contrast)
        result[stage+"_Y_pp"] = 100*energy(contrast)/q
        result[stage+"_audit_q"] = energy(white)
        result[stage+"_err_pct"] = relative(transformed-target)
        gaps = np.full(len(rows),np.nan)
        gaps[wide] = 100*np.linalg.norm(transformed[ix[same]]-transformed[jx[same]],axis=(1,2))/denominator[wide]
        result[stage+"_pair_gap_pct"] = gaps
    for col in result.columns:
        if col not in LABEL:
            np.testing.assert_allclose(result[col],rows[col],atol=1e-8,rtol=1e-9,err_msg=col)
    # Calculate each arm's signed response independently of the stored score.
    old = pd.read_csv(ANALYSIS / "paired/tables/mixed_rows.csv")
    keys = ["method","arch","seed","a","p","radius"]
    mixed = result[result.p.isin([.2,.8])].set_index(keys).sort_index()
    np.testing.assert_allclose(mixed.pre_Y_pp,old.set_index(keys).sort_index().Y,atol=1e-9,rtol=0)
    effects = []
    from scipy.stats import t
    for stage in ["pre","post","ridge10"]:
        x = mixed[stage+"_Y_pp"].unstack(["p","radius"])
        b,c,d,e = [x[k] for k in ((.2,1),(.2,8),(.8,1),(.8,8))]
        grouped = pd.DataFrame({"M":(c-b+e-d)/2,"T":(d-b+e-c)/2,"J":e-d-c+b}).groupby(["a","seed"]).mean()
        for target, by_seed in grouped.groupby(level=0):
            assert len(by_seed)==24
            for metric in ["M","T","J"]:
                vals = by_seed[metric]
                avg = vals.mean()
                alpha = .05/6 if stage=="pre" else .05
                margin = t.ppf(1-alpha/2,23)*vals.sem()
                effects.append(dict(a=target,stage=stage,endpoint=metric,mean=avg,lo=avg-margin,hi=avg+margin))
    effects = pd.DataFrame(effects)
    ref = pd.read_csv(ANALYSIS/"paired/tables/mixed_primary.csv")
    for row in ref.itertuples():
        x = effects.query("stage=='pre' and a==@row.a and endpoint==@row.endpoint")
        np.testing.assert_allclose(x[["mean","lo","hi"]].to_numpy()[0],[row.mean,row.lo,row.hi],atol=1e-9,rtol=0)
    out.mkdir(parents=True,exist_ok=True)
    result["slot"] = rows.slot
    result["dist"] = rows.dist
    result[rows.columns].to_csv(out/"recolor_arms.csv",index=False)
    recovered_pairs[reference_pairs.columns].to_csv(out/"caliper_pairs.csv",index=False)
    effects.to_csv(out/"moment_effects.csv",index=False)
    print("Independently matched 1344 arms, 4032 pair decisions and all six native effects and intervals.")
    print(effects.round(5).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--moments", type=Path,default=HERE/"gaussian_moments.npz")
    ap.add_argument("--out", type=Path, default=HERE.parent/"build/moments")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required")
    if args.archive:
        extract(args.archive,args.moments)
    rebuild(args.moments,args.out)
