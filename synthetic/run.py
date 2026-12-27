"""Replay or refit the core mixed-mask experiment on CPU or CUDA.

Default: replay the first 8 pairs at both radii on all 384 stored fits.
Use --pairs 2048 for the full reference-direction measurement.
Use --refit to train from scratch. This costs substantially more time.
"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from model import H, N, SEEDS, fit, key, root, sample

HERE = Path(__file__).resolve().parent
PRINCIPAL = [root(np.eye(N) + s*H) for s in (1,-1)]


def conditions():
    return [(s,a,p) for s in SEEDS for a in (.8,-.8) for p in (.2,.8)]


def reference():
    path = HERE.parent / "analysis/paired/tables/mixed_rows.csv"
    with path.open(encoding="utf8") as f:
        rows = {(r["method"],r["arch"],int(r["seed"]),float(r["a"]),float(r["p"]),int(r["radius"])):r
                for r in csv.DictReader(f)}
    if len(rows) != 768:
        raise ValueError("Expected two responses for each of 384 fits")
    return rows


def load(method, arch):
    path = HERE / "checkpoints" / (method+"_"+arch+".npz")
    with np.load(path,allow_pickle=False) as f:
        specs = list(zip(f["seed"].tolist(),f["a"].tolist(),f["p"].tolist()))
        if specs != conditions():
            raise ValueError(f"Wrong order of fits in {path.name}")
        params = {k:torch.from_numpy(f[k]) for k in f.files
                  if k not in ("seed","a","p","first8_plus","first8_minus")}
        check = np.stack([f["first8_plus"],f["first8_minus"]], axis=2)
    return params, check


def measure(method, arch, specs, weights, args):
    z = np.stack([np.random.default_rng(key(s,16)).standard_normal((args.pairs,N)).astype("f")
                  for s,_,_ in specs])
    both = np.stack([(z.astype(float) @ factor).astype("f") for factor in PRINCIPAL],axis=1)
    chunks = []
    for start in range(0,args.pairs,args.draw_batch):
        x = torch.from_numpy(both[:,:,start:start+args.draw_batch]).to(args.device)
        counts = x.shape[2]
        x = x.reshape(len(specs), 2*counts, N)
        by_radius = []
        for radius in (1,8):
            y = sample(method, arch, weights, x, [radius]*len(specs))
            q = torch.diff(y.double(),n=3,dim=-1).square().mean(-1)
            by_radius.append(q.reshape(len(specs),2,counts).cpu().numpy())
        chunks.append(np.stack(by_radius,axis=1))
    result = np.concatenate(chunks,axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite third-difference energy")
    return result


def run(args):
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select --device cpu.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference_rows = reference()
    specs = conditions()
    selected = [j for j,(s,a,p) in enumerate(specs) if
                (args.seed is None or s==args.seed) and
                (args.target is None or a==args.target) and
                (args.exposure is None or p==args.exposure)]
    rows = []
    start_time = time.monotonic()
    for method in ([args.method] if args.method else ["flow","ddpm"]):
        for arch in ([args.arch] if args.arch else ["conv","transformer"]):
            if not args.refit:
                frozen, check = load(method, arch)
            for pos in range(0,len(selected),args.model_batch):
                ix = selected[pos:pos+args.model_batch]
                batch = [specs[i] for i in ix]
                if args.refit:
                    params = fit(method,arch,batch,args.device,args.steps)
                else:
                    params = {k:v[ix].to(args.device) for k,v in frozen.items()}
                q = measure(method,arch,batch,params,args)
                if not args.refit:
                    # A float32 implementation check on individual pairs, not a statistical test.
                    np.testing.assert_allclose(q[:,:,:,:8],check[ix],atol=2e-4,rtol=2e-4)
                for j,(s,a,p) in enumerate(batch):
                    for ri,r in enumerate((1,8)):
                        plus,minus = q[j,ri].mean(-1)
                        effect = 100*(plus-minus)/(20-30*a+12*a*a-2*a**3)
                        rec = reference_rows[(method,arch,s,a,p,r)]
                        if not args.refit and args.pairs==2048:
                            np.testing.assert_allclose([plus,minus],[float(rec["plus"]),float(rec["minus"])],
                                                       rtol=2e-5,atol=2e-5)
                            np.testing.assert_allclose(effect,float(rec["Y"]),rtol=0,atol=.002)
                        rows.append(dict(method=method,arch=arch,seed=s,a=a,p=p,radius=r,pairs=args.pairs,
                            source="refit" if args.refit else "archive",steps=args.steps,
                            plus=plus,minus=minus,Y=effect,
                            archived_Y_2048=float(rec["Y"]),first8_max_abs_error=(
                              "" if args.refit else np.max(np.abs(q[j,ri,:,:8]-check[ix[j],ri])))))
                print(f"{method} {arch}: {len(rows)//2} fits, {time.monotonic()-start_time:.1f}s", flush=True)
    with args.out.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} mask evaluations to {args.out}")
    if args.refit:
        print("Independent training run. No equality to historical accelerator weights is assumed.")
    if args.pairs < 2048:
        print("Short evaluation only. Use 2048 pairs for comparison to the complete H measurement.")
    else:
        print("Maximum absolute Y difference from archived means (pp):",
              max(abs(row["Y"]-row["archived_Y_2048"]) for row in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--steps", type=int, default=2400, help="Multiples of 100. Shorter runs are smoke tests.")
    p.add_argument("--pairs", type=int, choices=[8,256,512,2048], default=8)
    p.add_argument("--method",choices=["flow","ddpm"])
    p.add_argument("--arch",choices=["conv","transformer"])
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--target",type=float,choices=[.8,-.8])
    p.add_argument("--exposure",type=float,choices=[.2,.8])
    p.add_argument("--device",choices=["cpu","cuda"], default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--model-batch",type=int,default=8)
    p.add_argument("--draw-batch",type=int,default=32)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    if min(args.threads,args.model_batch,args.draw_batch) < 1 or args.steps not in range(100,2401,100):
        p.error("Invalid batch size, thread count or step count")
    if not args.refit and args.steps != 2400:
        p.error("--steps only applies to --refit")
    if args.out is None:
        args.out = HERE.parent/"build"/("refit.csv" if args.refit else "replay.csv")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    run(args)
