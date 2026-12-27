"""Re-evaluate selected covariance directions on original mixed-mask weights.

The default checks one direction from each family on one fit. --all evaluates
the entire original bank, which can be slow. No evaluation touches stored inputs.
"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from model import N, root, sample
from run import HERE, conditions, load

GROUPS = [(m,a) for m in ("flow","ddpm") for a in ("conv","transformer")]


def evaluate(seed, target, exposure, group, direction, k, params, device, batch):
    key = [184710041,seed,int(target<0),int(10*exposure),group,19000+direction,N]
    z = np.random.default_rng(key).standard_normal((512,N))
    x = np.stack([z @ root(np.eye(N)+s*k) for s in (1,-1)],axis=1).astype("f")
    method, arch = GROUPS[group]
    outputs = []
    for radius in (1,8):
        pieces = []
        for chunk in torch.from_numpy(x.reshape(1,-1,N)).split(2*batch,dim=1):
            y = sample(method,arch,params,chunk.to(device),[radius])
            q = torch.diff(y.double(),n=3,dim=-1).square().mean(-1)
            pieces.append(q.cpu().numpy().reshape(-1,2))
        outputs.append(np.concatenate(pieces).reshape(2,256,2).mean(1))
    return np.stack(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-index", nargs="+",type=int,default=[0],
                        help="Zero-based rows in analysis/revision/inputs/old_ids.csv")
    parser.add_argument("--direction",nargs="+",type=int,default=[2,48,50,75])
    parser.add_argument("--all",action="store_true",help="Evaluate 384 models times 100 directions")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--draw-batch",type=int,default=32)
    parser.add_argument("--out",type=Path,default=HERE.parent/"build/bank-replay.csv")
    args = parser.parse_args()
    if args.threads<=0 or args.draw_batch<=0:
        parser.error("Thread count and draw batch must be positive")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    path = HERE.parent/"analysis/revision/inputs"
    with (path/"old_ids.csv").open(encoding="utf8") as f:
        ids = list(csv.DictReader(f))
    with np.load(path/"candidate_bank.npz",allow_pickle=False) as b:
        directions = b["K"]
    with np.load(path/"old_means.npz",allow_pickle=False) as obs:
        original = obs["means"]
        np.testing.assert_array_equal(obs["model_id"],[row["model_id"] for row in ids])
    fits = range(len(ids)) if args.all else args.model_index
    indices = range(len(directions)) if args.all else args.direction
    if any(i<0 or i>=len(ids) for i in fits) or any(i<0 or i>=len(directions) for i in indices):
        parser.error("Invalid model index or direction")
    cache = {}
    progress = 0
    peak = 0.
    start = time.monotonic()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["model_id","direction0","radius","half","sign","Q3","recorded_Q3","difference"])
        for i in fits:
            row = ids[i]
            key = (int(row["seed"]),float(row["a"]),float(row["p"]))
            group = GROUPS.index((row["method"],row["arch"]))
            if group not in cache:
                cache[group] = load(*GROUPS[group])[0]
            slot = conditions().index(key)
            p = {k:v[slot:slot+1].to(args.device) for k,v in cache[group].items()}
            for j in indices:
                m = evaluate(*key,group,j,directions[j],p,args.device,args.draw_batch)
                np.testing.assert_allclose(m, original[i,j],rtol=2e-5,atol=2e-5)
                peak = max(peak,float(np.abs(m-original[i,j]).max()))
                for r,h,s in np.ndindex(2,2,2):
                    x,y = m[r,h,s],original[i,j,r,h,s]
                    writer.writerow([row["model_id"],j,[1,8][r],h+1,[1,-1][s],x,y,x-y])
                progress += 1
            f.flush()
            print(f"{progress} fit-direction pairs verified, {time.monotonic()-start:.1f}s",flush=True)
    print("Maximum absolute half-mean difference in Q3:",peak)


if __name__=="__main__":
    main()
