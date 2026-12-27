"""Length-32 mixed-mask model and generator for the Gaussian experiment.

Follows the archived Study A network.py, model.py and runtime.py. Leading
dimension indexes independent networks. The sampler takes one radius per fit.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

N = 32
LAG = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
H = 0.05 * (LAG == 2) + 0.30 * (LAG == 3)
SEEDS = [931501 + 113 * i for i in range(24)]


def root(cov):
    e, v = np.linalg.eigh(cov)
    if e.min() <= 0:
        raise ValueError("Covariance must be positive definite")
    return (v * np.sqrt(e)) @ v.T


def key(seed, stream):
    return int(seed) + 2_000_000 * stream


def masks(radii, device):
    ix = torch.arange(N, device=device)
    delta = ix[None, :] - ix[:, None]
    return (delta + 8).clamp(0, 16), delta.abs()[None] <= torch.as_tensor(radii, device=device).reshape(-1,1,1)


def features(t):
    s = t[..., None]
    return F.pad(torch.cat([s, s*s, torch.sin(math.pi*s), torch.cos(math.pi*s)], -1), (0,6))


def project(x, w, b=None):
    y = torch.bmm(x.flatten(1, -2), w)
    if b is not None:
        y = y + b
    return y.view(*x.shape[:-1], w.shape[-1])


def predict(method, arch, p, x, tf, mask):
    rel, ok = mask
    n, batch, length = x.shape
    z = F.pad(x[..., None], (0, 2))
    expanded = tf.expand(n, batch, length, 10)
    h = project(torch.cat([z, z*expanded[..., :1], expanded], -1), p["input"], p["ib"])
    for block in "ab":
        v0 = F.layer_norm(h, (32,))
        bias = p[block + "pos"][:, :, rel]
        if arch == "conv":
            vals = project(v0, p[block+"v"]).view(n,batch,length,2,16).permute(0,3,2,1,4)
            mix = (bias * ok[:,None]) @ vals.flatten(-2)
            y = mix.view(n,2,length,batch,16).permute(0,3,2,1,4)
        else:
            qkv = project(v0,p[block+"qkv"]).view(n,batch,length,3,2,16)
            q,k,v = qkv.permute(3,0,1,4,2,5).unbind(0)
            logits = (q @ k.transpose(-1,-2)) * .25 + bias[:,None]
            attn = logits.masked_fill(~ok[:,None,None], -torch.inf).softmax(-1)
            y = (attn @ v).transpose(2,3)
        h = h + project(y.reshape_as(h), p[block+"pr"])
        hidden = F.silu(project(h,p[block+"w"],p[block+"b"]))
        h = h + project(hidden,p[block+"o"],p[block+"d"])
    f = project(h,p["out"],p["ob"])[...,0]
    if method == "flow":
        return f
    angle = 1.53 * tf[...,0]
    return torch.sin(angle)*x + torch.cos(angle)*f


@torch.no_grad()
def sample(method, arch, p, z, radii):
    mask = masks(radii, z.device)
    phase = torch.arange(32, device=z.device, dtype=z.dtype).reshape(32,1,1,1)/32
    times = features(phase if method == "flow" else 1-phase)
    x = z
    for j in range(32):
        v = predict(method, arch, p, x, times[j], mask)
        if method == "flow":
            x = x + v/32
        else:
            theta, next_theta = 1.53*(32-j)/32, 1.53*(31-j)/32
            x0 = (x - math.sin(theta)*v)/math.cos(theta)
            x = math.cos(next_theta)*x0 + math.sin(next_theta)*v
    return x


def initialize(method, arch, specs, device):
    params = {}
    # Draw all Q, K and V blocks to preserve the common initialization.
    for seed, _, _ in specs:
        rng = torch.Generator().manual_seed(key(seed, 1 if method=="flow" else 2))

        def draw(i,j,gain):
            return torch.randn((i,j), generator=rng) * (gain/math.sqrt(i))

        p = dict(input=draw(16,32,1), ib=draw(1,32,0), out=draw(32,1,.18), ob=draw(1,1,0))
        for b in "ab":
            p[b+"w"], p[b+"b"] = draw(32,32,.7), draw(1,32,0)
            p[b+"o"], p[b+"d"] = draw(32,32,.55), draw(1,32,0)
            qkv = draw(32,96,.55)
            p[b+"pr"] = draw(32,32,.45)
            pos = -torch.tensor([[.9],[.35]]) * torch.arange(-8,9)[None].abs()
            if arch == "conv":
                p[b+"v"], p[b+"pos"] = qkv[:,64:].contiguous(), pos.softmax(-1)
            else:
                p[b+"qkv"], p[b+"pos"] = qkv, pos
        assert sum(v.numel() for v in p.values()) == (8965 if arch=="conv" else 13061)
        for k,v in p.items():
            params.setdefault(k, []).append(v)
    return {k:torch.nn.Parameter(torch.stack(v).to(device)) for k,v in params.items()}


def schedule(specs, steps):
    probs = np.array([p for _,_,p in specs])
    ranks = np.stack([np.random.default_rng(key(seed,3)).random((steps//20,20)).argsort(-1)
                      for seed,_,_ in specs])
    wide = ranks < (20*probs)[:,None,None]
    assert (wide.sum(2) == np.rint(20*probs)[:,None]).all()
    return np.where(wide.reshape(len(specs),steps),8,1)


def fit(method, arch, specs, device, steps=2400):
    p = initialize(method,arch,specs,device)
    opt = torch.optim.Adam(p.values(), lr=.0015, fused=device=="cuda")
    radii = torch.as_tensor(schedule(specs,steps),device=device)
    factors = torch.as_tensor(np.stack([root(a**LAG) for _,a,_ in specs]), device=device,dtype=torch.float32)
    for block in range(steps//100):
        opt.param_groups[0]["lr"] = .0015 if block < 16 else .0006
        def randoms(stream, sample_fn):
            data = [sample_fn(np.random.default_rng([key(seed,stream),block])) for seed,_,_ in specs]
            return torch.as_tensor(np.stack(data),device=device,dtype=torch.float32)
        def normal(rng):
            return rng.standard_normal((6400,N)).astype("f")
        z = randoms(20, normal)
        x = randoms(21, normal) @ factors
        if method == "flow":
            t = randoms(23, lambda rng:rng.random((6400,1), dtype="f"))
            state, target = (1-t)*z + t*x, x-z
        else:
            t = randoms(23, lambda rng:rng.integers(1,129,size=(6400,1)).astype("f")/128)
            state, target = torch.cos(1.53*t)*x + torch.sin(1.53*t)*z, z
        tf = features(t)
        for j in range(100):
            row = slice(64*j,64*(j+1))
            mask = masks(radii[:,100*block+j],device)
            opt.zero_grad(set_to_none=True)
            prediction = predict(method,arch,p,state[:,row],tf[:,row],mask)
            (prediction-target[:,row]).square().mean((1,2)).sum().backward()
            opt.step()
    return p
