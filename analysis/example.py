"""One illustrative CPU refit of synthetic Flow, seed 931501, a=0.8, p=0.2."""
import math
import numpy as np
import torch
import torch.nn.functional as F

SEED, A = 931501, 0.8
N = 32
LAG = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
OFFSET = torch.arange(N)[None, :] - torch.arange(N)[:, None]
H = 0.05 * (LAG == 2) + 0.30 * (LAG == 3)
Q_TARGET = 20 - 30*A + 12*A**2 - 2*A**3


def key(stream):
    return SEED + 2_000_000 * stream


def root(cov):
    values, vectors = np.linalg.eigh(cov)
    assert values.min() > 0
    return (vectors * np.sqrt(values)) @ vectors.T


def initialize():
    g = torch.Generator().manual_seed(key(1))

    def draw(m, n, gain):
        return torch.randn((m, n), generator=g) * (gain / math.sqrt(m))

    # Preserve the shared initialization order, including zero biases and unused Q,K.
    p = dict(input=draw(16, 32, 1), ib=draw(1, 32, 0),
             out=draw(32, 1, 0.18), ob=draw(1, 1, 0))
    for b in "ab":
        p[b+"w"], p[b+"b"] = draw(32, 32, 0.7), draw(1, 32, 0)
        p[b+"o"], p[b+"d"] = draw(32, 32, 0.55), draw(1, 32, 0)
        p[b+"v"] = draw(32, 96, 0.55)[:, 64:].contiguous()
        p[b+"pr"] = draw(32, 32, 0.45)
        logits = -torch.tensor([[0.9], [0.35]]) * torch.arange(-8, 9).abs()
        p[b+"pos"] = logits.softmax(-1)  # Unconstrained after initialization.
    assert sum(v.numel() for v in p.values()) == 8965
    return {name: torch.nn.Parameter(v) for name, v in p.items()}


def velocity(p, x, t, radius):
    # x is [batch, position], t is [batch, 1]. Ten features stay zero.
    local = F.pad(x[..., None], (0, 2))
    time = torch.cat((t, t*t, torch.sin(math.pi*t), torch.cos(math.pi*t)), 1)
    features = torch.cat((local, local*t[..., None], time[:, None].expand(-1, N, -1)), 2)
    h = F.pad(features, (0, 6)) @ p["input"] + p["ib"]
    for b in "ab":
        # Each head shares one coefficient per offset. Missing entries contribute zero.
        kernel = p[b+"pos"][:, (OFFSET + 8).clamp(0, 16)] * (OFFSET.abs() <= radius)
        v = F.layer_norm(h, (32,)) @ p[b+"v"]
        v = v.reshape(len(x), N, 2, 16).transpose(1, 2)
        mixed = (kernel @ v).transpose(1, 2).reshape_as(h)
        h = h + mixed @ p[b+"pr"]
        h = h + (F.silu(h @ p[b+"w"] + p[b+"b"]) @ p[b+"o"] + p[b+"d"])
    return (h @ p["out"] + p["ob"]).squeeze(-1)


def schedule():
    ranks = np.random.default_rng(key(3)).random((120, 20)).argsort(axis=1)
    assert np.all((ranks < 4).sum(1) == 4)
    return np.where(ranks.ravel() < 4, 8, 1)


def fit():
    p = initialize()
    opt = torch.optim.Adam(p.values(), lr=0.0015)
    radii = schedule()
    target_root = torch.from_numpy(root(A**LAG)).float()
    for block in range(24):
        if block == 16:
            opt.param_groups[0]["lr"] = 0.0006

        def rng(stream):
            return np.random.default_rng([key(stream), block])

        z = torch.from_numpy(rng(20).standard_normal((6400, N))).float()
        x = torch.from_numpy(rng(21).standard_normal((6400, N))).float() @ target_root
        t = torch.from_numpy(rng(23).random((6400, 1), dtype=np.float32))
        state, target = (1-t)*z + t*x, x-z
        for j in range(100):
            batch = slice(64*j, 64*(j+1))
            opt.zero_grad(set_to_none=True)
            pred = velocity(p, state[batch], t[batch], int(radii[100*block+j]))
            loss = (pred - target[batch]).square().mean()
            loss.backward()
            opt.step()
    return p


@torch.no_grad()
def score(p, starts, radius):
    """Return Q3 for every draw, using 32 explicit Euler steps."""
    scores = []
    for x in starts.split(256):
        for j in range(32):
            t = x.new_full((len(x), 1), j/32)
            x = x + velocity(p, x, t, radius)/32
        scores.append(torch.diff(x.double(), n=3, dim=1).square().mean(1))
    return torch.cat(scores)


def main():
    torch.set_num_threads(2)
    print("Training 2400 updates, seed 931501, a=0.8, p=0.2", flush=True)
    p = fit()
    # Pair the same 2048 base draws across both signs and both radii.
    base = np.random.default_rng(key(16)).standard_normal((2048, N)).astype("f")
    starts = [torch.from_numpy(base.astype(float) @ root(np.eye(N) + s*H)).float()
              for s in (1, -1)]
    responses = {}
    for r in (1, 8):
        plus, minus = [score(p, x, r) for x in starts]
        delta = (plus - minus).mean().item()
        assert math.isfinite(delta)
        responses[r] = 100 * delta / Q_TARGET
        print(f"r={r}  Q+={plus.mean():.6f}  Q-={minus.mean():.6f}  "
              f"Delta={delta:+.6f}  Y={responses[r]:+.3f} pp")
    print(f"Y8 - Y1 = {responses[8] - responses[1]:+.3f} pp")


if __name__ == "__main__":
    main()
