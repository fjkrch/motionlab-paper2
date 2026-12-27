"""Export only the 384 synthetic mixed-mask fits and checks for the first eight input pairs.

Run with the original Study A archive. The NumPy files contain numeric arrays
only. Re-exports with different zip encoders can differ at the byte level.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent



def export(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    with (HERE.parent / "analysis/paired/tables/mixed_rows.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 768
    with zipfile.ZipFile(archive) as z:
        sha = {n: s for s, n in (line.split(maxsplit=1) for line in z.read("SHA256SUMS").decode().splitlines())}

        def read(name, digest=None):
            data = z.read(name)
            actual = hashlib.sha256(data).hexdigest()
            assert actual == sha[name] and (digest is None or digest == actual), name
            return io.BytesIO(data)

        for method in ("flow", "ddpm"):
            for arch in ("conv", "transformer"):
                prefix = method + "_" + arch
                records = {}
                for batch in range(4):
                    label = f"A_{prefix}_{batch:02d}"
                    folder = "raw/" + label + "/"
                    ids = list(csv.DictReader(io.TextIOWrapper(read(folder + "ids.csv"))))
                    chosen = [i for i, row in enumerate(ids) if float(row["p"]) in (0.2, 0.8)]
                    refs = [r for r in rows if r["label"] == label]
                    assert len(chosen) == len(refs) == 48
                    for i, ref in zip(chosen, refs):
                        assert all(float(ids[i][k]) == float(ref[k]) for k in ("slot","seed","a","p","radius"))
                        assert (ids[i]["arch"], ids[i]["method"]) == (arch, method)
                    slots = [int(ids[i]["slot"]) for i in chosen[::2]]
                    assert len(set(slots)) == 24
                    assert all([int(ids[i]["radius"]) for i in chosen[j:j+2]] == [1,8] for j in range(0,48,2))
                    digests = {r["weight_sha256"] for r in refs}
                    assert len(digests) == 1
                    weights = torch.load(read(folder + "train/2400.pt", digests.pop()),
                                         map_location="cpu", weights_only=True)
                    for name, tensor in weights.items():
                        x = tensor.numpy()[slots]
                        assert x.dtype == np.float32 and np.isfinite(x).all()
                        records.setdefault(name, []).append(x)
                    for key in ("seed", "a", "p"):
                        dtype = int if key == "seed" else float
                        records.setdefault(key, []).append(np.array([dtype(ids[i][key]) for i in chosen[::2]]))
                    for sign in ("plus", "minus"):
                        y = np.load(read(folder + sign + ".npy"), allow_pickle=False)[chosen]
                        q = np.mean(np.diff(y.astype(np.float64), n=3, axis=2)**2, axis=2)
                        np.testing.assert_allclose(q.mean(1), [float(r[sign]) for r in refs], rtol=0, atol=1e-10)
                        records.setdefault("first8_" + sign, []).append(q[:, :8].reshape(24, 2, 8))
                arrays = {k: np.concatenate(x) for k, x in records.items()}
                assert all(len(x) == 96 for x in arrays.values())
                np.savez_compressed(out / (prefix + ".npz"), **arrays)
                print(prefix, "96 synthetic models", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.archive, args.out)
