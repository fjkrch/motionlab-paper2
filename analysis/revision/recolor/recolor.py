"""Reconstruct the Study A recoloring diagnostic directly from its ZIP64 archive.

python recolor.py --archive /path/to/MotionLab-AD-A-E2.zip --out .
python recolor.py --from-csv . --out replay

The second command recomputes summaries from the two compact per-record CSVs.
Only the first command regenerates those records and tests the archived data.
"""
import argparse
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.stats import t


STAGES = ("pre", "post", "ridge10")
KEYS = ["method", "arch", "seed", "a", "p", "radius"]
MIX = (0.2, 0.8)
N = 32
DIST = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
TARGET = {a: a ** DIST for a in (0.8, -0.8)}
Q = {a: 20 - 30*a + 12*a*a - 2*a**3 for a in TARGET}


def root(c):
    eigenvalues, u = np.linalg.eigh(c)
    assert eigenvalues.min() > 0
    return (u * np.sqrt(eigenvalues)) @ u.T


ROOTS = {a: root(c) for a, c in TARGET.items()}


def rough(x):
    return np.square(np.diff(x, 3, axis=1)).mean(axis=1)


def relative(c, target):
    return 100 * np.linalg.norm(c) / np.linalg.norm(target)


def measure(c, x, xp, xm, a, result, stage):
    delta = (rough(xp) - rough(xm)).mean()
    result[stage+"_err_pct"] = relative(c - TARGET[a], TARGET[a])
    result[stage+"_audit_q"] = rough(x).mean()
    result[stage+"_D"] = delta
    result[stage+"_Y_pp"] = 100 * delta / Q[a]


def arm(row, arrays):
    cal, audit, plus, minus = (x[row.i].astype(np.float64) for x in arrays)
    a = row.a
    result = row._asdict()
    mu = cal.mean(axis=0)
    cc = np.cov(cal, rowvar=False)
    ca = np.cov(audit, rowvar=False)
    cov = {"cal": cc, "pre": ca}
    measure(ca, audit, plus, minus, a, result, "pre")
    result["cal_err_pct"] = relative(cc - TARGET[a], TARGET[a])
    result["cal_q"] = rough(cal).mean()
    result["cal_lag8"] = np.diag(np.corrcoef(cal, rowvar=False), 8).mean()
    result["pre_lag8"] = np.diag(np.corrcoef(audit, rowvar=False), 8).mean()
    d, u = np.linalg.eigh(cc)
    assert d.min() > 0
    for stage, factor in (("post", 1), ("ridge10", 10)):
        ridge = factor * 1e-6 * np.trace(cc) / N
        # Row vectors multiply on the right. This order is essential.
        w = ((u * (d + ridge)**(-0.5)) @ u.T) @ ROOTS[a]
        y = (audit - mu) @ w
        cov[stage] = np.cov(y, rowvar=False)
        np.testing.assert_allclose(cov[stage], w.T @ ca @ w, atol=1e-11, rtol=0)
        result[stage+"_ridge"] = ridge
        measure(cov[stage], y, (plus-mu) @ w, (minus-mu) @ w, a, result, stage)
    return result, cov


def calipers(rows, cov, archived):
    """All 21 unordered comparisons in each seed × target × recipe × operator."""
    pairs = []
    for i, x in enumerate(rows):
        for j, y in enumerate(rows[:i]):
            if (x["seed"], x["a"]) != (y["seed"], y["a"]):
                continue
            a = x["a"]
            rec = {key: x[key] for key in ["label", "seed", "method", "arch", "a"]}
            rec.update(i=i, j=j, p_i=x["p"], r_i=x["radius"], p_j=y["p"], r_j=y["radius"])
            rec["same_mixed_fit"] = x["p"] in MIX and x["slot"] == y["slot"]
            for stage in ("cal", "pre"):
                key = "cal_q" if stage == "cal" else "pre_audit_q"
                err = max(x[stage+"_err_pct"], y[stage+"_err_pct"])
                gap = relative(cov[i][stage] - cov[j][stage], TARGET[a])
                qdiff = 100 * abs(x[key] - y[key]) / Q[a]
                lagdiff = abs(x[stage+"_lag8"] - y[stage+"_lag8"])
                ok = err <= 10 and gap <= 5 and qdiff <= 5 and lagdiff <= .03
                rec[stage+"_pass"] = ok
                old = archived[stage].loc[(i, j)]
                assert ok == old.eligible and x["seed"] == old.seed and a == old.target
                np.testing.assert_allclose(
                    [err, gap, qdiff, lagdiff],
                    [100*max(old.rel_i, old.rel_j), 100*old.cov_diff, old.q_diff, old.lag8_diff],
                    rtol=0, atol=1e-9)
            rec["pass_both"] = rec["cal_pass"] and rec["pre_pass"]
            pairs.append(rec)
            if rec["same_mixed_fit"]:
                assert {x["radius"], y["radius"]} == {1, 8}
                for stage in STAGES:
                    gap = relative(cov[i][stage] - cov[j][stage], TARGET[a])
                    # Each mixed weight pair contributes only once to the gap mean.
                    wide = x if x["radius"] == 8 else y
                    wide[stage+"_pair_gap_pct"] = gap
    return pairs


def original(zip_path):
    records, pair_records = [], []
    with ZipFile(zip_path) as z:
        hashes = {name: h for h, name in
                  (line.split(maxsplit=1) for line in z.read("SHA256SUMS").decode().splitlines())}

        def read(path):
            data = z.read(path)
            if hashlib.sha256(data).hexdigest() != hashes[path]:
                raise ValueError("Archive SHA-256 mismatch for " + path)
            return io.BytesIO(data)

        labels = sorted(p.split("/")[1] for p in z.namelist()
                        if p.startswith("raw/A_") and p.endswith("/ids.csv"))
        assert len(labels) == 16
        for label in labels:
            base = "raw/" + label + "/"
            ids = pd.read_csv(read(base + "ids.csv"))
            ids["label"], ids["i"] = label, np.arange(len(ids))
            assert len(ids) == 84 and (ids.dist == "gaussian").all()
            arrays = [np.load(read(base+name+".npy"), allow_pickle=False)
                      for name in ("cal", "audit", "plus", "minus")]
            for x, n in zip(arrays, (4096, 4096, 2048, 2048)):
                assert x.shape == (84, n, N) and x.dtype == np.float32 and np.isfinite(x).all()
            rows, cov = zip(*(arm(r, arrays) for r in ids.itertuples(index=False)))
            del arrays
            old = {s: pd.read_csv(read(base+f+".csv")).set_index(["i", "j"])
                   for s, f in (("cal", "caliper"), ("pre", "audit_caliper"))}
            pair_records.extend(calipers(rows, cov, old))
            records.extend(rows)
            print("Reconstructed", label, flush=True)
        df = pd.DataFrame.from_records(records)
        old = pd.read_csv(read("tables/A_arms.csv")).set_index(KEYS).sort_index()
        fresh = df.set_index(KEYS).sort_index()
        assert fresh.index.equals(old.index)
        np.testing.assert_allclose(fresh[["pre_D", "pre_Y_pp", "pre_audit_q"]].values,
                                   old[["D", "Y", "audit"]].values, atol=1e-9, rtol=0)
        old = pd.read_csv(read("tables/covariance_means.csv"))
        group = ["method", "arch", "a", "p", "radius"]
        old = old.set_index(group).sort_index()
        fresh = df.groupby(group).mean(numeric_only=True)
        assert fresh.index.equals(old.index) and len(old) == 56
        for s, name in zip(STAGES, ("audit", "transport1", "transport10")):
            np.testing.assert_allclose(fresh[s+"_err_pct"], 100*old[name+"_cov_rel"], atol=1e-9, rtol=0)
            if s != "pre":
                np.testing.assert_allclose(fresh[s+"_Y_pp"], old[name+"_Y"], atol=1e-9, rtol=0)
        print("Verified raw-file hashes, original arms, 56 group means and calipers.")
    return df, pd.DataFrame.from_records(pair_records)


def summarize(df, pairs, out):
    assert len(df) == 1344 and not df.duplicated(KEYS).any()
    assert set(df.seed) == {931501+113*i for i in range(24)}
    assert set(df.a) == {-.8, .8}
    assert len(pairs) == 4032 and pairs.same_mixed_fit.sum() == 384
    arms = df[df.p.isin(MIX)]
    assert len(arms) == 768 and arms.groupby(["label", "slot"]).size().eq(2).all()
    counts, seeds, results = [], [], []

    def add(a, sample, endpoint, obs, seed_frame):
        assert len(seed_frame) == 24 and seed_frame.index.is_unique
        assert np.isfinite(seed_frame.values).all()
        metadata = dict(target=a, sample=sample, endpoint=endpoint)
        summary = dict(**metadata, n_seeds=24, n_rows=len(obs),
                       n_fits=len(obs.drop_duplicates(["label", "slot"])))
        frame = seed_frame.copy()
        frame["change"] = frame.post - frame.pre
        for seed, record in frame.iterrows():
            seeds.append(dict(**metadata, seed=seed, **record.to_dict()))
        for s in frame:
            mid = frame[s].mean()
            h = t.ppf(.975, 23) * frame[s].std(ddof=1) / np.sqrt(24)
            summary.update({s: mid, s+"_lo95": mid-h, s+"_hi95": mid+h})
        results.append(summary)

    def average(d, key):
        return d.groupby("seed")[[s+"_"+key for s in STAGES]].mean().set_axis(STAGES, axis=1)

    for a, all_rows in (("both", df), ("smooth", df[df.a == .8]), ("alternating", df[df.a == -.8])):
        mixed = all_rows[all_rows.p.isin(MIX)]
        refs = all_rows[~all_rows.p.isin(MIX)]
        for sample, part in (("all", all_rows), ("mixed", mixed), ("reference", refs)):
            add(a, sample, "audit_error_pct", part, average(part, "err_pct"))
        for (p, r), part in all_rows.groupby(["p", "radius"]):
            sample = f"p{p:g}_r{r}"
            add(a, sample, "audit_error_pct", part, average(part, "err_pct"))
            if a != "both":
                add(a, sample, "Y_pp", part, average(part, "Y_pp"))
        wide = mixed[mixed.radius == 8]
        assert wide.groupby("seed").size().nunique() == 1
        add(a, "mixed", "mask_gap_pct", mixed, average(wide, "pair_gap_pct"))
        if a == "both":
            continue
        for radius, part in mixed.groupby("radius"):
            add(a, f"mixed_r{radius}", "Y_pp", part, average(part, "Y_pp"))
        for key, suffix in (("Y_pp", "_pp"), ("D", "_raw")):
            s, w, u, v = (average(mixed[(mixed.p == p) & (mixed.radius == r)], key)
                          for p in MIX for r in (1, 8))
            low, high = w-s, v-u
            for endpoint, d in {"M20": low, "M80": high, "M": (low+high)/2,
                                "T": (u+v-s-w)/2, "J": high-low}.items():
                part = mixed if endpoint not in ("M20", "M80") else mixed[
                    mixed.p == (.2 if endpoint == "M20" else .8)]
                add(a, "mixed", endpoint+suffix, part, d)

    for sample, m in {
        "all": np.ones(len(pairs), dtype=bool),
        "both_mixed": pairs.p_i.isin(MIX) & pairs.p_j.isin(MIX),
        "different_radii": pairs.r_i != pairs.r_j,
        "same_mixed_fit": pairs.same_mixed_fit,
        "same_mixed_fit_smooth": pairs.same_mixed_fit & (pairs.a == .8),
        "same_mixed_fit_alternating": pairs.same_mixed_fit & (pairs.a == -.8),
    }.items():
        part = pairs[m]
        counts.append(dict(sample=sample, proposed=len(part), calibration=part.cal_pass.sum(),
                           audit=part.pre_pass.sum(), both=part.pass_both.sum()))
    out.mkdir(parents=True, exist_ok=True)
    means = arms.groupby(["a", "method", "arch", "p", "radius"])
    assert len(means) == 32 and means.size().eq(24).all()
    columns = [s+k for s in STAGES for k in ("_err_pct", "_Y_pp", "_D")]
    means[columns].mean().reset_index().to_csv(out/"mixed_arm_means.csv", index=False)
    pd.DataFrame(seeds).to_csv(out/"recolor_by_seed.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(out/"recolor_summary.csv", index=False)
    pd.DataFrame(counts).to_csv(out/"caliper_counts.csv", index=False)
    print(summary[summary["sample"].isin(["mixed", "all"]) &
                  summary.endpoint.isin(["M_pp", "J_pp", "mask_gap_pct", "audit_error_pct"])].round(5).to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--archive", type=Path, default=Path("outputs/MotionLab-AD-A-E2.zip"))
    src.add_argument("--from-csv", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    if args.from_csv:
        df, pairs = (pd.read_csv(args.from_csv/f)
                     for f in ("recolor_arms.csv", "caliper_pairs.csv"))
    else:
        df, pairs = original(args.archive)
        args.out.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out/"recolor_arms.csv", index=False)
        pairs.to_csv(args.out/"caliper_pairs.csv", index=False)
    summarize(df, pairs, args.out)


if __name__ == "__main__":
    main()
