"""Verify a clean checkout, recompute the analyses, and regenerate the paper plots."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "analysis"


def verify_files():
    count = 0
    for entry in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Snapshot mismatch in {name}. Use a clean checkout.")
        count += 1
    print(f"Verified {count} files in the analysis snapshot.", flush=True)


def run(script, cwd, *args, verbose=False):
    result = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    if verbose or result.returncode:
        print(result.stdout, flush=True)
    result.check_returncode()
    print(f"OK  {script}", flush=True)


def compare(reference, current):
    import pandas as pd
    expected, actual = (pd.read_csv(p) for p in (reference, current))
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_exact=False,
                                  rtol=1e-8, atol=1e-10, obj=reference.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Only check the file manifest, using the standard library")
    parser.add_argument("--verbose", action="store_true", help="Print underlying script logs")
    parser.add_argument("--out", type=Path, default=ROOT / "build", help="Write figures, tables and CSVs here")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    verify_files()
    if args.verify_only:
        return
    out = args.out.resolve()
    if out == ROOT or out == SOURCE or SOURCE in out.parents:
        raise ValueError("Choose an output directory outside analysis/ and distinct from the project root.")
    out.mkdir(exist_ok=True, parents=True)
    os.environ.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    with TemporaryDirectory(prefix="paper2-") as scratch:
        a = Path(scratch) / "analysis"
        shutil.copytree(SOURCE, a, ignore=shutil.ignore_patterns("tex", "__pycache__"))
        rev = a / "revision"
        run("check_results.py", a, verbose=args.verbose)
        dest = rev / "results"
        dest.rename(rev / "reference_results")
        for name in ("directions.py", "reference_blocks.py", "contrasts.py"):
            run(name, rev, verbose=args.verbose)
        computed = list(dest.glob("*.csv"))
        expected = {p.name for p in (rev / "reference_results").glob("*.csv")} - {"archive_checks.csv"}
        if {p.name for p in computed} != expected:
            raise RuntimeError("Incomplete revision table set")
        for f in computed:
            compare(rev / "reference_results" / f.name, f)
        rec = rev / "recolor"
        fresh = rev / "recomputed"
        run("recolor.py", rec, "--from-csv", rec, "--out", fresh, verbose=args.verbose)
        names = {"recolor_summary.csv", "recolor_by_seed.csv", "mixed_arm_means.csv", "caliper_counts.csv"}
        for name in names:
            compare(rec / name, fresh / name)
            shutil.copyfile(fresh / name, rec / name)
        print(f"Matched {len(expected) + len(names)} regenerated result tables.", flush=True)
        run("tabulate_paper.py", a, verbose=args.verbose)
        run("figures.py", a, verbose=args.verbose)
        run("revision_figures.py", rev, "--out", a / "tex", verbose=args.verbose)
        figures = list((a / "tex/figures").glob("*.pdf"))
        tables = list((a / "tex/tables").glob("*.tex"))
        if len(figures) != 9 or not tables:
            raise RuntimeError("Expected nine figures and nonempty LaTeX table set.")
        shutil.copytree(a / "tex", out, dirs_exist_ok=True)
        shutil.copytree(dest, out / "results", dirs_exist_ok=True)
        shutil.copytree(fresh, out / "recolor", dirs_exist_ok=True)
        print(f"Verified. Wrote {len(figures)} figures and {len(tables)} LaTeX table files in {out}.")


if __name__ == "__main__":
    main()
