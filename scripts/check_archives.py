"""Optional replay against original local archives. No credential or network access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, help="Folder holding the original archive ZIPs")
    p.add_argument("--out", type=Path, default=ROOT/"build/archive-check")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not run with -O.")
    arc = args.archives.resolve()
    dest = args.out.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    if not arc.is_dir() or not (arc/"MotionLab-AD-A-E2.zip").is_file():
        raise FileNotFoundError("Provide the original archive folder. See docs/VERIFICATION.md.")
    os.environ.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory(prefix="paper2-archive-") as t:
        d = Path(t)
        rev = d / "revision"
        shutil.copytree(A/"revision",rev)

        def execute(name, script, *params):
            print(name,flush=True)
            with (dest/(name+".log")).open("w", encoding="utf8") as stream:
                subprocess.run([sys.executable,script,*params],cwd=d,
                               stdout=stream,stderr=subprocess.STDOUT,check=True)

        study = arc/"MotionLab-AD-A-E2.zip"
        execute("paired", A/"paired/paired.py","--archives",arc,"--out","paired")
        execute("directions",rev/"directions.py","--archives",arc,"--out","fresh")
        execute("contrasts",rev/"contrasts.py","--out","fresh")
        execute("blocks",rev/"reference_blocks.py","--archive",study,"--out","fresh")
        execute("recolor",rev/"recolor/recolor.py","--archive",study,"--out","recolor")
        execute("chronology",rev/"chronology/chronology.py",arc,"chronology")
        execute("map",A/"map_claims.py","--archives",arc,"--check","--rehash")
        results = {}
        for item,ref,count in (("paired","paired/tables",17),("fresh","revision/results",12),
                               ("recolor","revision/recolor",6),("chronology","revision/chronology",2)):
            records = sorted((d/item).glob("*.csv"))
            if len(records)!=count:
                raise ValueError(f"{item} produced {len(records)} files, expected {count}")
            for f in records:
                path = A/ref/f.name
                if not path.is_file():
                    raise FileNotFoundError(path)
                same = f.read_bytes() == path.read_bytes()
                if not same:
                    pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(f),
                        check_dtype=False,rtol=1e-8,atol=1e-9,obj=f.name)
                results[path.relative_to(ROOT).as_posix()] = {
                    "byte_match":same,"sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
        (dest/"results.json").write_text(json.dumps(results,indent=2)+"\n", encoding="utf8")
        print(f"Matched {len(results)} tables, {sum(r['byte_match'] for r in results.values())} byte-identical.")


if __name__ == "__main__":
    main()
