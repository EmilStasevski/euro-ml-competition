"""Run the institutions / football-culture recipes (institutions.names()) through euro_holdout.run_holdout.

    uv run python data/build_institutions.py     # once: raw sources -> data/team_year_institutions.csv
    uv run python run_institutions.py --smoke    # one outer fold, 2 configs, nothing cached
    uv run python run_institutions.py            # full run, cache per recipe in data/cache/inst/
"""
import os

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[v] = "1"

import argparse
import sys
import time
import traceback
from pathlib import Path

from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import euro_common as ec        # noqa: E402
import euro_holdout as eh       # noqa: E402
import institutions as inst     # noqa: E402  (registers the new views / references in boost_fix)
import boost_fix as bf          # noqa: E402


def run_one(name, smoke):
    import warnings
    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        d = inst.load_inst(ROOT)
        fp = bf.build(name, smoke=smoke)
        cache = None if smoke else inst.cache_path(ROOT, name)
        if cache is not None and cache.exists():
            return name, "cached", 0.0
        tab, _, _ = eh.run_holdout({name: fp}, d, ec.FEATS_BASE, years=[2024] if smoke else None, cache=cache,
                                   verbose=False)
        return name, f"cv MAE {tab.cv_MAE.mean():.3f}  test MAE {tab.test_MAE.mean():.3f}", time.time() - t0
    except Exception:
        return name, "ERROR\n" + traceback.format_exc(), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    inst.load_inst(ROOT)
    names = inst.names()
    t0, errs = time.time(), []
    out = Parallel(n_jobs=a.jobs, return_as="generator_unordered", batch_size=1)(
        delayed(run_one)(n, a.smoke) for n in names)
    for k, (n, msg, dt) in enumerate(out, 1):
        print(f"[{k:3d}/{len(names)}] {time.time() - t0:6.0f}s  {n:48s} {dt:6.1f}s  {msg}", flush=True)
        if msg.startswith("ERROR"):
            errs.append(n)
    print("errors:", errs or "none")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
