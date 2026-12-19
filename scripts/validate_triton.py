"""Correctness check for brute impl='triton_fused' against gpu_batch on 50k random queries.

Run: python scripts/validate_triton.py
Pass: max_abs_diff < 1e-6 and recall (|diff| <= 1e-3*ref + 1e-7) == 1.0.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paa.data import load  # noqa: E402
from paa.methods import brute  # noqa: E402

N_QUERIES = 50_000
CHUNK = 512  # smaller than gpu_batch default 1024 to keep GPU peak < 1 GB


def main() -> None:
    bank, test = load()
    rng = np.random.default_rng(0)
    X = test[np.sort(rng.choice(len(test), N_QUERIES, replace=False))]

    idx_ref = brute.build(bank, "cuda", impl="gpu_batch")
    t0 = time.perf_counter()
    ref = brute.query(idx_ref, X, "cuda", chunk=CHUNK)
    t_ref = time.perf_counter() - t0

    idx_tri = brute.build(bank, "cuda", impl="triton_fused")
    # compile + run once, then time
    brute.query(idx_tri, X[:1024], "cuda")
    t0 = time.perf_counter()
    got = brute.query(idx_tri, X, "cuda")
    t_tri = time.perf_counter() - t0

    ref64 = ref.astype(np.float64)
    got64 = got.astype(np.float64)
    diff = np.abs(got64 - ref64)
    max_abs = float(diff.max())
    tol = 1e-3 * ref64 + 1e-7
    recall = float((diff <= tol).mean())
    ok = max_abs < 1e-6 and recall == 1.0
    print(
        f"n={N_QUERIES} max_abs_diff={max_abs:.3e} recall={recall:.6f} gpu_batch={t_ref:.3f}s triton_fused={t_tri:.3f}s"
    )
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
