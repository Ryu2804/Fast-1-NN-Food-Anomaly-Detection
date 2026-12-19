"""Scratch validation of paa/methods/ivf.py against the exact E02 scores (not part of the report).

Compares approx/exact IVF scores with outputs/scores/E02_brute_gpubatch.npy on a random 50k-query sample and
prints recall@1 (|diff| <= 1e-3*ref + 1e-7, the paa.metrics definition) plus the query time per config.

    python scripts/validate_ivf.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paa.data import OUT_DIR, load  # noqa: E402
from paa.methods import brute, ivf  # noqa: E402
from paa.metrics import REF_RUN  # noqa: E402

NQ = 50_000
SEED = 0
KS = (256, 1024, 4096)
NPROBES = (1, 2, 4, 8, 16)
RTOL = 1e-3


def recall(scores: np.ndarray, ref: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float((np.abs(s - r) <= RTOL * r + 1e-7).mean())


def main() -> None:
    ivf._no_tf32()
    bank, test = load()
    ref_all = np.load(OUT_DIR / "scores" / f"{REF_RUN}.npy")
    rng = np.random.default_rng(SEED)
    qidx = np.sort(rng.choice(len(test), NQ, replace=False))
    X, ref = np.ascontiguousarray(test[qidx]), ref_all[qidx].astype(np.float64)
    print(f"bank {bank.shape} queries {X.shape} reference {REF_RUN}")

    # brute-force baseline on the same 50k queries, same code path as E02
    bidx = brute.build(bank, "cuda", impl="gpu_batch")
    brute.query(bidx, X[:4096], "cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b_scores = brute.query(bidx, X, "cuda")
    torch.cuda.synchronize()
    b_s = time.perf_counter() - t0
    del bidx
    torch.cuda.empty_cache()
    print(f"brute gpu_batch: {b_s:.3f}s on {NQ} queries | recall {recall(b_scores, ref):.5f}")

    rows = []
    for K in KS:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        index = ivf.build(bank, "cuda", K=K, trainer="faiss", niter=20, seed=SEED)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0
        sizes = index["sizes_np"]
        size_stats = f"{sizes.min()}/{int(np.median(sizes))}/{sizes.max()}"
        print(f"\nK={K} build {build_s:.2f}s | cluster size min/med/max {size_stats}")
        for mode, probes in (("approx", NPROBES), ("exact", (4,))):
            for p in probes:
                ivf.query(index, X[:4096], "cuda", nprobe=p, mode=mode)  # warm-up
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                s = ivf.query(index, X, "cuda", nprobe=p, mode=mode)
                torch.cuda.synchronize()
                q_s = time.perf_counter() - t0
                rows.append((K, p, mode, recall(s, ref), q_s, b_s / q_s, torch.cuda.max_memory_allocated() / 2**30))
                print(f"  {mode:6s} nprobe={p:3d} recall {rows[-1][3]:.5f} | {q_s:7.3f}s | x{b_s / q_s:5.1f} vs brute")
        del index
        torch.cuda.empty_cache()

    print("\n| K | nprobe | mode | recall@1 | time 50k (s) | x vs brute | peak GiB |")
    print("|---|---|---|---|---|---|---|")
    for K, p, mode, r, q_s, sp, mem in rows:
        print(f"| {K} | {p} | {mode} | {r:.5f} | {q_s:.3f} | {sp:.1f} | {mem:.2f} |")


if __name__ == "__main__":
    main()
