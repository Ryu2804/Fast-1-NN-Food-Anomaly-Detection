"""IVF with a fused Triton search kernel: divide & conquer (k-means partition) + greedy probing, GPU-native.

BUILD: identical to paa/methods/ivf.py (k-means via e-means / Lloyd / faiss, bank re-ordered by cluster in CSR
layout, per-cluster radii). Only the query step differs.

QUERY (mode="approx")
  1. Greedy probe: one matmul against the K centroids + topk -> the nprobe nearest clusters of every query.
  2. Group the Q * nprobe (query, cluster) pairs by cluster with one sort, and cut every cluster's pair list into
     tiles of BLOCK_Q queries. All of this is vectorised torch (no Python loop over clusters or queries).
  3. One Triton launch: a program per tile loads its BLOCK_Q queries and streams the members of its cluster in
     BLOCK_N blocks, computing ||m||^2 - 2 q.m with an fp32 IEEE dot (no TF32) and a running row min. The result is
     merged into out[q] with an atomic min on the int32 bit pattern (valid because the values are >= 0).
QUERY (mode="exact")
  4. After step 3, u(q) is an upper bound on the NN distance. Every cluster j with lower bound
     max(0, ||q - c_j|| - r_j) < u(q) that was not probed is searched in a second launch of the same kernel. One
     extra pass is enough: a cluster whose bound is >= u(q) cannot hold a closer point, and u only decreases.

Complexity (N bank rows, Q queries, d = 32, K clusters, P = nprobe, s = N / K mean cluster size)
  query approx: time O(Q K d) for the probe + O(Q P s d) for the search, i.e. about P / K of brute force's
                O(Q N d); space O(Q P) for the pairs (no Q x N or Q x s block is ever materialised).
  query exact:  + O(Q K) bound evaluations + the search of the surviving clusters (data dependent; brute force in
                the worst case).
"""

import numpy as np
import torch
import triton
import triton.language as tl

from paa.methods import ivf as _ivf

MARGIN = _ivf.MARGIN
INF_BITS = 0x7F800000  # +inf as int32


@triton.jit
def _ivf_kernel(
    T_ptr,  # (Q, D) float32 queries
    Qsq_ptr,  # (Q,) float32 ||q||^2
    M_ptr,  # (N, D) float32 bank, re-ordered by cluster
    Msq_ptr,  # (N,) float32 ||m||^2
    Off_ptr,  # (K + 1,) int64 CSR offsets of the clusters
    Pq_ptr,  # (P_total,) int64 query id of every (query, cluster) pair, sorted by cluster
    TileC_ptr,  # (n_tiles,) int64 cluster of the tile
    TileS_ptr,  # (n_tiles,) int64 first pair of the tile
    TileL_ptr,  # (n_tiles,) int64 number of pairs in the tile (<= BLOCK_Q)
    Out_ptr,  # (Q,) int32 bit pattern of the best squared distance so far
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.load(TileC_ptr + pid)
    s = tl.load(TileS_ptr + pid)
    ln = tl.load(TileL_ptr + pid)
    rq = tl.arange(0, BLOCK_Q)
    qmask = rq < ln
    qid = tl.load(Pq_ptr + s + rq, mask=qmask, other=0)
    rd = tl.arange(0, D)
    q = tl.load(T_ptr + qid[:, None] * D + rd[None, :], mask=qmask[:, None], other=0.0)
    lo = tl.load(Off_ptr + c)
    hi = tl.load(Off_ptr + c + 1)
    best = tl.full((BLOCK_Q,), float("inf"), dtype=tl.float32)
    rn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        cols = start + rn
        nmask = cols < hi
        m = tl.load(M_ptr + cols[:, None] * D + rd[None, :], mask=nmask[:, None], other=0.0)
        msq = tl.load(Msq_ptr + cols, mask=nmask, other=float("inf"))
        dot = tl.dot(q, tl.trans(m), input_precision="ieee")
        d2 = msq[None, :] - 2.0 * dot
        best = tl.minimum(best, tl.min(d2, axis=1))
    qsq = tl.load(Qsq_ptr + qid, mask=qmask, other=0.0)
    val = tl.maximum(best + qsq, 0.0)
    tl.atomic_min(Out_ptr + qid, val.to(tl.int32, bitcast=True), mask=qmask)


def build(bank: np.ndarray, device: str, **params) -> dict:
    return _ivf.build(bank, device, **params)


def _tiles(qids: torch.Tensor, cids: torch.Tensor, K: int, bq: int):
    """Sort pairs by cluster and cut each cluster's pair list into tiles of <= bq queries (all on the GPU)."""
    order = torch.argsort(cids)
    pq = qids[order].contiguous()
    counts = torch.bincount(cids, minlength=K)
    pair_off = torch.cumsum(counts, 0) - counts
    ntile = (counts + bq - 1) // bq
    tile_c = torch.repeat_interleave(torch.arange(K, device=cids.device), ntile)
    first = torch.cumsum(ntile, 0) - ntile
    within = torch.arange(len(tile_c), device=cids.device) - first[tile_c]
    tile_s = pair_off[tile_c] + within * bq
    tile_l = torch.clamp(counts[tile_c] - within * bq, max=bq)
    return pq, tile_c.contiguous(), tile_s.contiguous(), tile_l.contiguous()


def _search(idx, T, q_sq, out_bits, qids, cids, bq, bn, warps, stages):
    if qids.numel() == 0:
        return
    pq, tc, ts, tl_ = _tiles(qids, cids, idx["K"], bq)
    _ivf_kernel[(len(tc),)](
        T, q_sq, idx["members"], idx["m_sq"], idx["offsets"], pq, tc, ts, tl_, out_bits,
        D=T.shape[1], BLOCK_Q=bq, BLOCK_N=bn, num_warps=warps, num_stages=stages,
    )  # fmt: skip


def query(
    index: dict,
    X: np.ndarray,
    device: str,
    nprobe: int = 8,
    mode: str = "approx",
    bq: int = 64,
    bn: int = 64,
    warps: int = 4,
    stages: int = 2,
    cent_chunk: int = 131072,
    **_,
) -> np.ndarray:
    _ivf._no_tf32()
    dev = index["device"]
    K = index["K"]
    P = max(1, min(int(nprobe), K))
    C, c_sq, radii = index["C"], index["c_sq"], index["radii"]
    with torch.no_grad():
        T = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
        Q = T.shape[0]
        q_sq = (T * T).sum(1)
        probe = torch.empty((Q, P), dtype=torch.int64, device=dev)
        for i in range(0, Q, cent_chunk):
            d = torch.addmm(c_sq[None, :], T[i : i + cent_chunk], C.T, alpha=-2.0)
            probe[i : i + cent_chunk] = d.topk(P, dim=1, largest=False).indices
        out = torch.full((Q,), INF_BITS, dtype=torch.int32, device=dev)
        qids = torch.arange(Q, device=dev).repeat_interleave(P)
        _search(index, T, q_sq, out, qids, probe.ravel(), bq, bn, warps, stages)
        if mode == "exact":
            u = out.view(torch.float32)
            for i in range(0, Q, cent_chunk):
                j = min(i + cent_chunk, Q)
                dc = (torch.addmm(c_sq[None, :], T[i:j], C.T, alpha=-2.0) + q_sq[i:j, None]).clamp_min_(0).sqrt_()
                lb = (dc - radii[None, :] - MARGIN).clamp_min_(0).pow_(2)
                cand = lb < u[i:j, None]
                cand.scatter_(1, probe[i:j], False)
                r, cidx = cand.nonzero(as_tuple=True)
                _search(index, T, q_sq, out, r + i, cidx, bq, bn, warps, stages)
        best_sq = out.view(torch.float32)
        miss = ~torch.isfinite(best_sq)  # every probed cluster was empty (e-means can leave dead clusters)
        if bool(miss.any()):
            ids = miss.nonzero(as_tuple=True)[0]
            best_sq[ids] = _ivf._brute_sq(T[ids], q_sq[ids], index["members"], index["m_sq"], _ivf.BLOCK_ELEMS)
        return best_sq.clamp_min(0).sqrt().cpu().numpy()
