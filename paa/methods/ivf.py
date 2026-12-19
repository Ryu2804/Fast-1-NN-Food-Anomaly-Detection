"""IVF: divide & conquer by k-means partitioning of the memory bank, then greedy probing.

Design
------
BUILD (offline, bank only)
  1. k-means with K centroids on the bank (`trainer="faiss"` = faiss.Kmeans on CPU, `trainer="torch"` = plain
     Lloyd iterations on the GPU, `trainer="emeans"` = e-means, arXiv 2611.09501, see paa/emeans.py, `nepochs`).
     The training set is never subsampled, so runs with different K are comparable.
  2. Hard-assign every bank row to its nearest centroid and store the bank *re-ordered by cluster*
     (contiguous CSR layout: `members[offsets[j]:offsets[j+1]]` are the rows of cluster j). The re-order is what
     makes the query step a dense block product per cluster.
  3. Per cluster, the radius r_j = max_{m in j} ||m - c_j||, computed in float64 and rounded *up* to float32.

QUERY (`mode="approx"`, greedy / D&C)
  1. Scan the K centroids with one matmul (chunked), keep the nprobe nearest per query (greedy probe list).
  2. Group all (query, probed cluster) pairs by cluster with a stable sort, then for each cluster compute the
     dense block ||q||^2 + ||m||^2 - 2 q.m for its queries x its members and take the row min. This is one
     Python loop over the K clusters (never over queries) and a handful of kernels per cluster.
  3. score = sqrt(min over the probed clusters of the exact squared distance).

QUERY (`mode="exact"`, triangle-inequality pruning, exact by construction)
  1. Greedy probe as above -> an upper bound u(q) on the true NN distance.
  2. For every cluster, LB_j(q) = max(0, ||q - c_j|| - r_j) <= ||q - m|| for every member m of j.
     Any cluster with LB_j(q) < u(q) is also searched, in batches, until no candidate is left.
     u only decreases, so the candidate set shrinks and the loop terminates; the result equals brute force.

The distance identity is evaluated in float32 with TF32 disabled (see `_no_tf32`); inputs must already be centred
(`paa.data.centre`), otherwise the identity cancels catastrophically. The lower bound carries a fixed safety margin
MARGIN (1e-6) that covers the float32 error of ||q - c_j||, whose magnitude here is < 1e-7 (squared norms ~3e-5,
NN squared distances ~6e-7).

Complexity (N = bank rows, Q = queries, d = 32, K clusters, P = nprobe)
  build : time O(niter * N * K * d + N log N)      space O(N d + K d)
  query : approx time O(Q K d + Q P (N/K) d)       space O(Q P) for the pairs + O(budget) for a distance block
          exact  time <= approx + O(Q K d) bound evaluations; worst case it degenerates to O(Q N d) (brute force)
          (a triangle-inequality-exact query is never faster than brute force in the worst case, only on average)
"""

from __future__ import annotations

import numpy as np
import torch

TRAINERS = ("faiss", "torch", "emeans")
MODES = ("approx", "exact")

# Safety margin on the triangle-inequality lower bound (see the module docstring for the error analysis).
MARGIN = 1e-6
# Target number of float32 elements in one distance block / one lower-bound matrix (keeps the peak GPU use low).
BLOCK_ELEMS = 32_000_000
PAIR_ELEMS = 8_000_000
# Queries per chunk when scanning all K centroids.
CENT_CHUNK = 32_000_000


def _no_tf32() -> None:
    """The identity ||q||^2 + ||m||^2 - 2 q.m needs full float32 mantissas; TF32 would round the products."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _faiss_kmeans(bank: np.ndarray, K: int, niter: int, seed: int) -> np.ndarray:
    import faiss

    km = faiss.Kmeans(
        bank.shape[1],
        int(K),
        niter=int(niter),
        nredo=1,
        seed=int(seed),
        verbose=False,
        spherical=False,
        min_points_per_centroid=1,
        max_points_per_centroid=10**7,  # never subsample: keeps different K comparable
    )
    km.train(bank)
    return np.ascontiguousarray(km.centroids, dtype=np.float32)


def _lloyd(bank: np.ndarray, K: int, niter: int, seed: int, device: str) -> np.ndarray:
    """Plain Lloyd k-means on the GPU: sample K rows as the init, then niter assign/update passes."""
    N = bank.shape[0]
    gen = torch.Generator().manual_seed(int(seed))
    pick = torch.randperm(N, generator=gen)[:K].numpy()
    C = torch.from_numpy(np.ascontiguousarray(bank[pick])).to(device)
    M = torch.from_numpy(bank).to(device)
    assign = torch.empty(N, dtype=torch.int64, device=device)
    for _ in range(int(niter)):
        c_sq = (C * C).sum(1)
        for i in range(0, N, 16384):
            q = M[i : i + 16384]
            assign[i : i + 16384] = torch.addmm(c_sq[None, :], q, C.T, alpha=-2.0).argmin(1)
        counts = torch.bincount(assign, minlength=K).to(C.dtype)
        sums = torch.zeros_like(C)
        sums.index_add_(0, assign, M)
        new = sums / counts.clamp_min(1)[:, None]
        C = torch.where((counts == 0)[:, None], C, new)  # an empty cluster keeps its previous centroid
    return C.cpu().numpy().astype(np.float32)


def _assign(bank: np.ndarray, cent: np.ndarray, device: str, chunk: int = 16384) -> torch.Tensor:
    """Hard assignment of every bank row to its nearest centroid (argmin of the float32 identity)."""
    M = torch.from_numpy(bank).to(device)
    C = torch.from_numpy(cent).to(device)
    c_sq = (C * C).sum(1)
    out = torch.empty(M.shape[0], dtype=torch.int64, device=device)
    for i in range(0, M.shape[0], chunk):
        q = M[i : i + chunk]
        out[i : i + chunk] = torch.addmm(c_sq[None, :], q, C.T, alpha=-2.0).argmin(1)
    return out


def _radii_up(bank: np.ndarray, cent: np.ndarray, assign: torch.Tensor, device: str) -> torch.Tensor:
    """r_j = max ||m - c_j|| over the members of j, in float64, rounded UP to float32 (a valid upper bound)."""
    K = cent.shape[0]
    C = torch.from_numpy(cent).to(device).double()
    r = torch.zeros(K, dtype=torch.float64, device=device)
    for i in range(0, bank.shape[0], 65536):
        m = torch.from_numpy(bank[i : i + 65536]).to(device).double()
        a = assign[i : i + 65536]
        d = (m - C[a]).pow(2).sum(1)
        r.scatter_reduce_(0, a, d, reduce="amax", include_self=True)
    r32 = r.sqrt().float()
    return torch.nextafter(r32, torch.full_like(r32, float("inf")))


def build(
    bank: np.ndarray,
    device: str,
    K: int = 1024,
    trainer: str = "faiss",
    niter: int = 20,
    seed: int = 0,
    nepochs: int = 3,
    **_,
) -> dict:
    """k-means partition of the bank + contiguous CSR layout + per-cluster radii (timed as BUILD)."""
    if trainer not in TRAINERS:
        raise ValueError(f"trainer must be one of {TRAINERS}")
    _no_tf32()
    bank = np.ascontiguousarray(bank, dtype=np.float32)
    K = int(K)
    if trainer == "faiss":
        cent = _faiss_kmeans(bank, K, niter, seed)
    elif trainer == "emeans":
        from paa.emeans import train

        cent = train(bank, K, "emeans", device, seed=int(seed), nepochs=int(nepochs))
    else:
        cent = _lloyd(bank, K, niter, seed, device)
    if cent.shape[0] != K:
        raise RuntimeError(f"k-means returned {cent.shape[0]} centroids, expected {K}")

    assign = _assign(bank, cent, device)
    radii = _radii_up(bank, cent, assign, device)

    order = torch.argsort(assign, stable=True)
    sizes = torch.bincount(assign, minlength=K)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(sizes, 0)])
    members = np.ascontiguousarray(bank[order.cpu().numpy()])

    C = torch.from_numpy(cent).to(device)
    M = torch.from_numpy(members).to(device)
    return {
        "K": K,
        "d": int(bank.shape[1]),
        "trainer": trainer,
        "niter": int(niter),
        "seed": int(seed),
        "device": device,
        "C": C,
        "c_sq": (C * C).sum(1),
        "members": M,
        "m_sq": (M * M).sum(1),
        "radii": radii,
        "offsets": offsets,
        "offsets_np": offsets.cpu().numpy(),
        "sizes_np": sizes.cpu().numpy(),
    }


def _group_update(
    best: torch.Tensor,
    T: torch.Tensor,
    q_sq: torch.Tensor,
    qids: torch.Tensor,
    clus: torch.Tensor,
    idx: dict,
    budget: int,
) -> None:
    """best[q] = min(best[q], exact squared distance) over the members of `clus[i]` for q = `qids[i]`.

    `qids`/`clus` are flat and a (query, cluster) pair appears at most once, so every scattered write is unique.
    """
    perm = torch.argsort(clus, stable=True)
    clus_s = clus[perm]
    q_s = qids[perm]
    uniq, counts = torch.unique_consecutive(clus_s, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    members, m_sq = idx["members"], idx["m_sq"]
    offsets_np = idx["offsets_np"]
    for c, n, s in zip(uniq.tolist(), counts.tolist(), starts.tolist(), strict=True):
        lo, hi = int(offsets_np[c]), int(offsets_np[c + 1])
        if hi == lo:
            continue
        m = members[lo:hi]
        msq = m_sq[lo:hi]
        step = max(1, budget // (hi - lo))
        for t in range(s, s + n, step):
            qq = q_s[t : t + step]
            block = torch.addmm(msq[None, :], T[qq], m.T, alpha=-2.0)
            best[qq] = torch.minimum(best[qq], block.min(1).values + q_sq[qq])


def _brute_sq(
    T: torch.Tensor, q_sq: torch.Tensor, members: torch.Tensor, m_sq: torch.Tensor, budget: int
) -> torch.Tensor:
    """Exact squared 1-NN distance for a small set of rows (fallback when every probed cluster is empty)."""
    out = torch.empty(T.shape[0], dtype=torch.float32, device=T.device)
    step = max(1, budget // max(members.shape[0], 1))
    for i in range(0, T.shape[0], step):
        q = T[i : i + step]
        d = torch.addmm(m_sq[None, :], q, members.T, alpha=-2.0)
        out[i : i + step] = (d.min(1).values + q_sq[i : i + step]).clamp_min_(0)
    return out


def _greedy_probe(
    idx: dict, T: torch.Tensor, q_sq: torch.Tensor, nprobe: int, budget: int, pair_budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Probe the nprobe nearest centroids per query. Returns (probe (Q, nprobe) int32, best (Q,) squared)."""
    Q, K = T.shape[0], idx["K"]
    C, c_sq = idx["C"], idx["c_sq"]
    probe = torch.empty((Q, nprobe), dtype=torch.int32, device=T.device)
    step = max(1, min(CENT_CHUNK // K, Q))
    for i in range(0, Q, step):
        q = T[i : i + step]
        d = torch.addmm(c_sq[None, :], q, C.T, alpha=-2.0)
        probe[i : i + step] = d.topk(nprobe, dim=1, largest=False).indices.to(torch.int32)

    best = torch.full((Q,), float("inf"), dtype=torch.float32, device=T.device)
    ar = torch.arange(Q, dtype=torch.int64, device=T.device)
    step = max(1, pair_budget // nprobe)
    for i in range(0, Q, step):
        j = min(i + step, Q)
        _group_update(best, T, q_sq, ar[i:j].repeat_interleave(nprobe), probe[i:j].to(torch.int64).ravel(), idx, budget)

    empty = ~torch.isfinite(best)
    if bool(empty.any()):
        ids = empty.nonzero(as_tuple=True)[0]
        best[ids] = _brute_sq(T[ids], q_sq[ids], idx["members"], idx["m_sq"], budget)
    return probe, best


def _approx_sq(
    idx: dict, T: torch.Tensor, q_sq: torch.Tensor, nprobe: int, budget: int, pair_budget: int
) -> torch.Tensor:
    return _greedy_probe(idx, T, q_sq, nprobe, budget, pair_budget)[1]


def _exact_sq(
    idx: dict, T: torch.Tensor, q_sq: torch.Tensor, nprobe: int, budget: int, pair_budget: int, lb_budget: int
) -> torch.Tensor:
    """Greedy probe, then search every cluster whose triangle-inequality lower bound beats the bound so far."""
    Q, K = T.shape[0], idx["K"]
    probe, best = _greedy_probe(idx, T, q_sq, nprobe, budget, pair_budget)
    C, c_sq, radii = idx["C"], idx["c_sq"], idx["radii"]
    step = max(1, min(lb_budget // K, Q))
    for i in range(0, Q, step):
        j = min(i + step, Q)
        dc = torch.addmm(c_sq[None, :], T[i:j], C.T, alpha=-2.0).clamp_min_(0).sqrt_()
        lb_sq = (dc - radii[None, :] - MARGIN).clamp_min_(0).pow_(2)
        searched = torch.zeros(lb_sq.shape, dtype=torch.bool, device=T.device)
        searched.scatter_(1, probe[i:j].to(torch.int64), True)
        while True:
            cand = lb_sq < best[i:j].unsqueeze(1)
            cand &= ~searched
            nz = cand.nonzero()
            if nz.shape[0] == 0:
                break
            rows, cols = nz[:, 0], nz[:, 1]
            searched[rows, cols] = True
            _group_update(best, T, q_sq, rows + i, cols, idx, budget)
    return best


def query(
    index: dict,
    X: np.ndarray,
    device: str,
    nprobe: int = 8,
    mode: str = "approx",
    budget: int = BLOCK_ELEMS,
    pair_budget: int = PAIR_ELEMS,
    lb_budget: int = BLOCK_ELEMS,
    **_,
) -> np.ndarray:
    """Anomaly score = distance to the nearest bank row. `mode="approx"` probes nprobe clusters greedily,
    `mode="exact"` additionally searches every cluster that the triangle inequality cannot rule out."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    _no_tf32()
    dev = index["device"]
    T = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
    nprobe = max(1, min(int(nprobe), index["K"]))
    with torch.no_grad():
        q_sq = (T * T).sum(1)
        if mode == "exact":
            best = _exact_sq(index, T, q_sq, nprobe, budget, pair_budget, lb_budget)
        else:
            best = _approx_sq(index, T, q_sq, nprobe, budget, pair_budget)
    return best.clamp_min_(0).sqrt_().cpu().numpy().astype(np.float32)
