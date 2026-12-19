"""k-means trainers for the IVF partition (the "divide" step of divide & conquer).

lloyd(X, k)   classic Lloyd iterations on the GPU.
emeans(X, k)  e-means (Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)", arXiv 2611.09501):
              mini-batch k-means with per-cluster EMA sums/counts (N_j, S_j), cosine-decayed step
              alpha(t) = alpha0 * (eps + (1-eps) * (1 + cos(pi t / M)) / 2), eps = 0.1, batch size and alpha0 from the
              paper's scaling laws (Eq. 6-7, Table 2), cost-based dead-cluster revival every F = 5 batches by splitting
              a donor along its Oja long axis, and a closing exact mean over the last-epoch assignments.
              This is our own re-implementation from the paper text (faiss.contrib.e_means needs faiss >= 1.16; we have
              1.12). Revival details in the paper's Appendix J were only partly available; see notes in _revive.

Complexity (n points, k centroids, d dims, T epochs / iterations):
  lloyd  time O(T n k d), space O(n d + k d + chunk k)
  emeans time O(T n k d) for assignments, but T ~ 3-5 instead of ~25 for Lloyd; space O(k d + B k)
"""

import math

import numpy as np
import torch


def _assign(X: torch.Tensor, C: torch.Tensor, chunk: int = 65536, second: bool = False):
    """Nearest (and optionally second-nearest) centroid per row. Returns (idx, d1[, d2]) with squared distances."""
    c_sq = (C * C).sum(1)
    idx, d1s, d2s = [], [], []
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk]
        d = torch.addmm(c_sq[None, :], x, C.T, alpha=-2.0) + (x * x).sum(1, keepdim=True)
        if second:
            v, j = d.topk(2, dim=1, largest=False)
            idx.append(j[:, 0])
            d1s.append(v[:, 0].clamp_min(0))
            d2s.append(v[:, 1].clamp_min(0))
        else:
            v, j = d.min(1)
            idx.append(j)
            d1s.append(v.clamp_min(0))
    if second:
        return torch.cat(idx), torch.cat(d1s), torch.cat(d2s)
    return torch.cat(idx), torch.cat(d1s)


def mse(X: torch.Tensor, C: torch.Tensor) -> float:
    """k-means objective: mean squared distance to the nearest centroid."""
    return float(_assign(X, C)[1].double().mean())


def _means(X: torch.Tensor, a: torch.Tensor, C_old: torch.Tensor) -> torch.Tensor:
    k, d = C_old.shape
    S = torch.zeros(k, d, device=X.device, dtype=torch.float64).index_add_(0, a, X.double())
    N = torch.bincount(a, minlength=k).double()
    C = S / N.clamp_min(1)[:, None]
    empty = N == 0
    C[empty] = C_old[empty].double()
    return C.float()


def lloyd(X: torch.Tensor, k: int, niter: int = 25, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(niter):
        a, _ = _assign(X, C)
        C = _means(X, a, C)
    return C


def scaling_law(n: int, k: int, T: float) -> tuple[int, float]:
    """Paper Eq. 6-7 / Table 2: batch size (rounded to a power of two, capped at n) and peak step alpha0."""
    b = 0.035 * k**0.13 * n**0.88 * T**0.81
    if n > 2_000_000:
        b /= 8
    B = int(min(2 ** round(math.log2(max(b, 1))), n))
    alpha0 = min(0.824 * k**-0.46 * B**0.90 * n**-0.45 * T**-0.11, 1.0)
    return B, alpha0


def emeans(
    X: torch.Tensor,
    k: int,
    nepochs: int = 5,
    seed: int = 0,
    batch_size: int | None = None,
    alpha0: float | None = None,
    revive: bool = True,
    tau: float = 0.3,
    every: int = 5,
    eps: float = 0.1,
) -> torch.Tensor:
    n, d = X.shape
    dev = X.device
    B, a0 = scaling_law(n, k, nepochs)
    B = batch_size or B
    a0 = alpha0 or a0
    g = torch.Generator(device="cpu").manual_seed(seed)
    C0 = X[torch.randperm(n, generator=g)[:k].to(dev)].double()
    N = torch.full((k,), 1e-10, device=dev, dtype=torch.float64)  # float64: N_j of empty clusters decays as gamma^t
    S = N[:, None] * C0
    R = torch.zeros(k, device=dev, dtype=torch.float64)  # EMA removal cost per cluster
    U = torch.randn(k, d, generator=g, dtype=torch.float64).to(dev) * 1e-8  # Oja long-axis accumulator
    steps_per_epoch = math.ceil(n / B)
    M = nepochs * steps_per_epoch
    t = 0
    last_assign = torch.empty(n, dtype=torch.long, device=dev)
    for ep in range(nepochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for s in range(steps_per_epoch):
            bi = perm[s * B : (s + 1) * B]
            x = X[bi]
            alpha = a0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M)))
            gamma = 1 - alpha
            C = (S / N[:, None]).float()
            a, d1, d2 = _assign(x, C, second=True)
            xd = x.double()
            n_j = torch.bincount(a, minlength=k).double()
            s_j = torch.zeros(k, d, device=dev, dtype=torch.float64).index_add_(0, a, xd)
            N = gamma * N + alpha * n_j
            S = gamma * S + alpha * s_j
            if revive:
                cost = torch.zeros(k, device=dev, dtype=torch.float64).index_add_(0, a, (d2 - d1).double())
                R = gamma * R + alpha * cost
                y = xd - C[a].double()
                u = U / U.norm(dim=1, keepdim=True).clamp_min(1e-30)
                proj = (u[a] * y).sum(1, keepdim=True)
                U = gamma * U + alpha * torch.zeros_like(U).index_add_(0, a, proj * y)
            t += 1
            if ep == nepochs - 1:
                last_assign[bi] = a
            if revive and t % every == 0 and ep < nepochs - 1:  # no revival in the closing epoch
                S, N, R, U = _revive(S, N, R, U, tau)
    C = (S / N[:, None]).float()
    return _means(X, last_assign, C)  # closing exact mean over last-epoch assignments


def _revive(S, N, R, U, tau):
    """Cost-based revival (paper Appendix J, partly reconstructed).

    Candidates: clusters whose removal cost R_i is 0 or < tau * median(R). Donors: the other clusters by decreasing
    long-axis energy ||U_j||. Pair the cheapest candidate with the strongest donor while (2/pi)||U_j|| > R_i and split
    the donor along u_j: c_i = c_j + s u_j, c_j = c_j - s u_j, s = sqrt(2 ||U_j|| / (pi N_j)). Mass is shared equally.
    Our reconstruction choices (not stated in the text we had): halve N between the pair, reset R_i to R_j / 2 and
    U_i to U_j.
    """
    med = R.median()
    cand_mask = (R == 0) | (R < tau * med)
    if not cand_mask.any():
        return S, N, R, U
    cand = torch.nonzero(cand_mask).squeeze(1)
    cand = cand[R[cand].argsort()]
    donors = torch.nonzero(~cand_mask).squeeze(1)
    un = U.norm(dim=1)
    donors = donors[un[donors].argsort(descending=True)]
    m = min(len(cand), len(donors))
    ci, dj = cand[:m], donors[:m]
    ok = (2 / math.pi) * un[dj] > R[ci]
    stop = int(ok.long().cumprod(0).sum())  # stop at the first failing pair
    if stop == 0:
        return S, N, R, U
    ci, dj = ci[:stop], dj[:stop]
    C = S / N[:, None]
    u = U[dj] / un[dj, None].clamp_min(1e-30)
    s = torch.sqrt(2 * un[dj] / (math.pi * N[dj].clamp_min(1e-30)))[:, None]
    cj = C[dj]
    half = N[dj] / 2
    N[ci], N[dj] = half, half
    S[ci] = half[:, None] * (cj + s * u)
    S[dj] = half[:, None] * (cj - s * u)
    R[ci] = R[dj] / 2
    R[dj] = R[dj] / 2
    U[ci] = U[dj]
    return S, N, R, U


def train(bank: np.ndarray, k: int, trainer: str, device: str, seed: int = 0, niter: int = 25, nepochs: int = 5):
    """Return (k, d) float32 numpy centroids. trainer in {lloyd, emeans, faiss}."""
    if trainer == "faiss":
        import faiss

        km = faiss.Kmeans(bank.shape[1], k, niter=niter, seed=seed, verbose=False)
        km.train(bank)
        return km.centroids.astype(np.float32)
    X = torch.from_numpy(bank).to(device)
    with torch.no_grad():
        C = lloyd(X, k, niter=niter, seed=seed) if trainer == "lloyd" else emeans(X, k, nepochs=nepochs, seed=seed)
    return C.cpu().numpy()
