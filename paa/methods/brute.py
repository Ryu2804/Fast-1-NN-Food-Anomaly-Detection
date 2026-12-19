"""Brute-force 1-NN baselines (the methods every D&C / greedy method is compared with).

impl (param):
  numpy_loop_axis0  literal reference/main_original.py (norm over axis=0: NOT a kNN, kept for the record)
  numpy_loop        corrected main.py (axis=1), one query at a time, CPU            -> E00b
  torch_loop        the same per-query loop ported to the GPU                       -> E00c
  cpu_batch         chunked ||q||^2 + ||m||^2 - 2 q.m with BLAS, CPU (numpy; mostly single-threaded)
  faiss_flat        faiss IndexFlatL2 exact search, k=1, multi-threaded BLAS, CPU
  gpu_batch         chunked addmm + min on the GPU                                  -> E02
  triton_fused      fused Triton kernel: tiles of BLOCK_Q x BLOCK_N, fp32 IEEE dot
                    (no TF32), running row-min over N tiles, never materialises
                    the Q x N distance block on the GPU

Complexity: time O(Q * N * d) for all impls (batching changes constants, not the order).
Space: O(N * d) for the bank plus O(chunk * N) for the distance block in the batch impls
(cpu_batch, gpu_batch); triton_fused uses only O(N * d) for the bank and O(Q) for the
output, since each program keeps a BLOCK_Q tile in registers and reduces over N on the fly.
Inputs must be centred (paa.data.centre); otherwise the batch identity loses all precision
in float32. triton_fused uses input_precision="ieee" so the dot product keeps full fp32
precision (nn distance^2 ~6e-7 vs norm^2 ~1.3e-4, TF32 would destroy the ranking).
"""

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - triton is installed in this environment
    _HAS_TRITON = False

IMPLS = ("numpy_loop_axis0", "numpy_loop", "torch_loop", "cpu_batch", "faiss_flat", "gpu_batch", "triton_fused")

if _HAS_TRITON:

    @triton.jit
    def _fused_1nn_kernel(
        Q_ptr,
        M_ptr,
        Msq_ptr,
        Out_ptr,
        n_queries,
        n_bank,
        stride_qm,
        stride_qd,
        stride_mn,
        stride_md,
        D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_q = pid * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_mask = offs_q < n_queries
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        q = tl.load(
            Q_ptr + offs_q[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        best = tl.full((BLOCK_Q,), float("inf"), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)
        for start_n in range(0, n_bank, BLOCK_N):
            cols = start_n + offs_n
            n_mask = cols < n_bank
            m = tl.load(
                M_ptr + cols[:, None] * stride_mn + offs_d[None, :] * stride_md,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            msq = tl.load(Msq_ptr + cols, mask=n_mask, other=float("inf"))
            dot = tl.dot(q, tl.trans(m), input_precision="ieee")
            d2 = msq[None, :] - 2.0 * dot
            best = tl.minimum(best, tl.min(d2, axis=1))
        q_sq = tl.sum(q * q, axis=1)
        score = tl.sqrt(tl.maximum(best + q_sq, 0.0))
        tl.store(Out_ptr + offs_q, score, mask=q_mask)


def build(bank: np.ndarray, device: str, impl: str = "gpu_batch", **_) -> dict:
    if impl not in IMPLS:
        raise ValueError(f"impl must be one of {IMPLS}")
    idx = {"impl": impl, "bank": bank}
    if impl in ("torch_loop", "gpu_batch", "triton_fused"):
        M = torch.from_numpy(bank).to(device)
        idx["M"] = M
        idx["M_sq"] = (M * M).sum(1)
    elif impl == "cpu_batch":
        idx["M_sq"] = (bank * bank).sum(1)
    elif impl == "faiss_flat":
        import faiss

        fi = faiss.IndexFlatL2(bank.shape[1])
        fi.add(bank)
        idx["faiss"] = fi
    return idx


def query(
    index: dict,
    X: np.ndarray,
    device: str,
    chunk: int = 1024,
    bq: int = 256,
    bn: int = 128,
    warps: int = 8,
    stages: int = 3,
    **_,
) -> np.ndarray:
    impl = index["impl"]
    if impl == "numpy_loop_axis0":
        m = index["bank"]
        return np.array([np.min(np.linalg.norm(m - x, axis=0)) for x in X], dtype=np.float32)
    if impl == "numpy_loop":
        m = index["bank"]
        return np.array([np.min(np.linalg.norm(m - x, axis=1)) for x in X], dtype=np.float32)
    if impl == "faiss_flat":
        d2, _ = index["faiss"].search(X, 1)
        return np.sqrt(np.maximum(d2[:, 0], 0)).astype(np.float32)
    if impl == "cpu_batch":
        m, m_sq = index["bank"], index["M_sq"]
        out = np.empty(len(X), dtype=np.float32)
        for i in range(0, len(X), chunk):
            q = X[i : i + chunk]
            d = m_sq[None, :] - 2.0 * (q @ m.T)
            out[i : i + chunk] = np.sqrt(np.maximum(d.min(1) + (q * q).sum(1), 0))
        return out
    M, M_sq = index["M"], index["M_sq"]
    with torch.no_grad():
        T = torch.from_numpy(X).to(device)
        if impl == "triton_fused":
            if not _HAS_TRITON:
                raise RuntimeError("triton is not installed")
            T = T.contiguous()
            M = M.contiguous()
            M_sq = M_sq.contiguous()
            out = torch.empty(len(T), device=device, dtype=torch.float32)
            d = T.shape[1]
            block_d = triton.next_power_of_2(d)
            grid = (triton.cdiv(len(T), bq),)
            _fused_1nn_kernel[grid](
                T,
                M,
                M_sq,
                out,
                len(T),
                len(M),
                T.stride(0),
                T.stride(1),
                M.stride(0),
                M.stride(1),
                D=d,
                BLOCK_Q=bq,
                BLOCK_N=bn,
                BLOCK_D=block_d,
                num_warps=warps,
                num_stages=stages,
            )
            return out.cpu().numpy()
        if impl == "torch_loop":
            res = torch.stack([torch.min(torch.linalg.norm(M - T[i], dim=1)) for i in range(len(T))])
            return res.cpu().numpy().astype(np.float32)
        out = torch.empty(len(T), device=device)
        for i in range(0, len(T), chunk):
            q = T[i : i + chunk]
            d = torch.addmm(M_sq[None, :], q, M.T, alpha=-2.0).min(1).values
            out[i : i + chunk] = (d + (q * q).sum(1)).clamp_min_(0).sqrt_()
        return out.cpu().numpy()
