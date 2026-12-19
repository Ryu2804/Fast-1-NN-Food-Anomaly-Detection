"""Analisis tambahan untuk laporan (report/laporan.typ).

Definisi fungsi diambil langsung dari sel notebook pengumpulan, sehingga kode yang dianalisis identik dengan kode
yang dikumpulkan. Keluaran: outputs/cache/report_analysis.json dan outputs/cache/report_arrays.npz.
Jalankan dari root: python scripts/report_analysis.py, lalu python scripts/report_analysis.py extra
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import nbformat
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
nb = nbformat.read(ROOT / "report/PAA_Tugas1.ipynb", 4)
src = [c.source for c in nb.cells if c.cell_type == "code"]


def cell(marker):
    hit = [s for s in src if marker in s]
    assert hit, marker
    return hit[0]


# Triton membaca sumber fungsi dari berkas, sehingga definisi ditulis dahulu ke outputs/cache/notebook_defs.py.
defs = "\n\n\n".join(
    [
        cell("import triton.language").replace(
            "from IPython.display import Markdown, display\n", "\n\ndef display(*_args, **_kwargs):\n    pass\n\n\n"
        ),
        cell("CANDIDATES ="),
        cell("def evaluate("),
        cell("def timed("),
        cell("def centre(").split("# Jarak float64 langsung")[0],
        cell("def _bruteforce_1nn_kernel").split("_bt = brute_triton_build")[0],
        cell("def emeans("),
        cell("def ivf_build(").split("_idx, t_build_256")[0],
        cell("def _ivf_kernel("),
    ]
)
DEFS = ROOT / "outputs/cache/notebook_defs.py"
DEFS.parent.mkdir(parents=True, exist_ok=True)
DEFS.write_text(defs)
sys.path.insert(0, str(DEFS.parent))

from notebook_defs import (  # noqa: E402
    DEVICE,
    INF_BITS,
    LB_MARGIN,
    D,
    H,
    N,
    Q,
    W,
    _ivf_kernel,
    _tiles,
    bank_c,
    bank_raw,
    brute_triton_build,
    brute_triton_query,
    evaluate,
    ivf_build,
    ivf_query,
    labels,
    nn_identity_torch,
    recall_at_1,
    test_c,
    test_raw,
    timed,
)

# [E] mode "extra": memori puncak GPU dan varian skor (jarak terstandardisasi, satu centroid global)
if "extra" in sys.argv:
    JS = ROOT / "outputs/cache/report_analysis.json"
    OUT = json.loads(JS.read_text())
    mem = {}

    def peak(name, build, fn):
        torch.cuda.empty_cache()
        h = build()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        fn(h)
        mem[name] = torch.cuda.max_memory_allocated() / 2**20
        del h

    peak("batch", lambda: None, lambda h: nn_identity_torch(bank_c, test_c))
    peak("triton", lambda: brute_triton_build(bank_c), lambda h: brute_triton_query(h, test_c))
    peak("ivf_p4", lambda: ivf_build(bank_c, 256), lambda h: ivf_query(h, test_c, 4))
    peak("ivf_exact", lambda: ivf_build(bank_c, 256), lambda h: ivf_query(h, test_c, 4, True))
    OUT["mem_mib"] = mem
    sd = bank_c.std(0)
    OUT["variants"] = {
        "diag_mahalanobis": evaluate(nn_identity_torch(bank_c / sd, test_c / sd))[0],
        "one_centroid": evaluate(np.linalg.norm(test_c, axis=1))[0],
    }
    JS.write_text(json.dumps(OUT, indent=1))
    print(json.dumps({"mem": mem, "variants": OUT["variants"]}, indent=1))
    sys.exit()

OUT = {}
ref = nn_identity_torch(bank_c, test_c)
ref_m, ref_mask = evaluate(ref)
OUT["ref"] = ref_m

# [A] stabilitas waktu: 10 pengulangan
bt = brute_triton_build(bank_c)
ix = ivf_build(bank_c, 256)
_, _, t_bf = timed(lambda: brute_triton_query(bt, test_c), 10, lambda: brute_triton_query(bt, test_c[:50000]))
best, _, t_iv = timed(lambda: ivf_query(ix, test_c, 4), 10, lambda: ivf_query(ix, test_c[:50000], 4))
_, _, t_bd = timed(lambda: ivf_build(bank_c, 256), 10, lambda: ivf_build(bank_c, 256))
OUT["repeat"] = {"bf": t_bf, "ivf": t_iv, "build": t_bd}

# [B] sensitivitas K termasuk K < 256, dan cacah jarak aktual
T = torch.from_numpy(test_c).to(DEVICE)
q_sq = (T * T).sum(1)
rows = []
for K in (32, 64, 128, 256, 512, 1024, 4096):
    ik, tb, _ = timed(lambda: ivf_build(bank_c, K), 3, lambda: ivf_build(bank_c, K))
    sz = torch.from_numpy(ik["sizes"]).to(DEVICE)
    for P in (1, 2, 4, 8, 16):
        s, tq, _ = timed(lambda: ivf_query(ik, test_c, P), 3, lambda: ivf_query(ik, test_c[:50000], P))
        pr = torch.cat(
            [
                torch.addmm(ik["c_sq"][None], T[i : i + 65536], ik["C"].T, alpha=-2.0).topk(P, 1, largest=False).indices
                for i in range(0, Q, 65536)
            ]
        )
        scanned = float(sz[pr].sum(1).double().mean())
        m = evaluate(s)[0]
        rows.append(
            {
                "K": K,
                "P": P,
                "build": tb,
                "query": tq,
                "recall": recall_at_1(s, ref),
                "scanned": scanned,
                "dist_per_q": scanned + K,
                **m,
            }
        )
        print(rows[-1], flush=True)
    r = ik["radii"]
    n_extra = scan_extra = 0.0
    u = torch.from_numpy(ivf_query(ik, test_c, 4)).to(DEVICE)
    pr = torch.cat(
        [
            torch.addmm(ik["c_sq"][None], T[i : i + 16384], ik["C"].T, alpha=-2.0).topk(4, 1, largest=False).indices
            for i in range(0, Q, 16384)
        ]
    )
    for i in range(0, Q, 16384):
        dc = (
            (torch.addmm(ik["c_sq"][None], T[i : i + 16384], ik["C"].T, alpha=-2.0) + q_sq[i : i + 16384, None])
            .clamp_min_(0)
            .sqrt_()
        )
        cand = (dc - r[None] - LB_MARGIN).clamp_min_(0) < u[i : i + 16384, None]
        cand.scatter_(1, pr[i : i + 16384], False)
        n_extra += float(cand.sum())
        scan_extra += float((cand.double() @ sz.double()).sum())
    OUT.setdefault("exact_mode", {})[K] = {"extra_clusters": n_extra / Q, "extra_scanned": scan_extra / Q}
    OUT.setdefault("sizes", {})[K] = {
        "min": int(ik["sizes"].min()),
        "med": float(np.median(ik["sizes"])),
        "max": int(ik["sizes"].max()),
        "empty": int((ik["sizes"] == 0).sum()),
        "radius_med": float(r.median()),
        "radius_max": float(r.max()),
    }
OUT["sweep"] = rows


# [C] rincian waktu per fase, sinkronisasi di antara fase, median dari 5
def phases(ix, P):
    t = [time.perf_counter()]

    def tick():
        torch.cuda.synchronize()
        t.append(time.perf_counter())

    K = ix["K"]
    X = torch.from_numpy(np.ascontiguousarray(test_c)).to(DEVICE)
    qs = (X * X).sum(1)
    tick()
    pr = torch.cat(
        [
            torch.addmm(ix["c_sq"][None], X[i : i + 131072], ix["C"].T, alpha=-2.0)
            .topk(P, dim=1, largest=False)
            .indices
            for i in range(0, Q, 131072)
        ]
    )
    tick()
    out = torch.full((Q,), INF_BITS, dtype=torch.int32, device=DEVICE)
    pq, tc, ts, tl_ = _tiles(torch.arange(Q, device=DEVICE).repeat_interleave(P), pr.ravel(), K, 64)
    tick()
    _ivf_kernel[(len(tc),)](
        X,
        qs,
        ix["members"],
        ix["m_sq"],
        ix["offsets"],
        pq,
        tc,
        ts,
        tl_,
        out,
        D=D,
        BLOCK_Q=64,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )
    tick()
    out.view(torch.float32).clamp_min(0).sqrt().cpu().numpy()
    tick()
    return np.diff(t), len(tc)


OUT["phases"] = {}
for K in (256, 1024, 4096):
    ik = ivf_build(bank_c, K)
    for P in (1, 4, 16):
        phases(ik, P)
        runs = [phases(ik, P) for _ in range(5)]
        OUT["phases"][f"{K}_{P}"] = {"t": np.median([r[0] for r in runs], 0).tolist(), "tiles": runs[0][1]}

# [D] analisis kesalahan konfigurasi terpilih
hit = np.abs(best - ref) <= 1e-3 * ref + 1e-7
m, mask = evaluate(best)
rel = (best[~hit] - ref[~hit]) / ref[~hit]
lab = labels.astype(bool)
diff = (mask != ref_mask).ravel()


def conf(mk):
    p = mk.ravel().astype(bool)
    return {
        "tp": int((p & lab).sum()),
        "fp": int((p & ~lab).sum()),
        "fn": int((~p & lab).sum()),
        "tn": int((~p & ~lab).sum()),
    }


def thr(s, mk):
    return float(s[mk.ravel() == 1].min())


b64 = bank_raw.astype(np.float64)
S2, S1, t64 = (b64 * b64).sum(0), b64.sum(0), test_raw.astype(np.float64)
lit = np.sqrt(np.maximum(S2[None] - 2 * t64 * S1[None] + N * t64 * t64, 0)).min(1).astype(np.float32)
lit_m, lit_mask = evaluate(lit)
OUT["errors"] = {
    "best": m,
    "lit": lit_m,
    "recall": float(hit.mean()),
    "recall_normal": float(hit[~lab].mean()),
    "recall_anom": float(hit[lab].mean()),
    "n_miss": int((~hit).sum()),
    "rel_excess_p50": float(np.median(rel)),
    "rel_excess_p95": float(np.quantile(rel, 0.95)),
    "rel_excess_max": float(rel.max()),
    "pearson": float(np.corrcoef(best, ref)[0, 1]),
    "mask_diff": int(diff.sum()),
    "mask_diff_anom": int((diff & lab).sum()),
    "conf_ref": conf(ref_mask),
    "conf_best": conf(mask),
    "conf_lit": conf(lit_mask),
    "thr_ref": thr(ref, ref_mask),
    "thr_best": thr(best, mask),
    "q_normal": np.quantile(ref[~lab], [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    "q_anom": np.quantile(ref[lab], [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
}
np.savez_compressed(
    ROOT / "outputs/cache/report_arrays.npz",
    ref=ref,
    best=best,
    lit=lit,
    ref_mask=ref_mask,
    best_mask=mask,
    lit_mask=lit_mask,
    labels=labels.reshape(H, W),
)
(ROOT / "outputs/cache/report_analysis.json").write_text(json.dumps(OUT, indent=1))
print(json.dumps({k: v for k, v in OUT.items() if k != "sweep"}, indent=1))
