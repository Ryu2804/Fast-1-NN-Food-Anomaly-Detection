"""Membuat semua gambar data dan report/data/results.json untuk report/laporan.typ.

Sumber angka: keluaran notebook pengumpulan yang sudah dieksekusi dan outputs/cache/report_analysis.json
(scripts/report_analysis.py). Jalankan dari root: python scripts/make_figures.py
"""

import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/figures"
for f in (ROOT / "report/fonts").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update(
    {
        "font.family": "TeX Gyre Termes",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linewidth": 0.4,
        "grid.color": "#d0d0d0",
        "legend.frameon": False,
        "svg.fonttype": "path",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC3311", "#7B4B94", "#6b6b6b"


def idn(v, _=None):
    """Format angka Indonesia: koma desimal, titik ribuan."""
    t = f"{v:,.10f}".rstrip("0").rstrip(".") if v < 1000 else f"{v:,.0f}"
    return t.replace(",", "#").replace(".", ",").replace("#", ".")


def tables(i):
    for o in nb.cells[i].outputs:
        h = o.get("data", {}).get("text/html")
        if h:
            h = re.sub(r"<style.*?</style>", "", h, flags=re.S)
            rows = [
                [
                    html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                    for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)
                ]
                for r in re.findall(r"<tr.*?</tr>", h, re.S)
            ]
            return [dict(zip(rows[0][1:], r[1:])) for r in rows[1:]]


nb = nbformat.read(ROOT / "report/PAA_Tugas1.ipynb", 4)
A = json.loads((ROOT / "outputs/cache/report_analysis.json").read_text())
Z = np.load(ROOT / "outputs/cache/report_arrays.npz")
num = lambda s: float(s.replace(",", "").rstrip("x"))  # noqa: E731

# ---------- hasil gabungan ----------
sweep = [
    {
        "K": int(r["K"]),
        "P": r["nprobe"],
        "build": num(r["build (s)"]),
        "query": num(r["query (s)"]),
        "recall": num(r["recall@1"]),
        "roc": num(r["ROC-AUC"]),
        "pr": num(r["PR-AUC"]),
        "f1": num(r["F1@TNR95"]),
        "acc": num(r["Acc@TNR95"]),
        "x_tri": num(r["lebih cepat dari Triton brute force"]),
    }
    for r in tables(50)
]
have = {(r["K"], r["P"]) for r in sweep}
scan = {(r["K"], str(r["P"])): r["scanned"] for r in A["sweep"]}
for r in A["sweep"]:
    if (r["K"], str(r["P"])) not in have:  # K = 32, 64, 128, 512 hanya ada di analisis tambahan
        sweep.append(
            {
                "K": r["K"],
                "P": str(r["P"]),
                "build": r["build"],
                "query": r["query"],
                "recall": r["recall"],
                "roc": r["ROC-AUC"],
                "pr": r["PR-AUC"],
                "f1": r["F1@TNR95"],
                "acc": r["Acc@TNR95"],
            }
        )
for r in sweep:
    r["scanned"] = (
        scan[(r["K"], "4")] + A["exact_mode"][str(r["K"])]["extra_scanned"]
        if r["P"] == "exact"
        else scan[(r["K"], r["P"])]
    )
sweep.sort(key=lambda r: (r["K"], 99 if r["P"] == "exact" else int(r["P"])))
base = [
    {
        "name": r["metode"],
        "group": r["kelompok"],
        "build": num(r["build (s)"]),
        "query": num(r["query (s)"]),
        "est": r["estimasi"] == "True",
        "x_main": num(r["lebih cepat dari main.py GPU"]),
        "x_tri": num(r["lebih cepat dari Triton brute force"]),
    }
    for r in tables(62)
]
sn = [{k: num(v) for k, v in r.items()} for r in tables(57)]
sq = [{k: num(v) for k, v in r.items()} for r in tables(59)]
slope = lambda x, y: float(np.polyfit(np.log(x), np.log(y), 1)[0])  # noqa: E731
Nn, bf, i1, i2 = ([r[c] for r in sn] for c in sn[0] if c != "K (cluster tetap)")
Qq, qb, qi = ([r[c] for r in sq] for c in sq[0])
ph = A["phases"]
alpha = (ph["1024_4"]["t"][1] - ph["256_4"]["t"][1]) / (900000 * 768)
beta = ph["256_4"]["t"][3] / (900000 * scan[(256, "4")])
bias = scan[(256, "4")] / (4 * 337500 / 256)
model = {
    "alpha": alpha,
    "beta": beta,
    "bias": bias,
    "Kopt": float(np.sqrt(beta * bias * 4 * 337500 / alpha)),
    "t0": sum(ph["256_4"]["t"]) - 900000 * (alpha * 256 + beta * scan[(256, "4")]),
}
rep = {
    k: {"med": float(np.median(v)), "min": min(v), "max": max(v), "sd": float(np.std(v, ddof=1))}
    for k, v in A["repeat"].items()
}
RES = {
    "sweep": sweep,
    "base": base,
    "scale_n": sn,
    "scale_q": sq,
    "phases": ph,
    "errors": A["errors"],
    "sizes": A["sizes"],
    "exact_mode": A["exact_mode"],
    "mem": A["mem_mib"],
    "variants": A["variants"],
    "model": model,
    "repeat": rep,
    "slopes": {
        "bf_n": slope(Nn, bf),
        "ivf_n": slope(Nn, i1),
        "ivfk_n": slope(Nn, i2),
        "bf_q": slope(Qq, qb),
        "ivf_q": slope(Qq, qi),
        "ivf_n_last": slope(Nn[-2:], i1[-2:]),
        "bf_n_last": slope(Nn[-2:], bf[-2:]),
    },
}
(ROOT / "report/data/results.json").write_text(json.dumps(RES, indent=1))


def save(fig, name):
    fig.savefig(FIG / name, dpi=300)
    plt.close(fig)


# ---------- Gambar: skalabilitas ----------
S = RES["slopes"]
f2 = lambda v: f"{v:.2f}".replace(".", ",")  # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.9))
ax[0].loglog(Nn, bf, "s-", c=BLUE, ms=4, label=f"Brute force terfusi ({f2(S['bf_n'])})")
ax[0].loglog(Nn, i1, "o-", c=ORANGE, ms=4, label=f"IVF, K = 256 ({f2(S['ivf_n'])})")
ax[0].loglog(Nn, i2, "^--", c=GREEN, ms=4, label=f"IVF, K sebanding N ({f2(S['ivfk_n'])})")
ax[0].set(xlabel="Ukuran memory bank N\n(a)", ylabel="Waktu query (s)", ylim=(0.07, 14))
ax[0].set_xticks(Nn, [idn(n) for n in Nn], rotation=25)
ax[1].loglog(Qq, qb, "s-", c=BLUE, ms=4, label=f"Brute force terfusi ({f2(S['bf_q'])})")
ax[1].loglog(Qq, qi, "o-", c=ORANGE, ms=4, label=f"IVF, K = 256 ({f2(S['ivf_q'])})")
ax[1].set(xlabel="Jumlah query Q\n(b)", ylim=(0.01, 14))
ax[1].set_xticks(Qq, [idn(n) for n in Qq], rotation=25)
for a in ax:
    a.xaxis.set_minor_formatter(NullFormatter())
    a.minorticks_off()
    a.yaxis.set_major_formatter(FuncFormatter(idn))
    a.grid()
    a.legend(loc="upper left", title="Metode (kemiringan)", title_fontsize=8, fontsize=7.5)
fig.tight_layout(w_pad=2)
save(fig, "skala.svg")

# ---------- Gambar: mask ----------
fig, ax = plt.subplots(1, 4, figsize=(6.6, 2.1))
for a, k, t in zip(
    ax,
    ("labels", "lit_mask", "ref_mask", "best_mask"),
    ("(a) Label acuan", "(b) main.py asli", "(c) 1-NN eksak", "(d) IVF terpilih"),
):
    a.imshow(Z[k], cmap="gray_r", vmin=0, vmax=1, interpolation="antialiased")
    a.set(xticks=[], yticks=[])
    for sp in a.spines.values():
        sp.set_visible(True)
    a.set_xlabel(t)
fig.tight_layout(w_pad=0.6)
save(fig, "mask.png")
