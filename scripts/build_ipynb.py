"""Generate the self-contained submission notebook report/PAA_Tugas1.ipynb.

python scripts/build_ipynb.py report/PAA_Tugas1.ipynb
The notebook has no dependency on paa/ or run.py: every algorithm is defined inline so it can be graded alone.
"""

import sys

import nbformat as nbf

cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ----------------------------------------------------------------------------------------------------------------------
md(r"""
<div align="center">
  <img src="https://www.its.ac.id/wp-content/uploads/2020/06/Lambang-ITS.png" width="150"/>

  <h3>Perancangan dan Analisis Algoritma - Tugas 1</h3>

  <h2>
    Deteksi Anomali AgriFood yang Cepat:<br>
    k-NN dengan Divide and Conquer dan Greedy
  </h2>

  <p><strong>Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember</strong></p>
</div>

---

### **Kelompok**

- **Benedictus Ryu Gunawan**
- **Jonathan Joyo Wibowo**

---

### **Deskripsi Singkat**

Setiap piksel citra uji berukuran 1000 × 900 direpresentasikan oleh vektor fitur 32 dimensi. Skor anomali sebuah piksel adalah jarak Euclidean ke tetangga terdekat (1-NN) di *memory bank* yang berisi 337.500 fitur normal. Baseline `main.py` membandingkan setiap piksel dengan seluruh memory bank satu per satu, sehingga untuk 900.000 piksel dibutuhkan sekitar $3 \times 10^{11}$ perhitungan jarak.

---

### **Tujuan**

Mempercepat pencarian 1-NN dengan paradigma **divide and conquer** (memory bank dipartisi menjadi cluster dengan e-means) dan **greedy** (setiap piksel hanya diperiksa terhadap cluster dengan centroid terdekat). Solusi dibandingkan dengan baseline pada perangkat keras yang sama, dari sisi **waktu** dan **performa**: ROC-AUC, PR-AUC, serta F1 dan akurasi pada TNR 95%. Notebook ini juga memuat analisis empiris algoritma: pengukuran waktu terhadap ukuran memory bank $N$ dan jumlah query $Q$.

---

Sumber: Tugas 1 Perancangan dan Analisis Algoritma (`docs/Tugas 1.docx`), Departemen Teknik Informatika ITS, 2026.
""")

md(r"""
### **Daftar Isi**

1. Import
2. Load Data
3. Protokol Evaluasi
4. EDA
5. Baseline: k-NN Brute Force
6. Approach 1: Partisi Memory Bank dengan e-means (*Divide*)
7. Approach 2: Pencarian IVF dengan Kernel Triton Terfusi (*Greedy + Conquer*)
8. Analisis Empiris Algoritma
9. Ringkasan Hasil dan Kesimpulan
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Import

Jalankan notebook dari folder yang berisi `our_AgriFood_memory_bank.npy`, `our_AgriFoodall_features.npy`, dan `AgriFood_labels.npy`. Notebook juga mencari ketiga berkas tersebut di `data/` dan `../data/`. Lingkungan yang digunakan adalah Python 3.13 dengan `numpy==2.5.0`, `pandas==3.0.3`, `torch==2.12.1+cu130`, `triton==3.7.1`, `scikit-learn==1.9.0`, dan `matplotlib==3.11.1`, pada laptop dengan GPU NVIDIA GeForce RTX 4060 Laptop (8 GB) dan 20 thread CPU. GPU CUDA dibutuhkan karena solusi dan baseline pembandingnya sama-sama berjalan di GPU.

```bash
python -m pip install numpy==2.5.0 pandas==3.0.3 torch==2.12.1 triton==3.7.1 scikit-learn==1.9.0 matplotlib==3.11.1 ipykernel
```
""")

code(r"""
import math
import platform
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import triton
import triton.language as tl
from IPython.display import Markdown, display
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

SEED = 0
H, W = 1000, 900
DEVICE = "cuda"
assert torch.cuda.is_available(), "Notebook ini membutuhkan GPU CUDA."

# Identitas jarak membutuhkan mantissa float32 penuh; TF32 akan membulatkan hasil kali (lihat EDA [2]).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

print("Python", platform.python_version(), "| numpy", np.__version__, "| torch", torch.__version__,
      "| triton", triton.__version__)
print("GPU:", torch.cuda.get_device_name(0))
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Load Data
""")

code(r"""
CANDIDATES = [Path("."), Path("data"), Path("../data")]
DATA_DIR = next(p for p in CANDIDATES if (p / "our_AgriFood_memory_bank.npy").exists())

bank_raw = np.load(DATA_DIR / "our_AgriFood_memory_bank.npy")   # (337500, 32) fitur normal
test_raw = np.load(DATA_DIR / "our_AgriFoodall_features.npy")   # (900000, 32) fitur per piksel
labels = np.load(DATA_DIR / "AgriFood_labels.npy").ravel().astype(np.int64)  # hanya untuk evaluasi

N, D = bank_raw.shape
Q = test_raw.shape[0]
display(pd.DataFrame([
    {"berkas": "our_AgriFood_memory_bank.npy", "isi": "fitur train (dianggap normal)", "shape": bank_raw.shape, "dtype": bank_raw.dtype},
    {"berkas": "our_AgriFoodall_features.npy", "isi": "fitur test, satu per piksel", "shape": test_raw.shape, "dtype": test_raw.dtype},
    {"berkas": "AgriFood_labels.npy", "isi": "label test (1 = anomali)", "shape": (H, W), "dtype": "uint8"},
]))
""")

md(r"""
Memory bank berisi 337.500 vektor fitur normal tanpa label. Data test berisi 900.000 vektor, satu untuk setiap piksel citra 1000 × 900 dengan urutan baris (`indeks = baris * 900 + kolom`). Label hanya dipakai di fungsi evaluasi, tidak pernah oleh algoritma pencarian.
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Protokol Evaluasi

## [1] Metrik performa

Definisi metrik sama persis dengan `main.py`:

- **ROC-AUC** dan **PR-AUC** (`auc(recall, precision)`) dari skor anomali kontinu.
- **F1** dan **akurasi** pada titik operasi TNR = 95%, yaitu threshold terbesar dengan FPR ≤ 5% pada kurva ROC.

Selain itu, **recall@1** mengukur porsi piksel yang skornya sama dengan jarak 1-NN exact (toleransi relatif $10^{-3}$). Ini menunjukkan seberapa sering metode cepat menemukan tetangga terdekat yang sebenarnya.
""")

code(r"""
def evaluate(scores, tnr=0.95):
    # Metrik main.py: ROC-AUC, PR-AUC, F1 dan akurasi pada TNR 95%. Mengembalikan (dict metrik, mask prediksi H x W).
    s = np.asarray(scores, dtype=np.float64).ravel()
    roc = roc_auc_score(labels, s)
    precision, recall, _ = precision_recall_curve(labels, s)
    pr = auc(recall, precision)
    fpr, _, thresholds = roc_curve(labels, s)
    ok = fpr <= 1.0 - tnr
    thr = thresholds[int(np.where(ok)[0][-1]) if ok.any() else 0]
    pred = (s >= thr).astype(np.int64)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    acc = (tp + tn) / len(s)
    return {"ROC-AUC": roc, "PR-AUC": pr, "F1@TNR95": f1, "Acc@TNR95": acc}, pred.reshape(H, W)


def recall_at_1(scores, ref):
    # Porsi piksel yang skornya sama dengan jarak 1-NN exact (toleransi relatif 1e-3).
    s, r = np.asarray(scores, np.float64), np.asarray(ref, np.float64)
    return float((np.abs(s - r) <= 1e-3 * r + 1e-7).mean())
""")

md(r"""
## [2] Pengukuran waktu

Aturan pengukuran yang sama berlaku untuk semua metode:

- Waktu yang diukur hanya inferensi. Memuat berkas `.npy` dan menghitung metrik tidak termasuk.
- Waktu **query** mencakup penyalinan fitur test ke GPU dan penyalinan skor kembali ke CPU.
- Waktu **build** (partisi memory bank) dicatat terpisah, karena hanya memakai data train dan cukup dilakukan sekali.
- Ada satu pemanasan yang tidak diukur, lalu diambil **median dari 3 pengulangan**, dengan `torch.cuda.synchronize()` sebelum setiap pembacaan jam.
- Baseline yang terlalu lambat untuk dijalankan penuh (loop CPU) diukur pada subset query acak, lalu diekstrapolasi secara linear ke 900.000 query dan ditandai sebagai **estimasi**.
""")

code(r"""
def timed(fn, repeats=3, warmup=None):
    # Pemanasan sekali (tidak diukur), lalu median dari `repeats` kali. Mengembalikan (hasil terakhir, median s, semua waktu).
    if warmup is not None:
        warmup()
        torch.cuda.synchronize()
    times, out = [], None
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times), times


RESULTS = []  # satu baris per metode, dirangkum di bagian akhir


def record(name, group, query_s, build_s=0.0, scores=None, estimated=False, note=""):
    row = {"metode": name, "kelompok": group, "build (s)": build_s, "query (s)": query_s, "estimasi": estimated}
    if scores is not None:
        row.update(evaluate(scores)[0])
        if "ref_scores" in globals():
            row["recall@1"] = recall_at_1(scores, ref_scores)
    row["catatan"] = note
    RESULTS.append(row)
    return row
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# EDA

Analisis ini memeriksa sifat fitur yang menentukan desain algoritma pencarian tetangga terdekat: skala dan sebaran fitur, presisi numerik, dimensi intrinsik, dan sebaran label anomali.

## [1] Statistik fitur
""")

code(r"""
_std = bank_raw.std(0)
display(pd.DataFrame([
    {"statistik": "|rata-rata| per dimensi (bank)", "min": np.abs(bank_raw.mean(0)).min(), "max": np.abs(bank_raw.mean(0)).max()},
    {"statistik": "simpangan baku per dimensi (bank)", "min": _std.min(), "max": _std.max()},
    {"statistik": "norma baris bank", "min": np.linalg.norm(bank_raw, axis=1).min(), "max": np.linalg.norm(bank_raw, axis=1).max()},
    {"statistik": "norma baris test", "min": np.linalg.norm(test_raw, axis=1).min(), "max": np.linalg.norm(test_raw, axis=1).max()},
]).style.format({"min": "{:.5f}", "max": "{:.5f}"}))
""")

md(r"""
Simpangan baku setiap dimensi hanya 0,0003–0,0046, sedangkan besar rata-ratanya mencapai 1,37. Seluruh norma baris berada di rentang 4,09–4,13. Artinya semua vektor berkumpul di sebuah bola yang sangat kecil, jauh dari titik asal. Jarak antarvektor sangat kecil dibandingkan panjang vektornya, dan sifat ini penting untuk presisi numerik (bagian berikutnya).
""")

md(r"""
## [2] Presisi float32 dan pemusatan data

Cara cepat menghitung jarak secara batch adalah identitas

$$\lVert q-m\rVert^2 = \lVert q\rVert^2 + \lVert m\rVert^2 - 2\,q\cdot m,$$

karena suku $q \cdot m$ untuk banyak pasangan sekaligus dapat dihitung dengan satu perkalian matriks. Pada data mentah, ketiga suku bernilai sekitar 17, sedangkan jarak kuadrat ke tetangga terdekat hanya sekitar $10^{-6}$. Dengan presisi float32 (sekitar 7 digit), selisihnya hilang karena *catastrophic cancellation*. Solusinya adalah **memusatkan data**: rata-rata memory bank (dihitung dalam float64) dikurangkan dari memory bank dan data test. Pemusatan tidak mengubah jarak Euclidean, karena $\lVert (q-\mu)-(m-\mu)\rVert = \lVert q-m \rVert$, tetapi suku-sukunya menjadi kecil sehingga presisi float32 cukup.
""")

code(r"""
def centre(bank, test):
    # Kurangi rata-rata memory bank (dihitung dalam float64) dari kedua himpunan. Jarak Euclidean tidak berubah.
    mu = bank.astype(np.float64).mean(axis=0)
    return ((bank.astype(np.float64) - mu).astype(np.float32),
            (test.astype(np.float64) - mu).astype(np.float32), mu)


def nn_identity_torch(bank, test, chunk=1024):
    # 1-NN dengan identitas ||q||^2 + ||m||^2 - 2 q.m, batch 1024 query per perkalian matriks (float32, tanpa TF32).
    M = torch.from_numpy(np.ascontiguousarray(bank)).to(DEVICE)
    m_sq = (M * M).sum(1)
    T = torch.from_numpy(np.ascontiguousarray(test)).to(DEVICE)
    out = torch.empty(len(T), device=DEVICE)
    for i in range(0, len(T), chunk):
        q = T[i:i + chunk]
        d = torch.addmm(m_sq[None, :], q, M.T, alpha=-2.0).min(1).values  # ||q||^2 konstan per baris: ditambah setelah min
        out[i:i + chunk] = (d + (q * q).sum(1)).clamp_min_(0).sqrt_()
    return out.cpu().numpy()


bank_c, test_c, bank_mean = centre(bank_raw, test_raw)

# Jarak float64 langsung (tanpa identitas) untuk 2000 piksel acak sebagai acuan presisi
_qi = np.random.default_rng(SEED).choice(Q, 2000, replace=False)
_Md = torch.from_numpy(bank_raw).to(DEVICE).double()
_exact64 = torch.cat([torch.cdist(torch.from_numpy(test_raw[c]).to(DEVICE).double(), _Md,
                                  compute_mode="donot_use_mm_for_euclid_dist").min(1).values
                      for c in np.array_split(_qi, 8)]).cpu().numpy()
del _Md
torch.cuda.empty_cache()

_raw_full = nn_identity_torch(bank_raw, test_raw)   # identitas pada data mentah, seluruh 900.000 piksel
_cen_full = nn_identity_torch(bank_c, test_c)       # identitas pada data yang dipusatkan
display(pd.DataFrame([
    {"perhitungan float32": "data mentah", "galat relatif median": np.median(np.abs(_raw_full[_qi] - _exact64) / _exact64),
     "porsi jarak = 0": (_raw_full == 0).mean(), "ROC-AUC 1-NN": evaluate(_raw_full)[0]["ROC-AUC"]},
    {"perhitungan float32": "data dipusatkan", "galat relatif median": np.median(np.abs(_cen_full[_qi] - _exact64) / _exact64),
     "porsi jarak = 0": (_cen_full == 0).mean(), "ROC-AUC 1-NN": evaluate(_cen_full)[0]["ROC-AUC"]},
]).style.format({"galat relatif median": "{:.2e}", "porsi jarak = 0": "{:.4f}", "ROC-AUC 1-NN": "{:.4f}"}))
""")

md(r"""
Pada data mentah, sekitar 98% jarak float32 runtuh menjadi 0 dan ROC-AUC 1-NN turun dari 0,841 menjadi sekitar 0,61. Setelah dipusatkan, galat relatif mediannya hanya sekitar $3 \times 10^{-6}$, tidak ada jarak yang runtuh, dan ROC-AUC kembali ke 0,8413. Karena itu semua metode batch dan semua metode cepat di notebook ini memakai data yang dipusatkan (`bank_c`, `test_c`). Loop per query `main.py` menghitung selisih $m - q$ secara langsung, sehingga tidak terkena masalah ini dan dijalankan pada data mentah seperti aslinya.
""")

md(r"""
## [3] Dimensi intrinsik (PCA)
""")

code(r"""
_ev = np.linalg.eigvalsh(np.cov(bank_c.astype(np.float64).T))[::-1]
_cum = np.cumsum(_ev) / _ev.sum()
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(np.arange(1, D + 1), _cum, marker="o", ms=3)
ax.axhline(0.95, ls="--", c="gray", lw=1)
ax.set_xlabel("jumlah komponen utama")
ax.set_ylabel("variansi kumulatif")
ax.set_title("Variansi kumulatif PCA memory bank")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
print(f"4 komponen: {_cum[3]:.3f} | 8 komponen: {_cum[7]:.3f} | 16 komponen: {_cum[15]:.3f}")
""")

md(r"""
Empat komponen utama sudah menjelaskan sekitar 98% variansi. Data efektifnya berdimensi rendah, sehingga partisi ruang (cluster) dapat membagi memory bank menjadi kelompok yang rapat walaupun fiturnya 32 dimensi. Ini alasan utama mengapa pendekatan divide and conquer berbasis cluster cocok untuk data ini.
""")

md(r"""
## [4] Label anomali
""")

code(r"""
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(labels.reshape(H, W), cmap="viridis")
ax.set_title(f"Label test: {labels.mean() * 100:.2f}% piksel anomali")
ax.axis("off")
fig.tight_layout()
plt.show()
""")

md(r"""
Sekitar 7,1% piksel adalah anomali, sehingga nilai acak PR-AUC hanya sekitar 0,07. Anomali pada label membentuk tepat dua daerah besar. Solusi tetap menghitung skor untuk setiap piksel, bukan hanya sebagian piksel lalu diinterpolasi, agar keluarannya dapat dibandingkan langsung dengan baseline dan struktur tipis pada peta skor tidak hilang.
""")

md(r"""
## [5] Kesimpulan EDA

Catatan:

- Data harus dipusatkan sebelum menghitung jarak float32 dengan identitas batch.
- Dimensi intrinsik rendah, jadi partisi k-means/e-means dapat membagi memory bank menjadi cluster yang rapat. Tetangga terdekat sebuah piksel hampir selalu berada di salah satu cluster dengan centroid terdekat.
- Kualitas metode cepat diukur terhadap 1-NN exact, baik lewat metrik `main.py` maupun recall@1.
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Baseline: k-NN Brute Force

Baseline `main.py` menghitung, untuk setiap piksel, jarak ke seluruh 337.500 vektor memory bank lalu mengambil minimumnya:

```python
distances = np.linalg.norm(memory_bank - features_test[i], axis=0)
min_distances = np.min(distances)
```

**Kompleksitas:** waktu $O(Q \cdot N \cdot d)$ dengan $Q = 900.000$, $N = 337.500$, $d = 32$, atau sekitar $9{,}7 \times 10^{12}$ operasi kali-tambah. Memori tambahannya $O(N \cdot d)$ per query untuk matriks selisih.

**Catatan bug:** `axis=0` menghitung norma terhadap 337.500 baris, sehingga hasilnya 32 nilai, satu per dimensi, bukan jarak ke setiap vektor memory bank. Nilai minimumnya adalah $\min_j \sqrt{\sum_i (m_{ij} - x_j)^2}$, yang mendekati jarak per dimensi ke rata-rata bank, bukan k-NN. Versi yang benar memakai `axis=1`. Kedua versi diukur. Sesuai aturan tugas, solusi GPU dibandingkan dengan baseline yang juga berjalan di GPU, sehingga loop `main.py` juga dipindahkan ke GPU dengan PyTorch tanpa mengubah algoritmanya.

## [1] `main.py` asli (CPU, `axis=0`)

Satu query membutuhkan puluhan milidetik di CPU, sehingga 900.000 query akan berjalan berjam-jam. Waktu diukur pada 1.000 query acak lalu diekstrapolasi. Skor lengkapnya dihitung dengan bentuk tertutup yang ekuivalen, $\sum_i (m_{ij} - x_j)^2 = \sum_i m_{ij}^2 - 2x_j\sum_i m_{ij} + N x_j^2$, dan kesamaannya dengan loop asli diverifikasi pada subset tersebut.
""")

code(r"""
def knn_main_literal(features_test, memory_bank):
    # Persis main.py (axis=0): BUKAN jarak ke setiap vektor bank.
    return np.array([np.min(np.linalg.norm(memory_bank - x, axis=0)) for x in features_test], dtype=np.float32)


SUB = np.sort(np.random.default_rng(SEED).choice(Q, 1000, replace=False))
_t0 = time.perf_counter()
_lit_sub = knn_main_literal(test_raw[SUB], bank_raw)
t_literal = (time.perf_counter() - _t0) * Q / len(SUB)

# Bentuk tertutup yang ekuivalen untuk seluruh piksel (float64)
_b = bank_raw.astype(np.float64)
_S2, _S1 = (_b * _b).sum(0), _b.sum(0)
_t = test_raw.astype(np.float64)
scores_literal = np.sqrt(np.maximum(_S2[None] - 2 * _t * _S1[None] + N * _t * _t, 0)).min(1).astype(np.float32)
print("selisih maksimum bentuk tertutup vs loop asli:", float(np.abs(scores_literal[SUB] - _lit_sub).max()))
print(f"estimasi waktu 900.000 query: {t_literal:,.0f} s ({t_literal / 3600:.1f} jam)")
record("main.py asli (axis=0)", "baseline CPU", t_literal, scores=scores_literal, estimated=True, note="bug axis=0, bukan k-NN")
""")

md(r"""
## [2] `main.py` diperbaiki (CPU, `axis=1`)
""")

code(r"""
def knn_main_fixed(features_test, memory_bank):
    # main.py dengan axis=1: jarak Euclidean ke setiap vektor bank, lalu minimum (1-NN exact).
    return np.array([np.min(np.linalg.norm(memory_bank - x, axis=1)) for x in features_test], dtype=np.float32)


_t0 = time.perf_counter()
_fix_sub = knn_main_fixed(test_raw[SUB], bank_raw)
t_fixed = (time.perf_counter() - _t0) * Q / len(SUB)
print(f"estimasi waktu 900.000 query: {t_fixed:,.0f} s ({t_fixed / 3600:.1f} jam)")
record("main.py diperbaiki (axis=1)", "baseline CPU", t_fixed, estimated=True, note="1-NN exact; skor = baseline GPU")
""")

md(r"""
Kedua loop CPU membutuhkan waktu berjam-jam. Versi yang diperbaiki menghasilkan skor yang sama dengan 1-NN exact, sehingga metrik performanya sama dengan baseline GPU di bawah.

## [3] `main.py` di GPU (loop per query, PyTorch)

Algoritmanya tetap sama (satu query per iterasi, jarak ke seluruh bank, lalu minimum), tetapi setiap iterasi berjalan di GPU. Ini adalah baseline GPU yang setara dengan `main.py`, dijalankan penuh untuk 900.000 piksel.
""")

code(r"""
def knn_main_gpu(features_test, memory_bank):
    M = torch.from_numpy(memory_bank).to(DEVICE)
    T = torch.from_numpy(features_test).to(DEVICE)
    return torch.stack([torch.min(torch.linalg.norm(M - T[i], dim=1)) for i in range(len(T))]).cpu().numpy()


scores_main_gpu, t_main_gpu, _ = timed(lambda: knn_main_gpu(test_raw, bank_raw), repeats=1,
                                       warmup=lambda: knn_main_gpu(test_raw[:2000], bank_raw))
print(f"waktu 900.000 query: {t_main_gpu:.1f} s")
""")

md(r"""
## [4] Brute force batch di GPU (acuan 1-NN exact)

Query diproses per blok 1.024 piksel. Satu perkalian matriks menghasilkan semua $q \cdot m$ dalam blok, lalu diambil minimum per baris. Algoritmanya tetap $O(Q \cdot N \cdot d)$, tetapi perkalian matriks memanfaatkan GPU jauh lebih baik daripada loop per query. Skor metode ini menjadi **acuan 1-NN exact** (`ref_scores`) untuk recall@1.
""")

code(r"""
ref_scores, t_batch, _ = timed(lambda: nn_identity_torch(bank_c, test_c), warmup=lambda: nn_identity_torch(bank_c, test_c[:50000]))
print(f"waktu: {t_batch:.3f} s | selisih maksimum vs loop GPU main.py: {np.abs(ref_scores - scores_main_gpu).max():.2e}")
record("main.py di GPU (loop per query)", "baseline GPU", t_main_gpu, scores=scores_main_gpu, note="1-NN exact")
record("brute force batch GPU", "baseline GPU", t_batch, scores=ref_scores, note="acuan 1-NN exact")
""")

md(r"""
## [5] Brute force dengan kernel Triton terfusi (baseline terkuat)

Versi batch masih menulis matriks jarak berukuran 1.024 × 337.500 ke memori GPU, lalu membacanya lagi untuk mengambil minimum. Kernel Triton terfusi menghitung jarak dan minimum dalam satu kernel: setiap program memuat 256 query, membaca memory bank per blok 128 baris, menghitung $\lVert m\rVert^2 - 2\,q\cdot m$ dengan `tl.dot` fp32 IEEE (tanpa TF32), dan menyimpan minimum berjalan di register. Matriks $Q \times N$ tidak pernah ditulis ke memori. Kompleksitasnya tetap $O(Q \cdot N \cdot d)$. Ini adalah baseline exact terkuat yang harus dikalahkan solusi.
""")

code(r"""
@triton.jit
def _bruteforce_1nn_kernel(Q_ptr, M_ptr, Msq_ptr, Out_ptr, n_queries, n_bank,
                           D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_q = pid * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = offs_q < n_queries
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + offs_q[:, None] * D + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    best = tl.full((BLOCK_Q,), float("inf"), dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(0, n_bank, BLOCK_N):
        cols = start_n + offs_n
        n_mask = cols < n_bank
        m = tl.load(M_ptr + cols[:, None] * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        msq = tl.load(Msq_ptr + cols, mask=n_mask, other=float("inf"))
        dot = tl.dot(q, tl.trans(m), input_precision="ieee")
        best = tl.minimum(best, tl.min(msq[None, :] - 2.0 * dot, axis=1))
    score = tl.sqrt(tl.maximum(best + tl.sum(q * q, axis=1), 0.0))
    tl.store(Out_ptr + offs_q, score, mask=q_mask)


def brute_triton_build(bank):
    M = torch.from_numpy(np.ascontiguousarray(bank)).to(DEVICE)
    return {"M": M, "m_sq": (M * M).sum(1)}


def brute_triton_query(index, test, bq=256, bn=128):
    T = torch.from_numpy(np.ascontiguousarray(test)).to(DEVICE)
    out = torch.empty(len(T), device=DEVICE)
    _bruteforce_1nn_kernel[(triton.cdiv(len(T), bq),)](T, index["M"], index["m_sq"], out, len(T), len(index["M"]),
                                                       D=T.shape[1], BLOCK_Q=bq, BLOCK_N=bn, num_warps=8, num_stages=3)
    return out.cpu().numpy()


_bt = brute_triton_build(bank_c)
scores_triton, t_triton, _ = timed(lambda: brute_triton_query(_bt, test_c), warmup=lambda: brute_triton_query(_bt, test_c[:50000]))
print(f"waktu: {t_triton:.3f} s | selisih maksimum vs acuan: {np.abs(scores_triton - ref_scores).max():.2e}")
record("brute force Triton terfusi", "baseline GPU", t_triton, scores=scores_triton, note="1-NN exact, baseline terkuat")
""")

md(r"""
## [6] Ringkasan baseline
""")

code(r"""
display(pd.DataFrame(RESULTS).drop(columns=["build (s)"]))
""")

md(r"""
Pada GPU yang sama, loop per query `main.py` membutuhkan hampir 10 menit (583 detik). Brute force batch membutuhkan sekitar 20 detik, dan kernel Triton terfusi sekitar 3,4 detik dengan skor yang identik. Semua varian brute force tetap $O(Q \cdot N \cdot d)$: implementasi yang lebih baik hanya memperkecil konstanta. Untuk mengurangi **jumlah perhitungan jarak**, dibutuhkan perubahan algoritma, yaitu divide and conquer.
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Approach 1: Partisi Memory Bank dengan e-means (*Divide*)

## 1. Desain divide and conquer + greedy (IVF)

Struktur yang dipakai adalah *inverted file index* (IVF):

1. **Divide (offline, sekali):** memory bank dipartisi menjadi $K$ cluster dengan e-means. Setiap cluster $j$ menyimpan centroid $c_j$, radius $r_j = \max_{m \in j}\lVert m - c_j\rVert$, dan anggotanya yang disimpan berurutan (layout CSR).
2. **Greedy (per piksel):** hitung jarak piksel ke $K$ centroid, lalu pilih `nprobe` cluster dengan centroid terdekat. Pilihan lokal ini greedy: cluster yang centroidnya paling dekat paling mungkin memuat tetangga terdekat.
3. **Conquer:** hitung jarak exact hanya ke anggota cluster yang dipilih, lalu ambil minimum. Skor anomali adalah jarak minimum tersebut.
4. **Mode exact (opsional):** berdasarkan ketaksamaan segitiga, setiap anggota cluster $j$ berjarak minimal $LB_j = \max(0, \lVert q - c_j\rVert - r_j)$ dari piksel. Cluster dengan $LB_j$ lebih kecil dari jarak terbaik sementara juga diperiksa. Hasilnya dijamin sama dengan brute force.

**Pseudocode:**

```
BUILD(bank, K):
    C, assign <- e-means(bank, K)
    urutkan bank menurut assign, simpan offset tiap cluster (CSR)
    r_j <- max jarak anggota cluster j ke c_j

QUERY(q, nprobe):
    P <- nprobe indeks centroid dengan jarak terkecil ke q   # greedy
    best <- min_{j in P} min_{m in cluster j} ||q - m||      # conquer
    (mode exact) untuk setiap cluster j di luar P dengan ||q - c_j|| - r_j < best:
        best <- min(best, min_{m in cluster j} ||q - m||)
    return best
```

**Kompleksitas:** build $O(T \cdot N \cdot K \cdot d)$ untuk $T$ epoch e-means. Query $O(Q \cdot K \cdot d)$ untuk probe ditambah $O(Q \cdot nprobe \cdot (N/K) \cdot d)$ untuk pencarian. Jumlah jarak ke anggota bank turun dengan faktor sekitar $nprobe / K$ dibandingkan brute force. Contohnya, dengan $K = 256$ dan $nprobe = 4$ hanya sekitar 1,6% memory bank yang diperiksa per piksel.

## 2. e-means

Partisi dilatih dengan **e-means** (Bessa dkk., *e-means: outperforming k-means (in one-tenth the epochs)*, arXiv 2611.09501, 2026), metode clustering terbaru dari tim Faiss di Meta. Inti algoritmanya:

- **Mini-batch dengan EMA:** setiap cluster menyimpan jumlah anggota $N_j$ dan jumlah vektor $S_j$ dalam bentuk rata-rata bergerak eksponensial, $N_j \leftarrow \gamma N_j + (1-\gamma) n_j$ dan $S_j \leftarrow \gamma S_j + (1-\gamma) s_j$. Centroidnya $c_j = S_j / N_j$.
- **Jadwal langkah cosine:** $\alpha(t) = \alpha_0 (\varepsilon + (1-\varepsilon)\tfrac{1}{2}(1+\cos(\pi t / M)))$ dengan $\varepsilon = 0{,}1$ dan $\gamma = 1 - \alpha$. Ukuran batch dan $\alpha_0$ diambil dari *scaling law* di paper (Persamaan 6–7).
- **Menghidupkan cluster mati:** setiap 5 batch, cluster dengan biaya penghapusan rendah dipindahkan dengan memecah cluster donor di sepanjang sumbu panjangnya (aturan Oja).
- **Penutup exact:** centroid akhir adalah rata-rata exact dari penugasan epoch terakhir.

Implementasi di bawah ditulis ulang dari teks paper. Sebagai pembanding, Lloyd k-means klasik juga diimplementasikan.
""")

code(r"""
def _assign(X, C, chunk=65536, second=False):
    # Centroid terdekat (dan kedua terdekat) per baris; jarak kuadrat.
    c_sq = (C * C).sum(1)
    idx, d1s, d2s = [], [], []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        d = torch.addmm(c_sq[None, :], x, C.T, alpha=-2.0) + (x * x).sum(1, keepdim=True)
        if second:
            v, j = d.topk(2, dim=1, largest=False)
            idx.append(j[:, 0]); d1s.append(v[:, 0].clamp_min(0)); d2s.append(v[:, 1].clamp_min(0))
        else:
            v, j = d.min(1)
            idx.append(j); d1s.append(v.clamp_min(0))
    if second:
        return torch.cat(idx), torch.cat(d1s), torch.cat(d2s)
    return torch.cat(idx), torch.cat(d1s)


def kmeans_mse(X, C):
    return float(_assign(X, C)[1].double().mean())


def _means(X, a, C_old):
    k, d = C_old.shape
    S = torch.zeros(k, d, device=X.device, dtype=torch.float64).index_add_(0, a, X.double())
    cnt = torch.bincount(a, minlength=k).double()
    C = S / cnt.clamp_min(1)[:, None]
    C[cnt == 0] = C_old[cnt == 0].double()
    return C.float()


def lloyd(X, k, niter=25, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(niter):
        C = _means(X, _assign(X, C)[0], C)
    return C


def emeans_scaling_law(n, k, T):
    # Paper Pers. 6-7 / Tabel 2: ukuran batch (pangkat dua terdekat, maks n) dan langkah awal alpha0.
    b = 0.035 * k**0.13 * n**0.88 * T**0.81
    if n > 2_000_000:
        b /= 8
    B = int(min(2 ** round(math.log2(max(b, 1))), n))
    return B, min(0.824 * k**-0.46 * B**0.90 * n**-0.45 * T**-0.11, 1.0)


def _revive(S, Nj, R, U, tau=0.3):
    # Kandidat: biaya penghapusan R_i = 0 atau < tau * median. Donor: energi sumbu panjang ||U_j|| terbesar.
    # Pecah donor sepanjang u_j: c_i = c_j + s u_j, c_j = c_j - s u_j, s = sqrt(2 ||U_j|| / (pi N_j)).
    cand_mask = (R == 0) | (R < tau * R.median())
    if not cand_mask.any():
        return S, Nj, R, U
    cand = torch.nonzero(cand_mask).squeeze(1)
    cand = cand[R[cand].argsort()]
    donors = torch.nonzero(~cand_mask).squeeze(1)
    un = U.norm(dim=1)
    donors = donors[un[donors].argsort(descending=True)]
    m = min(len(cand), len(donors))
    ci, dj = cand[:m], donors[:m]
    stop = int(((2 / math.pi) * un[dj] > R[ci]).long().cumprod(0).sum())  # berhenti di pasangan pertama yang gagal
    if stop == 0:
        return S, Nj, R, U
    ci, dj = ci[:stop], dj[:stop]
    C = S / Nj[:, None]
    u = U[dj] / un[dj, None].clamp_min(1e-30)
    s = torch.sqrt(2 * un[dj] / (math.pi * Nj[dj].clamp_min(1e-30)))[:, None]
    cj, half = C[dj], Nj[dj] / 2
    Nj[ci], Nj[dj] = half, half
    S[ci], S[dj] = half[:, None] * (cj + s * u), half[:, None] * (cj - s * u)
    R[ci], R[dj] = R[dj] / 2, R[dj] / 2
    U[ci] = U[dj]
    return S, Nj, R, U


def emeans(X, k, nepochs=3, seed=SEED, eps=0.1, every=5):
    n, d = X.shape
    dev = X.device
    B, a0 = emeans_scaling_law(n, k, nepochs)
    g = torch.Generator().manual_seed(seed)
    C0 = X[torch.randperm(n, generator=g)[:k].to(dev)].double()
    Nj = torch.full((k,), 1e-10, device=dev, dtype=torch.float64)  # float64: N_j cluster kosong meluruh sebagai gamma^t
    S = Nj[:, None] * C0
    R = torch.zeros(k, device=dev, dtype=torch.float64)            # EMA biaya penghapusan cluster
    U = (torch.randn(k, d, generator=g, dtype=torch.float64) * 1e-8).to(dev)  # akumulator sumbu panjang (Oja)
    steps = math.ceil(n / B)
    M_total, t = nepochs * steps, 0
    last = torch.empty(n, dtype=torch.long, device=dev)
    for ep in range(nepochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for s_ in range(steps):
            bi = perm[s_ * B:(s_ + 1) * B]
            x = X[bi]
            alpha = a0 * (eps + (1 - eps) * 0.5 * (1 + math.cos(math.pi * t / M_total)))
            gamma = 1 - alpha
            C = (S / Nj[:, None]).float()
            a, d1, d2 = _assign(x, C, second=True)
            xd = x.double()
            Nj = gamma * Nj + alpha * torch.bincount(a, minlength=k).double()
            S = gamma * S + alpha * torch.zeros(k, d, device=dev, dtype=torch.float64).index_add_(0, a, xd)
            R = gamma * R + alpha * torch.zeros(k, device=dev, dtype=torch.float64).index_add_(0, a, (d2 - d1).double())
            y = xd - C[a].double()
            u = U / U.norm(dim=1, keepdim=True).clamp_min(1e-30)
            U = gamma * U + alpha * torch.zeros_like(U).index_add_(0, a, (u[a] * y).sum(1, keepdim=True) * y)
            t += 1
            if ep == nepochs - 1:
                last[bi] = a
            if t % every == 0 and ep < nepochs - 1:  # tidak ada revival di epoch penutup
                S, Nj, R, U = _revive(S, Nj, R, U)
    return _means(X, last, (S / Nj[:, None]).float())  # rata-rata exact dari penugasan epoch terakhir
""")

md(r"""
### [2.1] Perbandingan trainer: e-means dan Lloyd k-means

Kedua trainer melatih partisi $K = 256$ dan $K = 1024$ pada memory bank. Kriteria kualitasnya adalah MSE k-means (rata-rata jarak kuadrat ke centroid terdekat). Semakin kecil MSE, semakin rapat cluster-nya, dan semakin sering tetangga terdekat berada di cluster terdekat.
""")

code(r"""
X_bank = torch.from_numpy(bank_c).to(DEVICE)
_rows = []
for _K in (256, 1024):
    for _name, _fn in [("Lloyd 5 iterasi", lambda: lloyd(X_bank, _K, niter=5)),
                       ("Lloyd 25 iterasi", lambda: lloyd(X_bank, _K, niter=25)),
                       ("e-means 3 epoch", lambda: emeans(X_bank, _K, nepochs=3)),
                       ("e-means 5 epoch", lambda: emeans(X_bank, _K, nepochs=5))]:
        _C, _t, _ = timed(_fn, repeats=3, warmup=_fn)
        _rows.append({"K": _K, "trainer": _name, "waktu (s)": _t, "MSE k-means": kmeans_mse(X_bank, _C)})
display(pd.DataFrame(_rows).style.format({"waktu (s)": "{:.3f}", "MSE k-means": "{:.4e}"}))
""")

md(r"""
e-means dengan 3 epoch mencapai MSE yang lebih rendah daripada Lloyd 25 iterasi untuk kedua nilai $K$, konsisten dengan klaim paper. e-means juga lebih cepat: sekitar 2,5× pada $K = 256$ (0,10 detik dibandingkan 0,26 detik) dan sekitar 3× pada $K = 1024$ (0,30 detik dibandingkan 0,92 detik). Menambah epoch e-means dari 3 ke 5 hampir tidak menurunkan MSE. Pengaruh partisi yang lebih rapat terhadap recall@1 diuji di Approach 2.

## 3. Struktur IVF (build)

Setelah centroid didapat, setiap vektor bank ditugaskan ke centroid terdekat, bank diurutkan menurut cluster (layout CSR: anggota cluster $j$ ada di `members[offsets[j]:offsets[j+1]]`), dan radius setiap cluster dihitung dalam float64 lalu dibulatkan ke atas agar tetap menjadi batas atas yang valid.
""")

code(r"""
def ivf_build(bank, K, trainer="emeans", seed=SEED):
    X = torch.from_numpy(np.ascontiguousarray(bank)).to(DEVICE)
    C = emeans(X, K, nepochs=3, seed=seed) if trainer == "emeans" else lloyd(X, K, niter=25, seed=seed)
    a = _assign(X, C)[0]
    r = torch.zeros(K, dtype=torch.float64, device=DEVICE)
    r.scatter_reduce_(0, a, (X.double() - C.double()[a]).pow(2).sum(1), reduce="amax", include_self=True)
    r32 = r.sqrt().float()
    radii = torch.nextafter(r32, torch.full_like(r32, float("inf")))  # dibulatkan ke atas: batas atas tetap valid
    order = torch.argsort(a, stable=True)
    sizes = torch.bincount(a, minlength=K)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64, device=DEVICE), torch.cumsum(sizes, 0)])
    members = X[order].contiguous()
    return {"K": K, "C": C, "c_sq": (C * C).sum(1), "members": members, "m_sq": (members * members).sum(1),
            "radii": radii, "offsets": offsets, "offsets_np": offsets.cpu().numpy(), "sizes": sizes.cpu().numpy()}


_idx, t_build_256, _ = timed(lambda: ivf_build(bank_c, 256), repeats=3, warmup=lambda: ivf_build(bank_c, 256))
print(f"build IVF K=256 (e-means): {t_build_256:.3f} s | ukuran cluster min/median/maks: "
      f"{_idx['sizes'].min()} / {int(np.median(_idx['sizes']))} / {_idx['sizes'].max()}")
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Approach 2: Pencarian IVF dengan Kernel Triton Terfusi (*Greedy + Conquer*)

## 1. Mengapa kernel terfusi diperlukan

Implementasi IVF yang paling langsung di PyTorch melakukan loop Python atas cluster dan menjalankan beberapa kernel GPU kecil per cluster. Walaupun jumlah perhitungan jaraknya jauh lebih sedikit, waktunya didominasi overhead peluncuran kernel. Sel berikut mengukur versi tersebut sebagai pembanding.
""")

code(r"""
def ivf_query_torch(index, test, nprobe=4, budget=32_000_000):
    # IVF PyTorch: probe greedy, lalu loop Python atas cluster (blok padat query x anggota per cluster).
    T = torch.from_numpy(np.ascontiguousarray(test)).to(DEVICE)
    q_sq = (T * T).sum(1)
    probe = torch.cat([torch.addmm(index["c_sq"][None, :], T[i:i + 131072], index["C"].T, alpha=-2.0)
                       .topk(nprobe, dim=1, largest=False).indices for i in range(0, len(T), 131072)])
    qids = torch.arange(len(T), device=DEVICE).repeat_interleave(nprobe)
    cids = probe.ravel()
    order = torch.argsort(cids, stable=True)
    q_s, c_s = qids[order], cids[order]
    uniq, counts = torch.unique_consecutive(c_s, return_counts=True)
    best = torch.full((len(T),), float("inf"), device=DEVICE)
    off = index["offsets_np"]
    start = 0
    for c, n in zip(uniq.tolist(), counts.tolist()):
        lo, hi = int(off[c]), int(off[c + 1])
        m, msq = index["members"][lo:hi], index["m_sq"][lo:hi]
        step = max(1, budget // max(hi - lo, 1))
        for t in range(start, start + n, step):
            qq = q_s[t:min(t + step, start + n)]
            if hi > lo:
                d = torch.addmm(msq[None, :], T[qq], m.T, alpha=-2.0).min(1).values + q_sq[qq]
                best[qq] = torch.minimum(best[qq], d)
        start += n
    return best.clamp_min(0).sqrt().cpu().numpy()


_rows = []
for _K in (256, 1024):
    _ix = ivf_build(bank_c, _K)
    _s, _t, _ = timed(lambda: ivf_query_torch(_ix, test_c, nprobe=4), warmup=lambda: ivf_query_torch(_ix, test_c[:50000], 4))
    _rows.append({"K": _K, "nprobe": 4, "query (s)": _t, "recall@1": recall_at_1(_s, ref_scores), "ROC-AUC": evaluate(_s)[0]["ROC-AUC"]})
    record(f"IVF PyTorch K={_K}, nprobe=4", "IVF PyTorch", _t, scores=_s, note="loop Python per cluster")
del _ix
display(pd.DataFrame(_rows))
print(f"pembanding: brute force Triton terfusi {t_triton:.3f} s")
""")

md(r"""
Dengan $K = 256$, IVF PyTorch sudah sekitar 7× lebih cepat daripada brute force Triton terfusi (0,46 detik dibandingkan 3,39 detik) dengan ROC-AUC yang sama. Pengurangan jumlah jarak dari divide and conquer sudah terasa walaupun implementasinya sederhana. Dengan $K = 1024$, waktunya 0,32 detik karena jumlah jarak per piksel lebih sedikit, tetapi recall@1 turun ke 0,888. Namun implementasi ini masih dibebani overhead: loop Python atas cluster meluncurkan beberapa kernel kecil per cluster dan membuat blok jarak sementara di memori GPU. Overhead ini dihilangkan dengan menjalankan seluruh pencarian dalam satu kernel terfusi.

## 2. Desain kernel IVF terfusi

1. **Probe greedy:** satu perkalian matriks terhadap $K$ centroid lalu `topk`, sehingga setiap piksel mendapat `nprobe` cluster terdekat.
2. **Pengelompokan:** pasangan (piksel, cluster) diurutkan per cluster dengan satu `argsort`, lalu daftar pasangan setiap cluster dipotong menjadi *tile* berisi maksimal 64 piksel. Semuanya operasi tensor, tanpa loop Python atas cluster atau piksel.
3. **Satu peluncuran kernel:** setiap program Triton memuat 64 piksel dari tile-nya dan membaca anggota cluster per blok 64 baris. Program menghitung $\lVert m\rVert^2 - 2\,q\cdot m$ dengan `tl.dot` fp32 IEEE dan menyimpan minimum berjalan. Hasilnya digabung ke skor piksel dengan `atomic_min` pada pola bit int32. Ini valid karena nilainya ≥ 0, sehingga urutan bit int32 sama dengan urutan nilai float32.
4. **Mode exact:** satu peluncuran tambahan dari kernel yang sama untuk setiap cluster yang batas bawahnya $\max(0, \lVert q-c_j\rVert - r_j)$ masih lebih kecil dari jarak terbaik. Satu putaran cukup, karena jarak terbaik hanya bisa mengecil.
5. **Fallback:** jika semua cluster yang di-probe kosong (e-means dapat meninggalkan cluster mati), piksel tersebut dihitung dengan brute force.
""")

code(r"""
INF_BITS = 0x7F800000  # +inf sebagai int32
LB_MARGIN = 1e-6       # margin keamanan untuk galat float32 pada ||q - c_j||


@triton.jit
def _ivf_kernel(T_ptr, Qsq_ptr, M_ptr, Msq_ptr, Off_ptr, Pq_ptr, TileC_ptr, TileS_ptr, TileL_ptr, Out_ptr,
                D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.load(TileC_ptr + pid)      # cluster milik tile ini
    s = tl.load(TileS_ptr + pid)      # posisi pasangan pertama tile
    ln = tl.load(TileL_ptr + pid)     # jumlah piksel di tile (<= BLOCK_Q)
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
        best = tl.minimum(best, tl.min(msq[None, :] - 2.0 * dot, axis=1))
    val = tl.maximum(best + tl.load(Qsq_ptr + qid, mask=qmask, other=0.0), 0.0)
    tl.atomic_min(Out_ptr + qid, val.to(tl.int32, bitcast=True), mask=qmask)


def _tiles(qids, cids, K, bq):
    # Urutkan pasangan per cluster dan potong menjadi tile berisi <= bq piksel (semuanya di GPU).
    order = torch.argsort(cids)
    pq = qids[order].contiguous()
    counts = torch.bincount(cids, minlength=K)
    pair_off = torch.cumsum(counts, 0) - counts
    ntile = (counts + bq - 1) // bq
    tile_c = torch.repeat_interleave(torch.arange(K, device=cids.device), ntile)
    within = torch.arange(len(tile_c), device=cids.device) - (torch.cumsum(ntile, 0) - ntile)[tile_c]
    tile_s = pair_off[tile_c] + within * bq
    tile_l = torch.clamp(counts[tile_c] - within * bq, max=bq)
    return pq, tile_c.contiguous(), tile_s.contiguous(), tile_l.contiguous()


def _ivf_search(index, T, q_sq, out_bits, qids, cids, bq=64, bn=64):
    if qids.numel() == 0:
        return
    pq, tc, ts, tl_ = _tiles(qids, cids, index["K"], bq)
    _ivf_kernel[(len(tc),)](T, q_sq, index["members"], index["m_sq"], index["offsets"], pq, tc, ts, tl_, out_bits,
                            D=T.shape[1], BLOCK_Q=bq, BLOCK_N=bn, num_warps=4, num_stages=2)


def ivf_query(index, test, nprobe=4, exact=False, chunk=131072):
    K, C, c_sq, radii = index["K"], index["C"], index["c_sq"], index["radii"]
    P = max(1, min(int(nprobe), K))
    T = torch.from_numpy(np.ascontiguousarray(test)).to(DEVICE)
    q_sq = (T * T).sum(1)
    probe = torch.cat([torch.addmm(c_sq[None, :], T[i:i + chunk], C.T, alpha=-2.0).topk(P, dim=1, largest=False).indices
                       for i in range(0, len(T), chunk)])                                  # greedy: nprobe centroid terdekat
    out = torch.full((len(T),), INF_BITS, dtype=torch.int32, device=DEVICE)
    _ivf_search(index, T, q_sq, out, torch.arange(len(T), device=DEVICE).repeat_interleave(P), probe.ravel())  # conquer
    if exact:                                                                               # ketaksamaan segitiga
        u = out.view(torch.float32)
        ech = max(1024, min(chunk, 2**27 // K))  # batasi matriks (chunk x K) agar muat di memori GPU 8 GB
        for i in range(0, len(T), ech):
            j = min(i + ech, len(T))
            dc = (torch.addmm(c_sq[None, :], T[i:j], C.T, alpha=-2.0) + q_sq[i:j, None]).clamp_min_(0).sqrt_()
            cand = (dc - radii[None, :] - LB_MARGIN).clamp_min_(0).pow_(2) < u[i:j, None]
            cand.scatter_(1, probe[i:j], False)
            r, cidx = cand.nonzero(as_tuple=True)
            _ivf_search(index, T, q_sq, out, r + i, cidx)
    best_sq = out.view(torch.float32)
    miss = ~torch.isfinite(best_sq)                                                         # fallback cluster kosong
    if bool(miss.any()):
        ids = miss.nonzero(as_tuple=True)[0]
        Tq, mem, msq = T[ids], index["members"], index["m_sq"]
        best_sq[ids] = torch.cat([(torch.addmm(msq[None, :], Tq[i:i + 1024], mem.T, alpha=-2.0).min(1).values
                                   + q_sq[ids][i:i + 1024]) for i in range(0, len(ids), 1024)])
    return best_sq.clamp_min(0).sqrt().cpu().numpy()
""")

md(r"""
## 3. Validasi kebenaran

Mode exact harus menghasilkan skor yang sama dengan brute force untuk semua 900.000 piksel. Mode approx tidak boleh menghasilkan jarak yang lebih kecil dari jarak exact, karena setiap jarak yang dihitung adalah jarak ke vektor bank yang nyata.
""")

code(r"""
_ix = ivf_build(bank_c, 256)
_ex = ivf_query(_ix, test_c, nprobe=4, exact=True)
_ap = ivf_query(_ix, test_c, nprobe=4)
display(pd.DataFrame([
    {"mode": "exact (K=256)", "recall@1": recall_at_1(_ex, ref_scores), "selisih maksimum": np.abs(_ex - ref_scores).max(),
     "piksel di bawah jarak exact": int((_ex < ref_scores * (1 - 1e-3) - 1e-9).sum())},
    {"mode": "approx (K=256, nprobe=4)", "recall@1": recall_at_1(_ap, ref_scores), "selisih maksimum": np.abs(_ap - ref_scores).max(),
     "piksel di bawah jarak exact": int((_ap < ref_scores * (1 - 1e-3) - 1e-9).sum())},
]).style.format({"recall@1": "{:.5f}", "selisih maksimum": "{:.2e}"}))
""")

md(r"""
Mode exact memberikan recall@1 = 1 dengan selisih nol terhadap acuan. Mode approx tidak pernah menghasilkan jarak di bawah jarak exact. Kesalahannya hanya berupa jarak yang sedikit lebih besar ketika tetangga terdekat berada di cluster yang tidak di-probe.

## 4. Sweep K dan nprobe

Setiap konfigurasi dibangun ulang (build diukur, median dari 3) lalu di-query (pemanasan + median dari 3).
""")

code(r"""
SWEEP = []
for _K in (256, 1024, 4096):
    _ix, _tb, _ = timed(lambda: ivf_build(bank_c, _K), repeats=3, warmup=lambda: ivf_build(bank_c, _K))
    for _p in (1, 2, 4, 8, 16, "exact"):
        _exact = _p == "exact"
        _np = 4 if _exact else _p
        _s, _tq, _ = timed(lambda: ivf_query(_ix, test_c, _np, _exact), warmup=lambda: ivf_query(_ix, test_c[:50000], _np, _exact))
        _m = evaluate(_s)[0]
        SWEEP.append({"K": _K, "nprobe": _p, "build (s)": _tb, "query (s)": _tq,
                      "lebih cepat dari Triton brute force": t_triton / _tq,
                      "recall@1": recall_at_1(_s, ref_scores), **_m})
        if (_K, _p) in ((256, 4), (256, 8), (256, "exact"), (1024, 8)):
            record(f"IVF e-means + Triton K={_K}, nprobe={_p}", "IVF Triton", _tq, build_s=_tb, scores=_s,
                   note="exact" if _exact else "approx")
            if (_K, _p) == (256, 4):
                scores_best = _s
    del _ix
    torch.cuda.empty_cache()
sweep_df = pd.DataFrame(SWEEP)
display(sweep_df)
""")

md(r"""
## 5. Trade-off waktu dan recall
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for _K, _c in ((256, "tab:orange"), (1024, "tab:green"), (4096, "tab:red")):
    _d = sweep_df[(sweep_df.K == _K) & (sweep_df.nprobe != "exact")]
    ax.plot(_d["query (s)"], _d["recall@1"], marker="o", c=_c, label=f"IVF Triton K={_K} (nprobe 1 sampai 16)")
    _e = sweep_df[(sweep_df.K == _K) & (sweep_df.nprobe == "exact")]
    ax.scatter(_e["query (s)"], _e["recall@1"], marker="*", s=120, c=_c)
for _t, _l, _ls in ((t_triton, "brute force Triton terfusi", "-"), (t_batch, "brute force batch GPU", "--"),
                    (t_main_gpu, "main.py di GPU", ":")):
    ax.axvline(_t, c="black", ls=_ls, lw=1, label=_l)
ax.set_xscale("log")
ax.set_xlabel("waktu query 900.000 piksel (detik, skala log)")
ax.set_ylabel("recall@1 terhadap 1-NN exact")
ax.set_title("Trade-off waktu dan recall (bintang = mode exact)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
plt.show()
""")

md(r"""
Interpretasi:

- **nprobe** mengatur trade-off: semakin banyak cluster yang diperiksa, recall@1 naik mendekati 1 dan waktu bertambah.
- **Pada recall yang setara, $K = 256$ paling cepat.** $K = 256$ dengan `nprobe = 4` (recall@1 0,970) membutuhkan 0,22 detik, sedangkan $K = 1024$ dengan `nprobe = 8` (recall@1 0,972) membutuhkan 0,31 detik. Biaya probe $O(Q \cdot K \cdot d)$ dan jumlah tile tumbuh dengan $K$, sedangkan pemindaian anggota cluster di kernel terfusi sangat efisien. $K = 4096$ paling lambat untuk semua `nprobe` karena biaya probe-nya mendominasi.
- **ROC-AUC tidak sensitif terhadap recall@1 yang tidak sempurna.** Ketika tetangga terdekat terlewat, jarak penggantinya hanya sedikit lebih besar dan berasal dari vektor normal yang hampir sama dekatnya, sehingga peringkat skor antarpiksel hampir tidak berubah. Untuk $K = 256$, ROC-AUC sudah setara 1-NN exact mulai `nprobe = 2` (0,8413). $K$ yang lebih besar membutuhkan `nprobe` yang lebih besar, misalnya $K = 4096$ baru setara pada `nprobe = 16`.
- **Konfigurasi terbaik** adalah $K = 256$, `nprobe = 4`: 0,22 detik, sekitar 15× lebih cepat daripada brute force Triton terfusi, dengan recall@1 0,970 dan ROC-AUC 0,8414.
- **Mode exact** (bintang) dijamin identik dengan brute force (recall@1 = 1). Untuk $K = 256$, waktunya 1,58 detik, sekitar 2× lebih cepat daripada brute force terfusi. Keunggulannya lebih kecil daripada mode approx karena batas bawah berbasis radius maksimum cluster masih longgar dibandingkan jarak tetangga terdekat (sekitar $10^{-3}$), sehingga banyak cluster tambahan ikut diperiksa. Untuk $K = 4096$, keunggulannya hampir hilang (sekitar 1,1×).

## 6. e-means dibandingkan Lloyd sebagai partisi

Pengaruh kualitas partisi terhadap pencarian diuji dengan konfigurasi yang sama, hanya trainernya yang berbeda.
""")

code(r"""
_rows = []
for _tr in ("emeans", "lloyd"):
    for _K in (256, 1024):
        _ix, _tb, _ = timed(lambda: ivf_build(bank_c, _K, trainer=_tr), repeats=1, warmup=lambda: ivf_build(bank_c, _K, trainer=_tr))
        for _p in (2, 4):
            _s = ivf_query(_ix, test_c, _p)
            _rows.append({"trainer": _tr, "K": _K, "nprobe": _p, "build (s)": _tb, "MSE k-means": kmeans_mse(X_bank, _ix["C"]),
                          "recall@1": recall_at_1(_s, ref_scores), "ROC-AUC": evaluate(_s)[0]["ROC-AUC"]})
        del _ix
display(pd.DataFrame(_rows).style.format({"build (s)": "{:.3f}", "MSE k-means": "{:.4e}", "recall@1": "{:.4f}", "ROC-AUC": "{:.4f}"}))
""")

md(r"""
Pada keempat konfigurasi, partisi e-means memberikan MSE yang lebih rendah dan recall@1 yang sedikit lebih tinggi (sekitar 0,6–0,8 poin persen) daripada Lloyd 25 iterasi. Build-nya juga lebih cepat: sekitar 2,3× pada $K = 256$ dan sekitar 2,7× pada $K = 1024$. Selisih ROC-AUC sangat kecil. Untuk data ini, pilihan trainer bukan faktor utama kecepatan query: kecepatan terutama datang dari struktur divide and conquer dan kernel terfusi. e-means membuat partisinya sedikit lebih baik dengan build yang singkat.
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Analisis Empiris Algoritma

Analisis empiris mengukur bagaimana waktu query tumbuh terhadap ukuran input, lalu membandingkannya dengan kompleksitas teoretis.

| metode | kompleksitas query teoretis |
|---|---|
| brute force (semua varian) | $O(Q \cdot N \cdot d)$ |
| IVF, $K$ tetap | $O(Q \cdot K \cdot d) + O(Q \cdot nprobe \cdot (N/K) \cdot d)$ |
| IVF, $K \propto N$ (ukuran cluster tetap) | $O(Q \cdot K \cdot d) + O(Q \cdot nprobe \cdot s \cdot d)$, dengan $s = N/K$ konstan |

Pengukuran memakai subsampel acak memory bank dengan $N \in \{N/16, \dots, N\}$ dan subsampel query dengan $Q \in \{Q/16, \dots, Q\}$. Kemiringan garis pada grafik log-log menunjukkan eksponen pertumbuhan empiris (kemiringan 1 = linear).

## [1] Waktu terhadap ukuran memory bank N
""")

code(r"""
def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


_rng = np.random.default_rng(SEED)
SCALE_N = []
for _frac in (16, 8, 4, 2, 1):
    _n = N // _frac
    _bank = bank_c[np.sort(_rng.choice(N, _n, replace=False))] if _frac > 1 else bank_c
    _bt = brute_triton_build(_bank)
    _, _t_bf, _ = timed(lambda: brute_triton_query(_bt, test_c), warmup=lambda: brute_triton_query(_bt, test_c[:50000]))
    _ix = ivf_build(_bank, 256)
    _, _t_ivf, _ = timed(lambda: ivf_query(_ix, test_c, 4), warmup=lambda: ivf_query(_ix, test_c[:50000], 4))
    _K2 = max(16, int(round(256 * _n / N)))  # ukuran cluster tetap (~N/256)
    _ix2 = ivf_build(_bank, _K2)
    _, _t_ivf2, _ = timed(lambda: ivf_query(_ix2, test_c, 4), warmup=lambda: ivf_query(_ix2, test_c[:50000], 4))
    SCALE_N.append({"N": _n, "brute force Triton (s)": _t_bf, "IVF K=256 (s)": _t_ivf, "K (cluster tetap)": _K2, "IVF K∝N (s)": _t_ivf2})
    del _bt, _ix, _ix2
    torch.cuda.empty_cache()
scale_n = pd.DataFrame(SCALE_N)
display(scale_n)

fig, ax = plt.subplots(figsize=(6.5, 4))
for _col, _mk in (("brute force Triton (s)", "s"), ("IVF K=256 (s)", "o"), ("IVF K∝N (s)", "^")):
    ax.loglog(scale_n["N"], scale_n[_col], marker=_mk, label=f"{_col.replace(' (s)', '')}  (kemiringan {slope(scale_n['N'], scale_n[_col]):.2f})")
ax.set_xlabel("ukuran memory bank N")
ax.set_ylabel("waktu query 900.000 piksel (s)")
ax.set_title("Waktu terhadap N (log-log)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
""")

md(r"""
## [2] Waktu terhadap jumlah query Q
""")

code(r"""
_bt = brute_triton_build(bank_c)
_ix = ivf_build(bank_c, 256)
SCALE_Q = []
for _frac in (16, 8, 4, 2, 1):
    _q = Q // _frac
    _X = test_c[:_q]
    _, _t_bf, _ = timed(lambda: brute_triton_query(_bt, _X), warmup=lambda: brute_triton_query(_bt, _X))
    _, _t_ivf, _ = timed(lambda: ivf_query(_ix, _X, 4), warmup=lambda: ivf_query(_ix, _X, 4))
    SCALE_Q.append({"Q": _q, "brute force Triton (s)": _t_bf, "IVF K=256 (s)": _t_ivf})
del _bt, _ix
scale_q = pd.DataFrame(SCALE_Q)
display(scale_q)

fig, ax = plt.subplots(figsize=(6.5, 4))
for _col, _mk in (("brute force Triton (s)", "s"), ("IVF K=256 (s)", "o")):
    ax.loglog(scale_q["Q"], scale_q[_col], marker=_mk, label=f"{_col.replace(' (s)', '')}  (kemiringan {slope(scale_q['Q'], scale_q[_col]):.2f})")
ax.set_xlabel("jumlah query Q")
ax.set_ylabel("waktu query (s)")
ax.set_title("Waktu terhadap Q (log-log)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
""")

md(r"""
Interpretasi:

- **Terhadap N:** brute force tumbuh linear (kemiringan sekitar 0,97), sesuai $O(Q \cdot N \cdot d)$. Waktunya naik sekitar 15× ketika $N$ naik 16×. IVF dengan $K = 256$ tetap tumbuh jauh lebih lambat (kemiringan sekitar 0,26). Secara teori, bagian pemindaian cluster tetap linear terhadap $N$, tetapi konstantanya sekitar $nprobe/K \approx 1{,}6\%$ dari brute force, sehingga pada ukuran ini waktu masih didominasi biaya tetap (probe $Q \cdot K \cdot d$, pengurutan pasangan, dan transfer data). IVF dengan ukuran cluster tetap ($K \propto N$) hampir datar (kemiringan sekitar 0,1), karena pemindaian per piksel tetap $nprobe \cdot N/K$ vektor. Akibatnya, keunggulan IVF terhadap brute force melebar ketika memory bank membesar: dari sekitar 2× pada $N/16$ menjadi sekitar 15× pada $N$ penuh.
- **Terhadap Q:** kedua metode linear terhadap jumlah piksel (kemiringan sekitar 0,97 untuk brute force dan 0,95 untuk IVF), sesuai $O(Q)$, karena setiap piksel diproses secara independen. Garis IVF berada sekitar 15× di bawah garis brute force untuk semua $Q$.
- Kemiringan IVF terhadap $N$ yang jauh di bawah 1 menunjukkan bahwa pada ukuran ini waktunya terutama ditentukan oleh biaya yang tidak bergantung pada $N$, yaitu probe centroid, pengurutan pasangan, peluncuran kernel, dan transfer data.
""")

# ----------------------------------------------------------------------------------------------------------------------
md(r"""
# Ringkasan Hasil dan Kesimpulan

## [1] Tabel perbandingan

Semua metode diukur pada GPU dan mesin yang sama. Kolom *lebih cepat dari main.py GPU* adalah perbandingan waktu query terhadap loop `main.py` yang dipindahkan ke GPU, yaitu baseline yang setara dengan aturan tugas.
""")

code(r"""
summary = pd.DataFrame(RESULTS)
summary["lebih cepat dari main.py GPU"] = t_main_gpu / summary["query (s)"]
summary["lebih cepat dari Triton brute force"] = t_triton / summary["query (s)"]
_cols = ["metode", "kelompok", "build (s)", "query (s)", "estimasi", "lebih cepat dari main.py GPU",
         "lebih cepat dari Triton brute force", "ROC-AUC", "PR-AUC", "F1@TNR95", "Acc@TNR95", "recall@1", "catatan"]
display(summary[_cols].style.format({
    "build (s)": "{:.3f}", "query (s)": "{:,.3f}", "lebih cepat dari main.py GPU": "{:,.1f}x",
    "lebih cepat dari Triton brute force": "{:,.2f}x", "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "F1@TNR95": "{:.4f}",
    "Acc@TNR95": "{:.4f}", "recall@1": "{:.4f}"}, na_rep="-"))
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.5))
_s = summary.sort_values("query (s)", ascending=True)
_colors = {"baseline CPU": "tab:gray", "baseline GPU": "tab:blue", "IVF PyTorch": "tab:purple", "IVF Triton": "tab:orange"}
ax.barh(_s["metode"], _s["query (s)"], color=[_colors[k] for k in _s["kelompok"]])
ax.set_xscale("log")
ax.invert_yaxis()
ax.set_xlabel("waktu query 900.000 piksel (detik, skala log; loop CPU = estimasi)")
ax.set_title("Perbandingan waktu query")
for _y, (_v, _e) in enumerate(zip(_s["query (s)"], _s["estimasi"])):
    ax.text(_v * 1.1, _y, f"{_v:,.3f} s" + (" (est.)" if _e else ""), va="center", fontsize=7)
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
plt.show()
""")

md(r"""
## [2] Perbandingan mask anomali (TNR 95%)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
for _ax, (_sc, _title) in zip(axes, ((scores_literal, "main.py asli (axis=0)"),
                                      (ref_scores, "1-NN exact (brute force)"),
                                      (scores_best, "IVF e-means + Triton, K=256, nprobe=4"))):
    _m, _mask = evaluate(_sc)
    _ax.imshow(_mask, cmap="viridis")
    _ax.set_title(f"{_title}\nF1 {_m['F1@TNR95']:.3f} | ROC-AUC {_m['ROC-AUC']:.3f}", fontsize=9)
    _ax.axis("off")
fig.tight_layout()
plt.show()
_agree = (evaluate(scores_best)[1] == evaluate(ref_scores)[1]).mean()
print(f"kesesuaian mask IVF dengan mask 1-NN exact: {_agree * 100:.3f}% piksel")
""")

md(r"""
Mask dari IVF praktis identik dengan mask 1-NN exact. Mask `main.py` asli berbeda karena bug `axis=0`: skornya bukan jarak ke tetangga terdekat.

## [3] Kesimpulan

- **Divide and conquer + greedy bekerja.** Partisi memory bank dengan e-means (*divide*), pemilihan `nprobe` cluster dengan centroid terdekat (*greedy*), dan pencarian exact di dalam cluster terpilih (*conquer*) mengurangi jumlah perhitungan jarak per piksel menjadi sekitar $nprobe/K$ dari brute force. Dengan $K = 256$ dan $nprobe = 4$, hanya sekitar 1,6% memory bank yang diperiksa per piksel.
- **Lebih cepat tanpa kehilangan performa.** Konfigurasi terbaik ($K = 256$, `nprobe = 4`) memproses 900.000 piksel dalam sekitar 0,22 detik. Ini sekitar 2.600× lebih cepat daripada loop `main.py` di GPU (583 detik), lebih dari 90× lebih cepat daripada brute force batch (20,5 detik), dan sekitar 15× lebih cepat daripada kernel brute force terfusi (3,4 detik). ROC-AUC (0,8414), PR-AUC, F1, dan akurasinya setara 1-NN exact, dan mask prediksinya sama untuk 99,9% piksel.
- **Mode exact juga lebih cepat.** Dengan batas bawah dari ketaksamaan segitiga, hasilnya dijamin identik dengan brute force, dan untuk $K = 256$ tetap sekitar 2× lebih cepat daripada brute force terfusi.
- **Implementasi memperbesar keunggulan kompleksitas.** IVF PyTorch sederhana sudah sekitar 7× lebih cepat daripada brute force terfusi pada $K = 256$. Kernel Triton terfusi menghilangkan overhead loop per cluster dan menambah percepatan sekitar 2,1×.
- **Pertumbuhan lebih lambat.** Analisis empiris menunjukkan waktu brute force tumbuh hampir linear terhadap $N$, sedangkan IVF tumbuh jauh lebih lambat. Keunggulan divide and conquer makin besar ketika memory bank makin besar.
- **Presisi numerik penting.** Data harus dipusatkan sebelum memakai identitas jarak float32. Tanpa itu, ROC-AUC 1-NN exact turun drastis.

## [4] Batasan

- Waktu build (0,12 detik untuk $K = 256$, 1,0 detik untuk $K = 4096$) tidak termasuk waktu query. Build hanya memakai memory bank dan cukup dilakukan sekali. Jika dihitung, waktu total $K = 256$, `nprobe = 4` menjadi sekitar 0,35 detik, masih sekitar 10× lebih cepat daripada brute force terfusi.
- Hasil approx (recall@1 < 1) bergantung pada data. Pada data lain, `nprobe` mungkin perlu dinaikkan.
- Threshold F1 dan akurasi dipilih dengan label test (TNR 95%), sama seperti `main.py`, sehingga keduanya bersifat optimistis untuk semua metode secara setara.
- Loop CPU `main.py` diukur pada 1.000 query lalu diekstrapolasi, karena menjalankan 900.000 query membutuhkan berjam-jam.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, sys.argv[1])
print("cells:", len(cells))
