# Deteksi Anomali 1-NN yang Cepat dengan Divide and Conquer dan Greedy

Tugas 1 Perancangan dan Analisis Algoritma, Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember.

**Penulis:** Benedictus Ryu Gunawan dan Jonathan Joyo Wibowo

Skor anomali setiap piksel adalah jarak ke tetangga terdekatnya di *memory bank* berisi fitur normal. Pencarian menyeluruh membandingkan 900.000 piksel dengan 337.500 vektor berdimensi 32. Proyek ini mempercepatnya dalam tiga langkah:

1. **Divide:** memory bank dipartisi menjadi `K` klaster dengan e-means.
2. **Greedy:** setiap piksel memilih `nprobe` klaster dengan centroid terdekat.
3. **Conquer:** jarak eksak dihitung hanya di klaster terpilih, dalam satu kernel GPU (Triton).

Tersedia juga mode eksak yang memangkas klaster dengan ketaksamaan segitiga. Skornya identik dengan brute force.

## Hasil

Waktu query untuk 900.000 piksel pada NVIDIA GeForce RTX 4060 Laptop (8 GB):

| Metode | Query (s) | Recall@1 | ROC-AUC | PR-AUC | F1 (TNR 95%) |
|---|---:|---:|---:|---:|---:|
| Program acuan terkoreksi, GPU | 583,103 | 1,0000 | 0,8413 | 0,5426 | 0,5221 |
| Brute force batch, GPU | 20,499 | 1,0000 | 0,8413 | 0,5426 | 0,5221 |
| Brute force terfusi (Triton) | 3,386 | 1,0000 | 0,8413 | 0,5426 | 0,5221 |
| IVF terfusi, `K=256`, eksak | 1,584 | 1,0000 | 0,8413 | 0,5426 | 0,5221 |
| **IVF terfusi, `K=256`, `nprobe=4`** | **0,222** | 0,9703 | 0,8414 | 0,5432 | 0,5228 |

Metode terpilih 15,3 kali lebih cepat daripada brute force terfusi. Pembangunan indeks memakan 0,124 s dan hanya dilakukan sekali.

![Label acuan dan mask prediksi](report/figures/mask.png)

Penjelasan lengkap ada di [laporan](report/Laporan_PAA_Tugas1.pdf) dan [notebook](report/PAA_Tugas1.ipynb).

## Struktur

```
├── run.py               # titik masuk eksperimen
├── paa/                 # pustaka: data, metrik, pengukuran waktu, e-means
│   └── methods/         # brute.py, ivf.py (PyTorch), ivf_triton.py (kernel terfusi)
├── scripts/             # validasi, analisis laporan, pembuat gambar dan notebook
├── report/              # notebook, laporan (PDF dan sumber Typst), gambar, font
├── docs/experiments.md  # catatan semua eksperimen
├── reference/           # program acuan dari dosen, tidak diubah
├── data/                # data tugas, tidak disertakan (lihat data/README.md)
└── outputs/             # hasil run; hanya results/*.json yang disimpan di repositori
```

## Menjalankan

Dibutuhkan Linux, Python 3.11 atau lebih baru, dan GPU NVIDIA dengan CUDA.

```bash
pip install -r requirements.txt
```

Letakkan tiga berkas data di `data/` sesuai [data/README.md](data/README.md). Jalankan acuan eksak terlebih dahulu, karena skornya dipakai untuk menghitung recall@1:

```bash
python run.py --method brute --run-id E02_brute_gpubatch --param impl=gpu_batch --force
python run.py --method ivf_triton --run-id E15_ivftriton_emeans_k256_p4 \
    --param K=256 --param trainer=emeans --param nprobe=4
```

Tambahkan `--param mode=exact` untuk mode eksak. Setiap `run-id` hanya boleh dipakai sekali, kecuali dengan `--force`.

Memeriksa kebenaran kernel brute force, yang akan mencetak `PASS`:

```bash
python scripts/validate_triton.py
```

Membangun ulang gambar dan laporan ([Typst](https://typst.app)), setelah notebook dieksekusi:

```bash
python scripts/report_analysis.py
python scripts/report_analysis.py extra
python scripts/make_figures.py
typst compile --root report --font-path report/fonts report/laporan.typ report/Laporan_PAA_Tugas1.pdf
```

## Atribusi

- Data dan `reference/` berasal dari dosen pengampu mata kuliah.
- e-means: Bessa dkk., [arXiv:2611.09501](https://arxiv.org/abs/2611.09501). Implementasi di `paa/emeans.py` ditulis ulang dari makalah, bukan kode resmi.
- Font TeX Gyre Termes: [GUST Font License](report/fonts/GUST-FONT-LICENSE.txt).
