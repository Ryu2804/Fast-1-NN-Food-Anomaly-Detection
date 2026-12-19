// Kompilasi dari root: typst compile --root report --font-path report/fonts report/laporan.typ
#import "template.typ": *
#let R = json("data/results.json")
#let sw(k, p) = R.sweep.find(r => r.K == k and r.P == p)

#show: laporan.with(
  judul: "Percepatan Deteksi Anomali Berbasis 1-Nearest Neighbor dengan Divide and Conquer dan Greedy pada Data AgriFood",
  penulis: ("Benedictus Ryu Gunawan", "Jonathan Joyo Wibowo"),
  afiliasi: [Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia],
  abstrak: [
    Deteksi anomali berbasis tetangga terdekat memberi skor pada setiap piksel menurut jaraknya ke kumpulan fitur normal (memory bank). Pencarian menyeluruh atas 900.000 piksel dan 337.500 vektor berdimensi 32 membutuhkan sekitar $3 times 10^11$ perhitungan jarak, sehingga program acuan memerlukan 583 detik di GPU dan diperkirakan lebih dari lima jam di CPU. Penelitian ini merancang pencarian yang menggabungkan divide and conquer dan greedy. Memory bank dipartisi menjadi $K$ klaster dengan e-means, setiap piksel secara greedy memilih $P$ klaster dengan centroid terdekat, lalu jarak eksak dihitung hanya di dalam klaster terpilih oleh satu kernel GPU terfusi. Mode eksak menambahkan batas bawah dari ketaksamaan segitiga, dan kebenarannya dibuktikan. Pada GPU NVIDIA GeForce RTX 4060 Laptop, konfigurasi $K = 256$ dan $P = 4$ menyelesaikan seluruh query dalam 0,222 detik. Waktu ini 15,3 kali lebih cepat daripada brute force terfusi dan sekitar 2.629 kali lebih cepat daripada program acuan di GPU. ROC-AUC (0,8414), PR-AUC (0,5432), dan F1 (0,5228) setara dengan 1-NN eksak (0,8413; 0,5426; 0,5221). Mode eksak membutuhkan 1,584 detik dengan skor identik. Analisis empiris menunjukkan waktu brute force tumbuh hampir linear terhadap ukuran memory bank (kemiringan log-log 0,97), sedangkan metode usulan tumbuh dengan kemiringan 0,26 pada rentang yang diuji.
  ],
  kunci: ("deteksi anomali", "k-nearest neighbor", "divide and conquer", "greedy", "inverted file index", "e-means", "analisis empiris algoritma", "GPU"),
)


= Pendahuluan <pendahuluan>

Anomali adalah data yang menyimpang dari pola data normal @chandola2009. Pada inspeksi visual, contoh anomali sering langka dan bentuknya tidak dapat didaftar sebelumnya, sedangkan data normal mudah dikumpulkan. Karena itu banyak metode hanya dilatih dengan data normal, lalu menandai bagian citra yang tidak mirip dengan data tersebut @bergmann2019. Salah satu pendekatan yang berhasil menyimpan fitur citra normal dalam sebuah memory bank dan memakai jarak ke tetangga terdekat sebagai skor anomali @cohen2020 @roth2022.

Kesederhanaan pendekatan ini dibayar saat inferensi. Setiap piksel uji harus dibandingkan dengan seluruh isi memory bank. Pada masalah yang dikaji di sini terdapat $Q = 900.000$ piksel dari citra berukuran 1000 kali 900 dan $N = 337.500$ vektor normal berdimensi $d = 32$. Pencarian menyeluruh memerlukan $Q N approx "3,04" times 10^11$ perhitungan jarak, atau sekitar $"9,72" times 10^12$ operasi kali dan tambah. Program acuan `main.py` yang dijalankan satu query per iterasi membutuhkan 583 detik di GPU laptop, dan diperkirakan lebih dari lima jam di CPU.

Percepatan pada penelitian terdahulu umumnya ditempuh dengan mengecilkan memory bank @roth2022, mengganti tetangga terdekat dengan model statistik @defard2021, atau memakai indeks hampiran umum @johnson2021. Dua cara pertama mengubah skor anomali, sedangkan cara ketiga biasanya dinilai dengan recall pencarian, bukan dengan performa deteksi anomali. Celah yang dikaji di sini adalah pencarian yang mempertahankan definisi skor 1-NN dan seluruh isi memory bank, menyediakan mode eksak yang terbukti benar, dan dinilai sekaligus dari sisi waktu, mutu pencarian, serta performa deteksi pada perangkat yang sama.

Tujuan penelitian ini adalah mengurangi waktu tersebut melalui perubahan algoritma, bukan hanya melalui implementasi yang lebih cepat. Paradigma yang dipakai adalah divide and conquer dan greedy @cormen2022. Memory bank dibagi menjadi klaster, setiap piksel memilih secara greedy beberapa klaster yang paling menjanjikan, kemudian pencarian eksak dilakukan hanya di klaster tersebut. Perbandingan dilakukan pada perangkat yang sama dengan acuan, dari sisi waktu dan performa deteksi.

Pertanyaan penelitian dirumuskan sebagai berikut.

+ Seberapa besar percepatan yang diperoleh dari divide and conquer dan greedy dibandingkan 1-NN brute force pada GPU yang sama?
+ Seberapa besar pengaruh pencarian yang tidak memeriksa seluruh memory bank terhadap performa deteksi anomali?
+ Bagaimana waktu komputasi tumbuh terhadap ukuran memory bank dan jumlah query, dan apakah sesuai dengan analisis kompleksitas?

Kontribusi laporan ini adalah sebagai berikut.

- Rancangan pencarian 1-NN dua tahap dengan mode hampiran dan mode eksak, disertai bukti kebenaran dan analisis kompleksitas (@metode).
- Implementasi kernel GPU terfusi yang menghitung jarak dan minimum berjalan tanpa menyimpan matriks jarak, serta penanganan klaster kosong.
- Acuan yang adil dan berlapis: program asli, versi terkoreksi, versi batch, dan versi terfusi, semuanya dinilai dengan metrik yang sama.
- Analisis empiris yang mencakup cacah jarak aktual, skalabilitas, dan analisis galat (@hasil dan @pembahasan).

Susunan laporan mengikuti alur penelitian ilmiah. @tinjauan membahas penelitian terkait. @metode menjelaskan data, rancangan algoritma, dan protokol pengujian. @hasil menyajikan hasil, @pembahasan membahas maknanya, dan @kesimpulan berisi kesimpulan, keterbatasan, dan penelitian lanjutan.

= Tinjauan Pustaka <tinjauan>

== Deteksi Anomali Berbasis Memory Bank

Aturan tetangga terdekat sudah lama dikenal dalam pengenalan pola @cover1967. SPADE memakai tetangga terdekat pada fitur jaringan saraf untuk melokalisasi anomali hingga tingkat piksel @cohen2020. PaDiM mengganti kumpulan fitur dengan satu distribusi Gauss per posisi dan jarak Mahalanobis, sehingga biaya inferensi tidak bergantung pada jumlah data latih @defard2021. PatchCore kembali menyimpan fitur dalam memory bank, tetapi mengecilkannya dengan pemilihan _coreset_ secara greedy @roth2022. Penelitian ini memakai skor yang sama dengan pendekatan memory bank, yaitu jarak ke satu tetangga terdekat, dan mempercepat pencariannya tanpa membuang isi memory bank.

== Pencarian Tetangga Terdekat

_KD-tree_ membagi ruang secara rekursif menurut sumbu koordinat @bentley1975. Fukunaga dan Narendra membagi data menjadi kelompok bertingkat dan memangkas kelompok dengan ketaksamaan segitiga @fukunaga1975. Gagasan pemangkasan ini menjadi dasar mode eksak pada penelitian ini. Pada dimensi tinggi, pemangkasan eksak cenderung melemah sehingga banyak metode menerima hasil hampiran @indyk1998.

_Inverted file index_ (IVF) menerapkan gagasan indeks teks pada vektor gambar @sivic2003. Vektor dikelompokkan menurut centroid, lalu query hanya memeriksa beberapa kelompok terdekat. Jégou dkk. memadukannya dengan kuantisasi produk @jegou2011, sedangkan HNSW memakai graf bertingkat yang ditelusuri secara greedy @malkov2020. Pustaka Faiss menyediakan banyak struktur tersebut @douze2024. IVF dipilih di sini karena strukturnya langsung mencerminkan divide and conquer, akses memorinya berurutan, dan mode eksaknya mudah dibuktikan.

== Komputasi Jarak pada GPU

Brute force k-NN cocok untuk GPU karena setiap jarak dapat dihitung secara independen @garcia2008. Johnson dkk. menunjukkan bahwa pencarian berskala miliaran vektor dapat dilakukan dengan IVF di GPU @johnson2021. Triton memungkinkan penulisan kernel berbasis blok dari Python @tillet2019, sehingga perhitungan jarak dan pengambilan minimum dapat digabung dalam satu kernel.

== Pelatihan Partisi

Algoritma Lloyd memperbarui penugasan dan centroid secara bergantian atas seluruh data @lloyd1982. Versi _mini-batch_ mempercepatnya dengan pembaruan dari sebagian data @sculley2010. Metode e-means memakai rata-rata bergerak eksponensial, jadwal langkah kosinus, dan pemulihan klaster mati, serta dilaporkan melampaui Lloyd 25 epoch dalam 0,7 sampai 1,6 epoch @bessa2026. Hasil ini tidak berlaku mutlak. Assylbekov memberikan dua contoh tandingan ketika resep e-means menghasilkan _loss_ akhir yang lebih tinggi daripada k-means baku dari centroid awal yang sama @assylbekov2026. Karena itu, kedua metode diuji langsung pada data penelitian ini (@trainer-hasil).

== Perbandingan Pendekatan

@tab-terkait merangkum perbedaan pendekatan yang relevan. Metode usulan mempertahankan skor 1-NN seperti SPADE dan PatchCore, memakai partisi seperti IVF, dan menambahkan pemangkasan Fukunaga dan Narendra sebagai mode eksak.

#figure(
  tabel((1.6fr, 2.2fr, 1.5fr, 2.2fr), ([Pendekatan], [Cara mengurangi biaya], [Skor 1-NN dipertahankan], [Keterbatasan utama]), (
    ([PaDiM @defard2021], [Distribusi Gauss per posisi], [Tidak], [Kehilangan struktur lokal yang tidak Gauss]),
    ([PatchCore @roth2022], [Memory bank diperkecil (_coreset_)], [Hampiran], [Sebagian fitur normal dibuang]),
    ([_KD-tree_ @bentley1975], [Pembagian ruang rekursif], [Ya], [Melemah pada dimensi tinggi]),
    ([HNSW @malkov2020], [Penelusuran graf secara greedy], [Hampiran], [Akses memori tidak berurutan]),
    ([IVF @sivic2003 @johnson2021], [Hanya klaster terdekat diperiksa], [Hampiran], [Tetangga di klaster lain dapat terlewat]),
    ([Metode usulan], [IVF dengan kernel terfusi dan batas segitiga], [Ya pada mode eksak], [Mode eksak lebih lambat daripada mode hampiran]),
  ), al: left + horizon),
  kind: table, caption: [Perbandingan Pendekatan Terkait],
) <tab-terkait>

= Bahan dan Metode <metode>

== Alur Penelitian

Alur penelitian ditunjukkan pada @fig-alur. Analisis data dilakukan lebih dahulu karena sifat numerik fitur menentukan cara menghitung jarak. Acuan 1-NN eksak ditetapkan sebelum merancang metode cepat, sehingga setiap penyimpangan dapat diukur. Implementasi yang gagal pada uji kebenaran diperbaiki terlebih dahulu dan tidak dipakai dalam perbandingan waktu.

#figure(
  fc({
    let x = 0
    let z = 8.6
    garis((x, 0), (x, -9.6))
    garis((z, 0), (z, -9.6))
    terminal(x, 0, [Mulai])
    data(x, -1.15, [Muat memory bank dan fitur uji])
    proses(x, -2.35, [Analisis data dan pemusatan terhadap rata#sym.hyph.nobreak;rata memory bank], w: 6.2, h: 0.95)
    proses(x, -3.6, [Ukur acuan 1-NN eksak: program asli, terkoreksi, batch, terfusi], w: 6.2, h: 0.95)
    konektor(x, -4.6, [A])
    proses(x, -5.55, [Rancang dan implementasikan partisi serta pencarian], w: 6.2, h: 0.95)
    keputusan(x, -7.35, [Mode eksak identik dengan acuan?], w: 5.2, h: 2.0)
    garis((x + 2.6, -7.35), (3.9, -7.35), (3.9, -9.6))
    teks(3.15, -7.13, [Tidak])
    proses(3.9, -8.5, [Perbaiki], w: 1.9, h: 0.7)
    konektor(3.9, -9.6, [A])
    teks(x + 0.12, -8.6, [Ya], a: "west")
    konektor(x, -9.6, [B])
    konektor(z, 0, [B])
    proses(z, -1.3, [Uji kombinasi K dan P: waktu, recall\@1, dan cacah jarak], w: 6.2, h: 0.95)
    proses(z, -2.75, [Pilih konfigurasi tercepat dengan recall\@1 minimal 0,97], w: 6.2, h: 0.95)
    proses(z, -4.2, [Hitung metrik deteksi dengan label uji], w: 6.2, h: 0.95)
    proses(z, -5.65, [Uji skalabilitas terhadap N dan Q], w: 6.2, h: 0.95)
    proses(z, -7.1, [Analisis rincian waktu dan galat], w: 6.2, h: 0.95)
    data(z, -8.45, [Tabel, grafik, dan mask])
    terminal(z, -9.6, [Selesai])
  }),
  caption: [Diagram alir penelitian. Semua diagram alir memakai simbol ISO 5807 @iso5807. Garis alir dibaca menurut arah baku, yaitu dari atas ke bawah dan dari kiri ke kanan, dan lingkaran berhuruf sama menyatakan titik sambung.],
) <fig-alur>

== Data dan Perumusan Masalah <data>

Data berasal dari Tugas 1 mata kuliah Perancangan dan Analisis Algoritma dan terdiri atas tiga berkas pada @tab-data. Data latih tidak berlabel dan seluruhnya dianggap normal. Label uji hanya dipakai pada tahap evaluasi, tidak pernah oleh algoritma pembangunan maupun pencarian.

#figure(
  tabel((1.7fr, 1.1fr, 0.7fr, 2fr), ([Berkas], [Ukuran], [Tipe], [Isi]), (
    ([`our_AgriFood_memory_bank.npy`], [337.500 × 32], [float32], [Fitur latih normal, tanpa label]),
    ([`our_AgriFoodall_features.npy`], [900.000 × 32], [float32], [Fitur uji, satu vektor per piksel]),
    ([`AgriFood_labels.npy`], [1000 × 900], [uint8], [Label uji, 1 berarti anomali]),
  )),
  kind: table, caption: [Data Penelitian],
) <tab-data>

Misalkan $M = {m_1, dots, m_N} subset RR^d$ adalah memory bank dan $q in RR^d$ adalah fitur sebuah piksel. Skor anomali piksel adalah jarak Euclidean ke tetangga terdekat,

$ s^*(q) = min_(1 <= i <= N) norm(q - m_i)_2. $ <eq-skor>

Piksel dinyatakan anomali jika skornya tidak kurang dari ambang $tau$. Masalah algoritmanya adalah menghitung @eq-skor untuk seluruh $Q$ piksel secepat mungkin, dengan skor yang sama atau sangat dekat dengan $s^*(q)$. Notasi utama dirangkum pada @tab-notasi.

#figure(
  tabel((0.8fr, 2.7fr, 0.8fr, 2.7fr), ([Simbol], [Arti], [Simbol], [Arti]), (
    ([$N$], [Jumlah vektor memory bank (337.500)], [$C_j$], [Himpunan anggota klaster ke-$j$]),
    ([$Q$], [Jumlah query atau piksel (900.000)], [$c_j$], [Centroid klaster ke-$j$]),
    ([$d$], [Dimensi fitur (32)], [$r_j$], [Radius klaster ke-$j$]),
    ([$K$], [Jumlah klaster], [$"LB"_j$], [Batas bawah jarak ke klaster ke-$j$]),
    ([$P$], [Jumlah klaster yang diperiksa per query], [$s^*, s_P$], [Skor eksak dan skor hampiran]),
    ([$T$], [Jumlah epoch pelatihan partisi], [$mu$], [Rata-rata memory bank]),
  ), al: (x, y) => if calc.even(x) { center + horizon } else { left + horizon }),
  kind: table, caption: [Notasi],
) <tab-notasi>

== Analisis Data Awal <eda>

Tiga sifat data menentukan rancangan metode. Pertama, seluruh vektor berkumpul pada daerah yang sangat kecil dan jauh dari titik asal. Norma baris memory bank berada antara 4,097 dan 4,127, sedangkan simpangan baku per dimensi hanya 0,0003 sampai 0,0046. Kedua, dimensi efektif data rendah. Empat komponen utama menjelaskan 97,8% variansi, delapan komponen 98,8%, dan enam belas komponen 99,5%. Struktur seperti ini menguntungkan partisi berbasis klaster karena klaster dapat dibuat rapat meskipun fiturnya berdimensi 32. Ketiga, kelas tidak seimbang. Hanya 64.098 piksel (7,12%) berlabel anomali, dan piksel tersebut membentuk tepat dua daerah terhubung.

Pada perhitungan 1-NN eksak, median skor piksel normal adalah $"0,77" times 10^(-3)$, sedangkan median skor piksel anomali $"1,46" times 10^(-3)$. Kedua sebaran masih bertumpang tindih. Tumpang tindih ini membatasi performa deteksi bahkan ketika tetangga terdekat dicari secara eksak, sehingga percepatan pencarian tidak dapat diharapkan menaikkan performa secara berarti.

== Pemusatan Data untuk Kestabilan Numerik <presisi>

Jarak antara banyak query dan banyak vektor dapat dihitung dengan satu perkalian matriks melalui identitas

$ norm(q - m)^2 = norm(q)^2 + norm(m)^2 - 2 q^top m. $ <eq-identitas>

Pada data mentah, $norm(q)^2$ dan $norm(m)^2$ bernilai sekitar 17. Jarak antarnilai float32 yang berurutan di sekitar 17 adalah $2^(-19) approx "1,9" times 10^(-6)$. Kuadrat jarak tetangga terdekat yang khas, $("7,9" times 10^(-4))^2 approx 6 times 10^(-7)$, lebih kecil daripada jarak tersebut. Hasil pengurangan karenanya kehilangan hampir semua digit bermakna. Gejala ini dikenal sebagai pembatalan katastrofik @goldberg1991 @higham2002.

Masalah ini diatasi dengan mengurangkan rata-rata memory bank $mu$, yang dihitung dalam float64, dari kedua himpunan data. Jarak tidak berubah karena

$ norm((q - mu) - (m - mu)) = norm(q - m), $ <eq-pusat>

sedangkan median norma vektor memory bank turun dari sekitar 4,1 menjadi $"7,1" times 10^(-3)$. Rata-rata hanya dihitung dari memory bank, sehingga tidak ada informasi data uji yang masuk ke tahap pembangunan. Pengaruh pemusatan diukur pada @hasil-presisi.

== Program Acuan <acuan>

Program `main.py` memproses satu query per iterasi. Pada kode yang diberikan terdapat kekeliruan sumbu:

#align(center, block(inset: 4pt, text(9.5pt, raw("distances = np.linalg.norm(memory_bank - features_test[i], axis=0)", lang: "python"))))

Dengan `axis=0`, norma dihitung sepanjang 337.500 baris sehingga hasilnya 32 nilai, satu per dimensi. Skor yang diperoleh adalah

$ s_"asli" (q) = min_(1 <= j <= d) sqrt(sum_(i=1)^N (m_(i j) - q_j)^2), $ <eq-asli>

yang bukan jarak ke tetangga terdekat. Versi terkoreksi memakai `axis=1` sehingga sesuai dengan @eq-skor. Kedua versi dilaporkan, tetapi acuan mutu adalah versi terkoreksi. Empat tingkat acuan dipakai agar percepatan tidak hanya berasal dari pembanding yang lemah.

+ *Program asli dan terkoreksi di CPU*, perulangan NumPy per query. Pencetakan `print` pada setiap iterasi dihilangkan agar waktu tidak didominasi keluaran layar.
+ *Program terkoreksi di GPU*, algoritma yang sama dengan PyTorch. Ini adalah pembanding langsung menurut ketentuan tugas, karena solusi juga berjalan di GPU.
+ *Brute force batch di GPU*, 1.024 query per perkalian matriks menurut @eq-identitas. Skornya menjadi acuan 1-NN eksak $s^*$.
+ *Brute force terfusi di GPU*, satu kernel Triton yang menghitung jarak dan minimum berjalan tanpa menulis matriks jarak. Ini adalah acuan eksak terkuat dan menjadi pembanding utama.

== Rancangan Divide and Conquer dan Greedy <rancangan>

Metode usulan terdiri atas tiga langkah konseptual yang digambarkan pada @fig-konsep.

+ *Divide.* Memory bank dipartisi satu kali menjadi $K$ klaster yang saling lepas, $M = C_1 union dots union C_K$. Setiap klaster diwakili centroid $c_j$ dan radius $r_j = max_(m in C_j) norm(m - c_j)$.
+ *Greedy.* Untuk setiap query, dipilih himpunan $cal(P)(q)$ berisi $P$ klaster dengan $norm(q - c_j)$ terkecil. Pilihan ini dibuat sekali menurut kriteria lokal dan tidak ditinjau ulang pada mode hampiran.
+ *Conquer.* Submasalah di setiap klaster terpilih diselesaikan secara eksak, kemudian hasilnya digabungkan dengan operasi minimum,

$ s_P (q) = min_(j in cal(P)(q)) min_(m in C_j) norm(q - m). $ <eq-hampiran>

Berbeda dari _merge sort_ yang rekursif, pembagian di sini satu tingkat: submasalah langsung berukuran sekitar $N\/K$ dan diselesaikan tanpa pembagian lanjutan. Operasi penggabungannya berupa minimum, yang asosiatif dan komutatif, sehingga submasalah dapat dikerjakan secara paralel dalam urutan apa pun.

#figure(
  fc({
    import cetz.draw: *
    let kl(x, y, r, n, pilih, seed) = {
      circle((x, y), radius: r, stroke: if pilih { 0.9pt + black } else { (paint: luma(120), thickness: 0.5pt, dash: "dashed") }, fill: if pilih { luma(232) } else { white })
      for i in range(n) {
        let a = i * 137.5deg + seed * 1deg
        let rr = r * 0.9 * calc.sqrt((i + 0.6) / n)
        circle((x + rr * calc.cos(a), y + rr * calc.sin(a)), radius: 0.035, fill: luma(90), stroke: none)
      }
      line((x - 0.08, y - 0.08), (x + 0.08, y + 0.08), stroke: 1.1pt); line((x - 0.08, y + 0.08), (x + 0.08, y - 0.08), stroke: 1.1pt)
    }
    kl(0, 0, 1.0, 22, true, 10)
    kl(2.5, 0.75, 1.1, 24, true, 80)
    kl(0.5, 2.5, 0.95, 18, false, 30)
    kl(4.9, 2.4, 0.9, 16, false, 55)
    kl(5.0, -0.5, 1.0, 20, false, 5)
    let q = (1.25, -0.15)
    line(q, (0, 0), stroke: 0.6pt); line(q, (2.5, 0.75), stroke: 0.6pt)
    rect((q.at(0) - 0.09, q.at(1) - 0.09), (q.at(0) + 0.09, q.at(1) + 0.09), fill: black)
    content((1.3, -0.5), $q$)
    content((0, -1.3), $C_1$); content((2.75, -0.65), $C_2$); content((-0.75, 2.5), $C_3$); content((6.05, 2.4), $C_4$); content((5.0, -1.8), $C_5$)
    content((2.6, -2.5), [(a) Pemilihan greedy dengan $P = 2$])
    // panel b
    let o = 8.4
    let q2 = (o, 0.3)
    circle(q2, radius: 1.15, stroke: (paint: black, thickness: 0.6pt, dash: "dotted"))
    rect((o - 0.09, 0.21), (o + 0.09, 0.39), fill: black)
    content((o - 0.3, 0.3), $q$)
    line(q2, (o - 0.81, 1.12), stroke: 0.6pt); circle((o - 0.81, 1.12), radius: 0.05, fill: black)
    content((o - 0.22, 0.95), $u$)
    let c = (o + 4.6, 0.3)
    circle(c, radius: 1.5, stroke: 0.9pt)
    line(q2, c, stroke: 0.6pt)
    line((c.at(0) - 0.08, 0.22), (c.at(0) + 0.08, 0.38), stroke: 1.1pt); line((c.at(0) - 0.08, 0.38), (c.at(0) + 0.08, 0.22), stroke: 1.1pt)
    content((c.at(0) + 0.35, 0.5), $c_j$)
    line((o + 3.1, 0.18), (o + 3.1, 0.42), stroke: 0.6pt)
    content((o + 3.85, 0.52), $r_j$)
    line((o, -0.75), (o + 3.1, -0.75), stroke: 0.5pt); line((o, -0.87), (o, -0.63), stroke: 0.5pt); line((o + 3.1, -0.87), (o + 3.1, -0.63), stroke: 0.5pt)
    content((o + 1.75, -1.08), $"LB"_j = norm(q - c_j) - r_j$)
    content((o + 2.3, -2.5), [(b) Pemangkasan ketika $"LB"_j >= u$])
  }),
  caption: [Konsep metode. (a) Query hanya memeriksa dua klaster dengan centroid terdekat (lingkaran terisi), sedangkan klaster lain dilewati. (b) Klaster $C_j$ tidak mungkin memuat vektor yang lebih dekat daripada jarak terbaik sementara $u$, sehingga aman dilewati.],
) <fig-konsep>

== Pembangunan Indeks dengan e-means <build>

Partisi dilatih dengan e-means @bessa2026. Untuk setiap batch, metode ini memperbarui jumlah anggota $N_j$ dan jumlah vektor $S_j$ sebagai rata-rata bergerak eksponensial,

$ N_j = (1 - alpha_t) N_j + alpha_t n_j, quad S_j = (1 - alpha_t) S_j + alpha_t sum_(x in B_t, a(x) = j) x, quad c_j = S_j / N_j, $ <eq-ema>

dengan $n_j$ jumlah anggota batch $B_t$ yang ditugaskan ke klaster $j$. Besar langkah mengikuti jadwal kosinus

$ alpha_t = alpha_0 (epsilon + (1 - epsilon) (1 + cos(pi t \/ L)) / 2), quad epsilon = "0,1", $ <eq-kosinus>

dengan $L$ jumlah seluruh langkah. Ukuran batch dan $alpha_0$ diperoleh dari aturan skala pada makalah asal, bukan dari pencarian parameter. Untuk $K = 256$ dan tiga epoch, aturan tersebut menghasilkan batch 16.384 dan $alpha_0 = 1$, sehingga pelatihan hanya terdiri atas 63 langkah. Setiap lima langkah, klaster yang hampir tidak berguna dipindahkan dengan memecah klaster lain di sepanjang sumbu terpanjangnya. Pada epoch terakhir pemulihan ini dimatikan, dan centroid akhir dihitung sebagai rata-rata eksak dari penugasan epoch tersebut. Implementasi ditulis ulang dari uraian makalah.

Setelah centroid diperoleh, vektor diurutkan menurut klaster dan disimpan berdampingan dengan tabel posisi awal, yaitu tata letak _compressed sparse row_ (CSR). Anggota klaster $j$ menempati baris $o_j$ sampai $o_(j+1) - 1$, sehingga pencarian dalam klaster membaca memori secara berurutan. Radius dihitung dalam float64 dan dibulatkan ke atas agar tetap menjadi batas atas yang sah setelah diubah ke float32. Prosesnya dirangkum pada Algoritma 1.

#algoritma([Pembangunan indeks (divide)], [memory bank terpusat $M$, jumlah klaster $K$, jumlah epoch $T$], [centroid $c$, radius $r$, anggota terurut $M'$, posisi awal $o$], (
  (0, [tentukan ukuran batch $B$ dan $alpha_0$ dari aturan skala; pilih $K$ vektor acak sebagai centroid awal]),
  (0, [*untuk* epoch $e = 1$ sampai $T$ *lakukan*]),
  (1, [*untuk* setiap batch $B_t$ dari permutasi acak $M$ *lakukan*]),
  (2, [tugaskan setiap $x in B_t$ ke centroid terdekat]),
  (2, [perbarui $N_j$, $S_j$, dan $c_j$ menurut @eq-ema dan @eq-kosinus]),
  (2, [*jika* $e < T$ dan langkah kelipatan lima *maka* pulihkan klaster mati]),
  (0, [$c_j$ = rata-rata eksak anggota klaster $j$ dari penugasan epoch terakhir]),
  (0, [tugaskan setiap $m in M$ ke centroid terdekat; urutkan $M$ menurut klaster menjadi $M'$; hitung $o$]),
  (0, [$r_j = max_(m in C_j) norm(m - c_j)$, dibulatkan ke atas]),
  (0, [*kembalikan* $(c, r, M', o)$]),
))

== Pencarian Dua Mode <cari>

Pencarian dijelaskan pada Algoritma 2 dan @fig-query. Baris 1 sampai 6 adalah mode hampiran. Mode eksak menambahkan baris 7 sampai 9, yang memeriksa klaster lain hanya jika klaster itu masih mungkin memuat tetangga yang lebih dekat.

#algoritma([Pencarian skor anomali (greedy dan conquer)], [query terpusat $q$, indeks $(c, r, M', o)$, jumlah klaster $P$, mode], [skor anomali $q$], (
  (0, [hitung $norm(q - c_j)$ untuk $j = 1, dots, K$]),
  (0, [$cal(P)$ = indeks $P$ centroid dengan jarak terkecil #h(1fr) (pilihan greedy)]),
  (0, [$u = infinity$]),
  (0, [*untuk* setiap $j in cal(P)$ *lakukan* #h(1fr) (conquer)]),
  (1, [$u = min(u, min_(m in C_j) norm(q - m))$]),
  (0, [*jika* $u = infinity$ *maka* $u$ = hasil brute force atas $M'$ #h(1fr) (fallback)]),
  (0, [*jika* mode eksak *maka*]),
  (1, [*untuk* setiap $j in.not cal(P)$ dengan $max(0, norm(q - c_j) - r_j) < u$ *lakukan*]),
  (2, [$u = min(u, min_(m in C_j) norm(q - m))$]),
  (0, [*kembalikan* $u$]),
))

Pada implementasi batch, fallback diperiksa satu kali di akhir (@fig-query). Urutan ini setara, karena pada mode eksak nilai $u = infinity$ membuat semua klaster lain diperiksa.

#figure(
  fc({
    let x = 0
    let z = 8.2
    garis((x, 0), (x, -9.6))
    terminal(x, 0, [Mulai])
    data(x, -1.1, [Fitur uji terpusat, indeks, $P$, mode], w: 6.2)
    proses(x, -2.3, [Salin fitur uji ke GPU, hitung $norm(q)^2$], w: 6.2, h: 0.75)
    proses(x, -3.5, [Hitung jarak ke $K$ centroid], w: 6.2, h: 0.75)
    proses(x, -4.7, [Pilih $P$ klaster dengan centroid terdekat (greedy)], w: 6.2, h: 0.85)
    proses(x, -6.0, [Urutkan pasangan query dan klaster, potong menjadi tile berisi maksimal 64 query], w: 6.2, h: 0.95)
    proses(x, -7.4, [Kernel terfusi: hitung jarak dalam klaster dan gabungkan minimum (conquer)], w: 6.2, h: 0.95)
    konektor(x, -9.6, [C])
    garis((z, 0), (z, -9.6))
    konektor(z, 0, [C])
    keputusan(z, -1.4, [Mode eksak?], w: 3.4, h: 1.3)
    garis((z + 1.7, -1.4), (z + 3.4, -1.4), (z + 3.4, -4.25), (z, -4.25))
    teks(z + 2.1, -1.2, [Ya])
    teks(z + 0.12, -2.25, [Tidak], a: "west")
    proses(z + 3.4, -2.35, [Cari klaster dengan $"LB"_j < u$], w: 3.4, h: 0.9)
    proses(z + 3.4, -3.5, [Kernel terfusi atas klaster itu], w: 3.4, h: 0.9)
    titik(z, -4.25)
    keputusan(z, -5.3, [Ada skor tak hingga?], w: 3.8, h: 1.5)
    garis((z + 1.9, -5.3), (z + 3.4, -5.3), (z + 3.4, -7.3), (z, -7.3))
    teks(z + 2.3, -5.1, [Ya])
    teks(z + 0.12, -6.2, [Tidak], a: "west")
    proses(z + 3.4, -6.35, [Brute force untuk query itu], w: 3.4, h: 0.9)
    titik(z, -7.3)
    data(z, -8.35, [Akar kuadrat, salin skor ke CPU], w: 5.2, h: 0.75)
    terminal(z, -9.6, [Selesai])
  }),
  caption: [Diagram alir pencarian. Titik hitam menandai penggabungan cabang ke alur utama.],
) <fig-query>

== Kebenaran Algoritma <bukti>

#proposisi[Untuk setiap $P >= 1$ dengan sedikitnya satu klaster terpilih yang tidak kosong, $s_P (q) >= s^*(q)$. Kesamaan terjadi jika dan hanya jika salah satu tetangga terdekat $q$ berada di klaster yang dipilih.]
#bukti[Minimum pada @eq-hampiran diambil atas himpunan bagian dari $M$, sehingga tidak mungkin lebih kecil daripada minimum atas $M$. Keduanya sama tepat ketika himpunan bagian itu memuat sebuah vektor yang mencapai minimum.]

Akibatnya, galat mode hampiran selalu satu arah: skor tidak pernah lebih kecil daripada nilai eksak. Pilihan greedy sendiri tidak menjamin hasil optimal. Sebagai contoh satu dimensi, ambil $C_1 = {0, 1}$ dengan $c_1 = "0,5"$, $C_2 = {3, 9}$ dengan $c_2 = 6$, dan $q = "2,9"$. Karena $|q - c_1| = "2,4"$ lebih kecil daripada $|q - c_2| = "3,1"$, pilihan greedy dengan $P = 1$ jatuh pada $C_1$ dan menghasilkan jarak 1,9. Tetangga terdekat sebenarnya adalah 3 dengan jarak 0,1. Mode eksak memperbaiki kasus ini karena $"LB"_2 = "3,1" - 3 = "0,1" < "1,9"$, sehingga $C_2$ tetap diperiksa.

#proposisi[Untuk setiap $m in C_j$ berlaku $norm(q - m) >= "LB"_j = max(0, norm(q - c_j) - r_j)$.]
#bukti[Menurut ketaksamaan segitiga, $norm(q - c_j) <= norm(q - m) + norm(m - c_j) <= norm(q - m) + r_j$. Karena itu $norm(q - m) >= norm(q - c_j) - r_j$, dan jarak tidak pernah negatif.]

#proposisi(label: "Teorema")[Mode eksak pada Algoritma 2 mengembalikan $s^*(q)$.]
#bukti[Misalkan $u_0$ adalah nilai $u$ setelah baris 6, dan $m^*$ adalah tetangga terdekat $q$ di klaster $C_(j^*)$. Jika $j^* in cal(P)$, maka $u_0 = s^*(q)$. Jika $j^* in.not cal(P)$ dan $"LB"_(j^*) < u_0$, klaster itu belum boleh dipangkas pada awal baris 8. Selama $u > s^*(q)$, syarat $"LB"_(j^*) <= s^*(q) < u$ tetap terpenuhi sehingga $C_(j^*)$ diperiksa, kecuali $u$ sudah mencapai $s^*(q)$ lebih dahulu. Jika $"LB"_(j^*) >= u_0$, maka $s^*(q) >= "LB"_(j^*) >= u_0 >= s^*(q)$, sehingga $u_0 = s^*(q)$. Pada semua kasus hasil akhirnya $s^*(q)$.]

Implementasi memakai $u_0$ yang tetap untuk menentukan seluruh klaster kandidat dalam satu putaran. Hasilnya tetap benar, sebab $u$ hanya dapat mengecil dan kandidat menurut $u_0$ mencakup semua kandidat menurut nilai $u$ yang lebih kecil. Bukti di atas berlaku untuk aritmetika riil. Pada implementasi float32, batas bawah dikurangi margin $10^(-6)$ agar galat pembulatan tidak menyebabkan pemangkasan yang keliru, kemudian kesamaannya diperiksa secara empiris untuk seluruh piksel (@hasil-kebenaran).

== Analisis Kompleksitas <kompleksitas>

Brute force menghitung $N$ jarak untuk setiap query. Metode usulan menghitung $K$ jarak ke centroid ditambah jarak ke anggota klaster terpilih. Jika ukuran klaster seragam, waktunya

$ T_"IVF" (Q, N) = O(Q K d + Q P N / K d). $ <eq-kompleks>

Pembagian ini menguntungkan selama $K + P N \/ K$ jauh lebih kecil daripada $N$. Suku pertama naik terhadap $K$, sedangkan suku kedua turun. Dengan biaya nyata per jarak yang berbeda, yaitu $alpha$ untuk jarak ke centroid dan $beta$ untuk jarak di dalam klaster, waktu dapat dimodelkan sebagai

$ T(K) = T_0 + Q (alpha K + beta b P N / K), quad K_"opt" = sqrt((beta b P N) / alpha), $ <eq-model>

dengan $T_0$ biaya tetap dan $b >= 1$ faktor yang muncul karena ukuran klaster tidak seragam. Nilai $K_"opt"$ diperoleh dengan menyamakan turunan terhadap $K$ dengan nol. Jika $K$ dipilih sebanding dengan $sqrt(P N)$, waktu query menjadi $O(Q d sqrt(P N))$, yaitu sublinear terhadap $N$. Ringkasannya ada pada @tab-kompleks. Pada kasus terburuk mode eksak tidak memangkas satu klaster pun, sehingga kembali ke $O(Q N d)$ ditambah biaya centroid.

#figure(
  tabel((1.5fr, 1.2fr, 2.1fr, 1.6fr), ([Metode], [Pembangunan], [Waktu query], [Memori tambahan query]), (
    ([Program acuan], [tidak ada], [$O(Q N d)$], [$O(N d)$]),
    ([Brute force batch], [$O(N d)$], [$O(Q N d)$], [$O(B_q N)$]),
    ([Brute force terfusi], [$O(N d)$], [$O(Q N d)$], [$O(1)$ per program]),
    ([IVF hampiran], [$O(T N K d)$], [$O(Q K d + Q P (N\/K) d)$], [$O(Q P + B_c K)$]),
    ([IVF eksak], [$O(T N K d)$], [$O(Q K d + sum_q |V(q)| d)$, terburuk $O(Q N d)$], [$O(Q P + B_c K + E)$]),
  )),
  kind: table, caption: [Kompleksitas Metode],
) <tab-kompleks>

Pada @tab-kompleks, $B_q$ dan $B_c$ adalah ukuran blok query, $V(q)$ adalah himpunan vektor yang diperiksa untuk $q$, dan $E$ adalah jumlah pasangan query dan klaster tambahan dalam satu blok. Masukan, keluaran, dan indeks tidak dihitung sebagai memori tambahan. Biaya pengurutan pasangan adalah $O(Q P)$ dengan _radix sort_ atau $O(Q P log(Q P))$ dengan pengurutan perbandingan. Pada ukuran yang diuji biayanya kecil (@hasil-fase).

== Implementasi Kernel Terfusi <kernel>

Implementasi IVF yang langsung di PyTorch melakukan perulangan Python atas klaster dan meluncurkan beberapa kernel kecil per klaster. Versi terfusi menghilangkan perulangan itu dengan tiga keputusan rancangan.

+ *Pengelompokan menurut klaster.* Seluruh $Q P$ pasangan query dan klaster diurutkan menurut klaster, lalu dipotong menjadi tile berisi maksimal 64 query. Semua query dalam satu tile memeriksa klaster yang sama.
+ *Jarak dan minimum dalam satu kernel.* Setiap program GPU memuat satu tile, membaca anggota klaster per blok 64 vektor, menghitung $norm(m)^2 - 2 q^top m$, dan hanya menyimpan minimum berjalan. Suku $norm(q)^2$ ditambahkan setelah minimum karena nilainya tetap untuk satu query. Perkalian memakai presisi float32 IEEE penuh, tanpa mode TF32 yang memotong mantisa.
+ *Penggabungan atomik.* Beberapa program dapat memproses query yang sama untuk klaster berbeda. Hasilnya digabung dengan `atomic_min` pada pola bit int32. Cara ini sah karena kuadrat jarak tidak negatif, dan untuk nilai float32 tidak negatif urutan pola bitnya sama dengan urutan nilainya.

Klaster kosong dapat muncul setelah pelatihan. Jika semua klaster terpilih suatu query kosong, skornya tetap tak hingga dan query itu dihitung ulang dengan brute force. Kasus ini ditemukan saat pengujian pada $K = 4096$, dan penanganannya menjadi bagian dari algoritma akhir.

== Protokol Pengujian <protokol>

*Perangkat.* Semua pengukuran dilakukan pada satu laptop dengan GPU NVIDIA GeForce RTX 4060 Laptop (memori 8 GB) dan prosesor Intel Core i5-13500HX (20 _thread_). Perangkat lunaknya adalah Python 3.13.13, NumPy 2.5.0, PyTorch 2.12.1 dengan CUDA 13.0, dan Triton 3.7.1.

*Waktu.* Pemuatan berkas, pemusatan data, dan perhitungan metrik tidak diukur. Waktu query mencakup penyalinan fitur uji ke GPU dan penyalinan skor ke CPU. Waktu pembangunan indeks dicatat terpisah karena hanya bergantung pada memory bank dan cukup dilakukan sekali. Setiap pengukuran didahului satu pemanasan, kemudian diambil median dari tiga pengulangan dengan sinkronisasi GPU sebelum pembacaan jam. Ada dua pengecualian. Program acuan di GPU dijalankan penuh satu kali setelah pemanasan karena durasinya hampir sepuluh menit. Program acuan di CPU diukur pada 1.000 query acak, lalu diekstrapolasi secara linear dan ditandai sebagai estimasi.

*Kombinasi parameter.* Pengujian utama mencakup $K in {256, 1024, 4096}$ dan $P in {1, 2, 4, 8, 16}$ serta mode eksak. Pengujian tambahan dengan protokol dan kode yang sama mencakup $K in {32, 64, 128, 512}$ untuk memastikan konfigurasi terpilih bukan sekadar nilai terkecil yang diuji. Pengujian tambahan juga mencatat cacah jarak, rincian fase, memori puncak, dan analisis galat. Semua bilangan acak memakai benih 0.

*Performa deteksi.* Definisi metrik sama dengan `main.py`. ROC-AUC mengukur kemampuan mengurutkan piksel anomali di atas piksel normal @fawcett2006. PR-AUC lebih peka pada kelas yang tidak seimbang @davis2006, dan nilai acaknya di sini sekitar 0,07. F1 dan akurasi dihitung pada ambang terbesar dengan FPR tidak lebih dari 5%, atau TNR 95%. Mutu pencarian diukur dengan recall\@1, yaitu proporsi piksel yang skornya sama dengan acuan eksak dalam toleransi $10^(-3) s^* + 10^(-7)$.

*Pemilihan konfigurasi.* Konfigurasi dipilih sebagai yang tercepat dengan recall\@1 minimal 0,97. Kriteria ini tidak memakai label uji, sehingga pemilihan $K$ dan $P$ tidak disesuaikan dengan metrik deteksi.

= Hasil <hasil>

== Pengaruh Pemusatan Data <hasil-presisi>

@tab-presisi membandingkan perhitungan @eq-identitas dalam float32 sebelum dan sesudah pemusatan. Galat dihitung terhadap jarak float64 langsung pada 2.000 piksel acak.

#figure(
  tabel((1.4fr, 1.2fr, 1.2fr, 1fr), ([Data], [Galat relatif median], [Skor bernilai nol], [ROC-AUC]), (
    ([Mentah], [$"1,00"$], [98,05%], [0,6089]),
    ([Dipusatkan], [$"2,82" times 10^(-6)$], [0,00%], [0,8413]),
  )),
  kind: table, caption: [Pengaruh Pemusatan pada 1-NN dengan Float32],
) <tab-presisi>

Tanpa pemusatan, 98,05% skor runtuh menjadi nol dan ROC-AUC turun ke 0,6089 meskipun algoritmanya sama. Pemusatan memulihkan ROC-AUC ke 0,8413. Karena itu semua metode yang memakai @eq-identitas dijalankan pada data terpusat.

== Kinerja Program Acuan <hasil-acuan>

#let b(n) = R.base.find(r => r.name.starts-with(n)).query
#let tf = b("brute force Triton")
#let mg = b("main.py di GPU")
Waktu semua acuan disajikan bersama metode usulan pada @tab-utama. Program asli menghasilkan ROC-AUC 0,7186 dan PR-AUC 0,2382, jauh di bawah versi terkoreksi (0,8413 dan 0,5426), karena skornya bukan jarak ke tetangga terdekat. Terhadap acuan eksak, selisih skor maksimum versi per query adalah $"1,34" times 10^(-7)$ dan versi terfusi $"4,14" times 10^(-8)$.

Metrik versi terkoreksi di CPU tidak dihitung dari 1.000 query, tetapi mengikuti acuan eksak karena definisi skornya sama. Estimasi waktu versi asli dan terkoreksi di CPU masing-masing 5,6 dan 5,9 jam. Seluruh versi GPU tetap memiliki kompleksitas $O(Q N d)$. Percepatan 172,2 kali dari versi per query ke versi terfusi sepenuhnya berasal dari implementasi. Versi terfusi inilah yang menjadi pembanding untuk menilai pengaruh perubahan algoritma.

== Kebenaran Implementasi <hasil-kebenaran>

Mode eksak dengan $K = 256$ diuji pada seluruh 900.000 piksel. Recall\@1 bernilai 1 dan selisih maksimum terhadap acuan adalah nol, sesuai dengan Teorema 3. Pada mode hampiran dengan $P = 4$, tidak ada satu piksel pun yang skornya lebih kecil daripada acuan di luar toleransi, sesuai dengan Proposisi 1. Selisih terbesarnya $"1,85" times 10^(-3)$.

== Perbandingan e-means dan Lloyd <trainer-hasil>

@tab-trainer menunjukkan bahwa e-means dengan tiga epoch mencapai rata-rata kuadrat jarak (MSE) yang lebih rendah daripada Lloyd dengan 25 iterasi, dalam waktu 2,5 kali lebih singkat pada $K = 256$ dan 3,0 kali lebih singkat pada $K = 1024$. Menambah epoch dari tiga menjadi lima hampir tidak mengubah MSE.

#figure(
  tabel((1.8fr, 1fr, 1.2fr, 1fr, 1.2fr), ([Metode pelatihan], [Waktu (s), $K = 256$], [MSE ($times 10^(-7)$), $K = 256$], [Waktu (s), $K = 1024$], [MSE ($times 10^(-7)$), $K = 1024$]), (
    ([Lloyd, 5 iterasi], [0,053], [9,727], [0,186], [7,538]),
    ([Lloyd, 25 iterasi], [0,255], [9,391], [0,919], [7,377]),
    ([e-means, 3 epoch], [0,101], [9,041], [0,304], [7,164]),
    ([e-means, 5 epoch], [0,166], [8,993], [0,509], [7,170]),
  )),
  kind: table, caption: [Waktu Pelatihan dan Mutu Partisi],
) <tab-trainer>

Partisi yang lebih rapat berdampak kecil tetapi searah pada pencarian. Pada empat kombinasi yang diuji ($K$ sebesar 256 dan 1024, $P$ sebesar 2 dan 4), recall\@1 e-means lebih tinggi 0,6 sampai 0,8 poin persentase, misalnya 0,9703 dibandingkan 0,9644 pada $K = 256$ dan $P = 4$. Selisih ROC-AUC hanya sekitar 0,0002 atau kurang. Jadi, e-means terutama menguntungkan waktu pembangunan, bukan performa deteksi.

== Pengaruh K dan P <hasil-sweep>

@tab-sweep menyajikan hasil pengujian utama. Menambah $P$ menaikkan waktu, dan menaikkan recall\@1 hingga mendekati atau mencapai 1. Untuk batas recall\@1 minimal 0,97, konfigurasi tercepat adalah $K = 256$ dan $P = 4$ dengan 0,222 detik dan recall\@1 0,9703. Pembanding terdekat yang memenuhi batas itu adalah $K = 1024$ dan $P = 8$ (0,314 detik), $K = 512$ dan $P = 8$ (0,315 detik), serta $K = 128$ dan $P = 4$ (0,331 detik). Hasil $K = 128$ dan $K = 512$ berasal dari pengujian tambahan. Karena pada batas tersebut $K$ yang lebih kecil maupun lebih besar sama-sama lebih lambat, $K = 256$ merupakan titik optimum di dalam rentang uji, bukan di tepinya.

Dibandingkan acuan, ROC-AUC berubah paling besar 0,0029, yaitu pada $K = 4096$ dan $P = 1$ ketika hanya 41% tetangga terdekat ditemukan.

#figure(
  tabel((0.7fr, 0.7fr, 1fr, 1fr, 1fr, 1.2fr, 1fr, 1fr, 1fr), ([$K$], [$P$], [Bangun (s)], [Query (s)], [Percepatan], [Vektor diperiksa], [Recall\@1], [ROC-AUC], [PR-AUC]),
    (256, 1024, 4096).map(k => ("1", "2", "4", "8", "16", "exact").map(p => {
      let r = sw(k, p)
      let w = if k == 256 and p == "4" { strong } else { x => x }
      (w[#k], w(if p == "exact" [eksak] else [#p]), w(fmt(r.build, 3)), w(fmt(r.query, 3)), w(fmt(r.x_tri, 2)), w[#fmt(r.scanned / 3375, 2)%], w(fmt(r.recall, 4)), w(fmt(r.roc, 4)), w(fmt(r.pr, 4)))
    })).flatten().chunks(9), al: center + horizon),
  kind: table, caption: [Hasil Pengujian Utama. Percepatan Relatif terhadap Brute Force Terfusi, dan Vektor Diperiksa dalam Persen Memory Bank],
) <tab-sweep>

== Perbandingan Keseluruhan <hasil-utama>

@tab-utama membandingkan metode usulan dengan seluruh acuan. Konfigurasi terpilih menyelesaikan query 2.628,8 kali lebih cepat daripada program acuan di GPU, 92,4 kali lebih cepat daripada brute force batch, dan 15,3 kali lebih cepat daripada brute force terfusi. Laju pemrosesannya sekitar 4,06 juta piksel per detik. Jika waktu pembangunan 0,124 detik ikut dihitung, totalnya 0,346 detik, atau masih 9,8 kali lebih cepat daripada brute force terfusi.

#let baris(nama, r, k) = (nama, if r.build > 0 { fmt(r.build, 3) } else [tidak ada], fmt(r.query, 3), fmt(r.x_main, 1), fmt(r.x_tri, 2), ..k)
#let bb(n) = R.base.find(r => r.name.ends-with(n))
#figure(
  tabel((2.3fr, 0.9fr, 0.9fr, 1.1fr, 1.1fr, 0.9fr, 0.9fr, 0.8fr, 0.9fr), ([Metode], [Bangun (s)], [Query (s)], [Terhadap acuan GPU], [Terhadap terfusi], [Recall\@1], [ROC-AUC], [F1], [Akurasi]), (
    ([Program asli, CPU], [tidak ada], [20.134 (est.)], [0,03], [0,0002], [tidak ada], [0,7186], [0,3241], [0,9051]),
    ([Program terkoreksi, CPU], [tidak ada], [21.248 (est.)], [0,03], [0,0002], [1,0000], [0,8413], [0,5221], [0,9239]),
    baris([Program terkoreksi, GPU], bb("(loop per query)"), ([1,0000], [0,8413], [0,5221], [0,9239])),
    baris([Brute force batch], bb("batch GPU"), ([1,0000], [0,8413], [0,5221], [0,9239])),
    baris([Brute force terfusi], bb("Triton terfusi"), ([1,0000], [0,8413], [0,5221], [0,9239])),
    baris([IVF terfusi, $K = 256$, eksak], bb("K=256, nprobe=exact"), ([1,0000], [0,8413], [0,5221], [0,9239])),
    baris([IVF terfusi, $K = 256$, $P = 8$], bb("Triton K=256, nprobe=8"), ([0,9964], [0,8414], [0,5223], [0,9239])),
    baris([IVF terfusi, $K = 256$, $P = 4$], bb("Triton K=256, nprobe=4"), ([0,9703], [0,8414], [0,5228], [0,9240])).map(strong),
  )),
  kind: table, caption: [Perbandingan Seluruh Metode. Dua Kolom Percepatan Memakai Waktu Query],
) <tab-utama>

Kestabilan waktu diperiksa dengan sepuluh pengulangan terpisah. Waktu IVF terpilih berkisar 0,222 sampai 0,234 detik (median 0,228; simpangan baku 0,005), sedangkan brute force terfusi 3,384 sampai 3,390 detik (median 3,385; simpangan baku 0,002). Dengan median tersebut percepatannya 14,8 kali. Pada pasangan waktu yang paling merugikan pun percepatannya masih 14,5 kali.

== Performa Deteksi dan Mask <hasil-mask>

Mask hasil deteksi pada TNR 95% ditampilkan pada @fig-mask. Mask IVF dan mask 1-NN eksak sama pada 99,891% piksel. Dari 980 piksel yang berbeda, 181 berlabel anomali dan 799 berlabel normal. Pada ambang itu, IVF menemukan 37.474 piksel anomali (58,5%) dengan 41.792 positif palsu, sedangkan 1-NN eksak menemukan 37.409 (58,4%) dengan 41.791 positif palsu. Keduanya menandai struktur berbentuk jaring di dua daerah anomali serta beberapa objek kecil di luar label sebagai positif palsu.

#figure(image("figures/mask.png", width: 100%), caption: [Label acuan dan mask prediksi pada TNR 95%. Warna hitam menyatakan anomali.]) <fig-mask>

== Cacah Jarak dan Rincian Waktu <hasil-fase>

Jika ukuran klaster seragam, $P\/K = 4\/256$ berarti 1,56% memory bank diperiksa. Cacah aktual pada konfigurasi terpilih adalah rata-rata 6.399 vektor per query, atau 1,90%. Selisih ini berasal dari faktor $b = "1,21"$ pada @eq-model: klaster besar lebih sering dipilih karena terletak di daerah padat yang juga padat query. Ukuran klaster berkisar 103 sampai 3.034 anggota dengan median 1.322,5. Ditambah 256 jarak ke centroid, setiap query memerlukan 6.655 perhitungan jarak, atau 50,7 kali lebih sedikit daripada brute force.

Waktu query juga diukur per fase. Pengukuran ini menambahkan sinkronisasi GPU di antara fase, dan jumlahnya tetap 222 milidetik untuk konfigurasi terpilih. Kernel pencarian memakan 125 milidetik (56%), pemilihan centroid 70 milidetik (31%), penyalinan data ke GPU 20 milidetik (9%), serta pengurutan dan pembentukan tile 6 milidetik (3%). Ketika $K$ naik menjadi 4096, pemilihan centroid mengambil 586 dari 625 milidetik (94%) pada $P = 4$, sehingga pencarian dalam klaster yang sangat murah tidak lagi berarti.

Memori GPU puncak, termasuk data masukan, adalah 1.483 MiB untuk brute force batch, 165 MiB untuk brute force terfusi, 361 MiB untuk IVF terpilih, dan 745 MiB untuk mode eksak. Kernel terfusi menghemat memori karena matriks jarak tidak pernah disimpan. IVF memerlukan memori lebih besar daripada brute force terfusi untuk matriks jarak ke centroid dan daftar pasangan.

== Skalabilitas <hasil-skala>

Pertumbuhan waktu diukur dengan subsampel acak memory bank dari $N\/16$ sampai $N$ dan subsampel query dari $Q\/16$ sampai $Q$, dengan $P = 4$. @fig-skala memuat hasilnya. Kemiringan pada grafik log-log menaksir pangkat pertumbuhan.

#figure(image("figures/skala.svg", width: 98%), caption: [Waktu query terhadap (a) ukuran memory bank dan (b) jumlah query. Angka dalam kurung adalah kemiringan garis regresi log-log.]) <fig-skala>

Brute force tumbuh dengan kemiringan 0,97 terhadap $N$, sesuai dengan $O(Q N d)$. IVF dengan $K = 256$ tumbuh dengan kemiringan 0,26, dan IVF dengan $K$ sebanding $N$ dengan kemiringan 0,09. Percepatan terhadap brute force melebar dari 2,1 kali pada $N\/16$ menjadi 15,1 kali pada $N$ penuh. Terhadap $Q$, brute force dan IVF tumbuh hampir linear, masing-masing dengan kemiringan 0,97 dan 0,95, karena setiap piksel diproses secara independen.

== Analisis Galat <hasil-galat>

Pada konfigurasi terpilih, 26.756 piksel (2,97%) tidak memperoleh tetangga terdekat yang sebenarnya. Penggantinya hampir sama dekat: median kelebihan jaraknya 3,1% dan persentil ke-95 sebesar 13,3%. Kasus terburuk mencapai 58,6%. Korelasi Pearson antara skor hampiran dan skor eksak adalah 0,9996.

Galat tidak tersebar merata. Proporsi tetangga terlewat naik dari 0,9% pada piksel di desil skor terendah menjadi 5,2% pada desil tertinggi. Sejalan dengan itu, recall\@1 piksel normal adalah 0,9725, sedangkan piksel anomali 0,9411.

= Pembahasan <pembahasan>

== Sumber Percepatan

Percepatan total 2.628,8 kali perlu diuraikan agar tidak seluruhnya dianggap sebagai hasil perubahan algoritma. Secara berurutan, pengubahan dari per query menjadi batch memberi faktor 28,4, kernel terfusi 6,1, perpindahan dari brute force ke IVF PyTorch 7,3, dan kernel IVF terfusi 2,1. Faktor ketiga adalah perubahan algoritma, sedangkan tiga lainnya adalah implementasi.

Perbandingan yang paling adil untuk menilai divide and conquer dan greedy adalah antara dua kernel terfusi, yaitu 15,3 kali (hasil kali dua faktor terakhir). Angka 2.628,8 kali menjawab ketentuan tugas, tetapi mencampur pengaruh algoritma dengan pemanfaatan GPU yang lebih baik. IVF PyTorch membutuhkan 0,464 detik, yaitu sudah 7,3 kali lebih cepat daripada brute force terfusi walaupun masih memakai perulangan Python. Ini menunjukkan bahwa pengurangan jumlah jarak tetap terasa pada implementasi yang sederhana.

Pengurangan jarak sebesar 50,7 kali tidak langsung menjadi percepatan 50,7 kali karena dua hal. Pertama, 44% waktu berada di luar kernel pencarian. Kedua, biaya per jarak di dalam kernel IVF adalah $beta = "2,17" times 10^(-11)$ detik, sekitar 1,9 kali biaya pada brute force terfusi ($"1,11" times 10^(-11)$ detik). Penyebab yang mungkin adalah tile yang lebih kecil, pembacaan query yang tidak berurutan, dan operasi atomik, tetapi ketiganya tidak diukur secara terpisah.

== Pemilihan Jumlah Klaster

Model biaya pada @eq-model menjelaskan mengapa $K$ yang besar tidak menguntungkan. Dari rincian fase diperoleh $alpha = "2,08" times 10^(-10)$ detik, yaitu sekitar 9,6 kali $beta$. Jarak ke centroid lebih mahal karena matriks $Q times K$ ditulis ke memori lalu dibaca lagi untuk memilih $P$ nilai terkecil. Dengan $P = 4$ dan $b = "1,21"$, model memberikan $K_"opt" approx 413$. Nilai ini berada di antara dua konfigurasi tercepat pada $P = 4$, yaitu $K = 256$ (0,222 detik) dan $K = 512$ (0,244 detik). Optimumnya landai, dan model ini sederhana karena menganggap $alpha$ tetap. Pada recall\@1 yang setara, $K$ yang lebih kecil makin diuntungkan karena setiap klaster mencakup daerah yang lebih luas.

== Mengapa Performa Deteksi Bertahan

Recall\@1 sebesar 0,970 tidak menurunkan ROC-AUC karena ROC-AUC hanya bergantung pada urutan skor. Galat hampiran selalu menaikkan skor (Proposisi 1), besarnya umumnya beberapa persen, dan lebih sering terjadi pada skor yang memang sudah tinggi. Kenaikan seperti itu jarang membalik urutan antara piksel normal dan anomali.

Pada beberapa konfigurasi, metrik hampiran bahkan sedikit di atas nilai eksak, misalnya PR-AUC 0,5432 dibandingkan 0,5426. Selisih ini tidak boleh dibaca sebagai peningkatan mutu. Evaluasi hanya memakai satu citra, dan arah galat yang kebetulan menaikkan skor piksel anomali sudah cukup untuk menjelaskannya. Kesimpulan yang didukung data adalah kesetaraan.

Batas performa justru berasal dari fitur dan definisi skor. Pada TNR 95%, 1-NN eksak hanya menemukan 58,4% piksel anomali dengan presisi 47,2%. @fig-mask memperlihatkan salah satu sebabnya: label mencakup daerah penuh, sedangkan skor tinggi terpusat pada struktur jaring di dalam daerah tersebut.

== Efektivitas Mode Eksak

Mode eksak dengan $K = 256$ memangkas sebagian besar pekerjaan, tetapi masih memeriksa rata-rata 45,3 klaster tambahan dan total 20,2% memory bank. Penyebabnya adalah skala jarak. Median radius klaster $"2,26" times 10^(-3)$, sedangkan median skor piksel normal hanya $"0,77" times 10^(-3)$. Batas bawah $norm(q - c_j) - r_j$ memakai anggota terjauh sehingga sering lebih kecil daripada $u$.

Menaikkan $K$ memperkecil radius dan jumlah vektor yang diperiksa, yaitu 13,4% untuk $K = 1024$ dan 8,9% untuk $K = 4096$. Namun waktunya justru naik menjadi 1,703 dan 3,119 detik. Jumlah klaster tambahan per query naik menjadi 121,7 dan 296,5, sehingga makin banyak pasangan yang harus dibentuk, diurutkan, dan digabungkan. Pada GPU, cacah jarak saja tidak cukup untuk memperkirakan waktu, sebab biaya pengaturan pekerjaan ikut menentukan.

Mode eksak tetap berguna ketika hasil harus identik dengan 1-NN. Waktunya 1,584 detik, atau 2,1 kali lebih cepat daripada brute force terfusi. Mode hampiran lebih sesuai ketika kesetaraan performa deteksi sudah cukup.

== Kesesuaian Teori dan Pengukuran

Kemiringan brute force terhadap $N$ dan $Q$ (0,97) sesuai dengan analisis teoretis. Kemiringan IVF sebesar 0,26 dengan $K$ tetap perlu dibaca hati-hati. Menurut @eq-kompleks, suku $Q P N \/ K$ tetap linear terhadap $N$ jika $K$ tidak berubah. Kemiringan rendah muncul karena pada ukuran kecil waktu didominasi biaya yang tidak bergantung pada $N$. Tanda peralihan sudah terlihat: antara dua ukuran terakhir, kemiringan lokal IVF naik menjadi 0,44. Untuk memory bank yang jauh lebih besar, $K$ harus ikut diperbesar agar pertumbuhan tetap sublinear, misalnya sebanding dengan $sqrt(P N)$.

Percobaan dengan $K$ sebanding $N$ hampir datar (0,09) karena jumlah vektor per klaster dijaga tetap. Pola ini juga tidak berlaku tanpa batas, sebab biaya centroid $Q K d$ akan menjadi linear terhadap $N$ ketika $K$ cukup besar, seperti yang tampak pada $K = 4096$.

== Alternatif Skor

Dua alternatif yang lebih sederhana diuji untuk memeriksa apakah pencarian tetangga terdekat memang diperlukan. Jarak ke satu centroid global menghasilkan ROC-AUC 0,4946, setara tebakan acak, sehingga struktur lokal memory bank tidak dapat diabaikan. Sebagai hampiran diagonal dari jarak Mahalanobis, 1-NN pada fitur yang dibagi simpangan baku per dimensi menghasilkan ROC-AUC 0,8392 dan PR-AUC 0,5472, dibandingkan 0,8413 dan 0,5426 pada jarak Euclidean. Tidak ada yang unggul pada kedua metrik, sehingga jarak Euclidean dipertahankan agar sebanding dengan program acuan.

== Kelebihan, Kekurangan, dan Implikasi

Kelebihan utama metode ini adalah skor 1-NN dan seluruh isi memory bank tetap dipertahankan, indeks dibangun dalam 0,124 detik, dan satu parameter $P$ mengatur imbangan antara waktu dan ketelitian tanpa membangun ulang indeks. Mode eksak tersedia dari indeks yang sama.

Kekurangannya, mode hampiran tidak memiliki batas galat per piksel, dan galatnya lebih sering muncul pada piksel anomali (recall\@1 0,9411) daripada piksel normal (0,9725). Metode ini juga memerlukan memori lebih besar daripada brute force terfusi dan bergantung pada kernel GPU khusus.

Implikasinya, pada data dengan dimensi efektif rendah, pencarian tetangga terdekat tidak harus menjadi hambatan. Dengan 0,222 detik per citra 900.000 piksel, tahap pencarian dapat dipakai pada inspeksi yang hampir seketika, meskipun waktu ekstraksi fitur tidak termasuk dalam pengukuran ini. Hasil ini juga menunjukkan bahwa pembanding yang kuat penting: tanpa kernel brute force terfusi, manfaat algoritma akan tampak jauh lebih besar daripada yang sebenarnya.

= Kesimpulan <kesimpulan>

== Temuan dan Kontribusi

Penelitian ini mempercepat deteksi anomali berbasis 1-NN dengan divide and conquer dan greedy. Jawaban atas tiga pertanyaan penelitian adalah sebagai berikut.

+ Dengan $K = 256$ dan $P = 4$, 900.000 piksel diproses dalam 0,222 detik. Waktu ini 15,3 kali lebih cepat daripada brute force terfusi dan 2.628,8 kali lebih cepat daripada program acuan pada GPU yang sama. Faktor 15,3 kali menggambarkan manfaat algoritma pada tingkat implementasi yang setara, sedangkan sisanya berasal dari implementasi brute force yang lebih baik. Dengan waktu pembangunan, percepatannya 9,8 kali.
+ Performa deteksi setara dengan 1-NN eksak. ROC-AUC 0,8414 dibandingkan 0,8413, F1 0,5228 dibandingkan 0,5221, dan mask sama pada 99,891% piksel, walaupun hanya 1,90% memory bank diperiksa. Jika hasil identik diperlukan, mode eksak memberikannya dalam 1,584 detik.
+ Brute force tumbuh hampir linear terhadap $N$ (kemiringan 0,97), sedangkan IVF tumbuh dengan kemiringan 0,26 pada rentang uji. Percepatannya melebar dari 2,1 menjadi 15,1 kali. Agar tetap sublinear pada skala lebih besar, $K$ perlu dinaikkan bersama $N$.

Kontribusi penelitian ini adalah rancangan dua mode yang terbukti benar, kernel IVF terfusi, acuan berlapis yang memisahkan pengaruh algoritma dari implementasi, dan analisis empirisnya. Pelajaran penting lainnya adalah bahwa kebenaran numerik mendahului kecepatan: tanpa pemusatan data, 98,05% skor runtuh menjadi nol.

== Keterbatasan

- Pengujian hanya memakai satu himpunan data dan satu citra uji. Nilai $K$ dan $P$ terbaik dapat berbeda pada data lain, terutama yang dimensi efektifnya lebih tinggi.
- Konfigurasi dipilih dengan recall\@1 pada data uji. Label tidak dipakai, tetapi nilai 0,970 diukur pada piksel yang sama dengan piksel untuk memilih konfigurasi.
- Ambang F1 dan akurasi ditentukan dengan label uji, mengikuti `main.py`. Kedua nilai ini bersifat optimistis untuk semua metode, sehingga hanya sahih sebagai perbandingan.
- Waktu CPU merupakan ekstrapolasi dari 1.000 query, dan program acuan di GPU diukur satu kali.
- Percepatan bergantung pada perangkat. Rasio antara biaya centroid dan biaya pencarian dapat berubah pada GPU lain.
- e-means ditulis ulang dari uraian makalah. Sebagian rincian pemulihan klaster mati tidak tersedia lengkap, sehingga hasilnya menggambarkan implementasi ini dan bukan implementasi resmi.

== Penelitian Lanjutan

Penelitian lanjutan dapat menggabungkan pemilihan centroid ke dalam kernel terfusi, memakai hierarki dua tingkat untuk $K$ besar, memperketat batas bawah mode eksak, dan menguji metode pada lebih banyak citra serta GPU lain.

#{
  set text(9pt)
  set par(first-line-indent: 0em)
  show regex("\b([Mm]emory bank|[Bb]rute force|[Dd]ivide and conquer|[Gg]reedy|[Bb]atch)\b"): it => it
  bibliography("refs.bib", title: [Daftar Pustaka], style: "ieee")
}
