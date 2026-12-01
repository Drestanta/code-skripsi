# Sistem Presensi Biometrik Wajah SMK PGRI Sukoharjo

Aplikasi purwarupa presensi siswa berbasis pengenalan wajah. Sistem menyediakan
pendaftaran wajah, pencatatan kehadiran melalui kamera, pencocokan multi-model,
deteksi oklusi, pengujian dataset, dan evaluasi model.

> **Privasi dan penggunaan:** data wajah dan vektor embedding merupakan data
> biometrik. Gunakan hanya dengan izin dan dasar pemrosesan yang sesuai. Batasi
> akses ke kamera, foto, basis data, dan hasil evaluasi; jangan mengunggah data
> siswa ke repositori atau layanan publik tanpa otorisasi. Sistem ini adalah
> purwarupa penelitian, bukan pengganti prosedur verifikasi sekolah yang
> memadai.

## Daftar Isi

- [Ringkasan](#ringkasan)
- [Bahasa dan teknologi](#bahasa-dan-teknologi)
- [Metode pengenalan](#metode-pengenalan)
- [Alur penggunaan](#alur-penggunaan)
- [Flowchart sistem](#flowchart-sistem)
- [Modul aplikasi](#modul-aplikasi)
- [Evaluasi model](#evaluasi-model)
- [Struktur proyek](#struktur-proyek)
- [Struktur data dan basis data](#struktur-data-dan-basis-data)
- [Persyaratan dan instalasi](#persyaratan-dan-instalasi)
- [Menjalankan aplikasi](#menjalankan-aplikasi)
- [Menjalankan evaluasi](#menjalankan-evaluasi)
- [Konfigurasi dan ambang](#konfigurasi-dan-ambang)
- [Catatan operasional dan batasan](#catatan-operasional-dan-batasan)

## Ringkasan

Antarmuka dibangun dengan Streamlit. Untuk setiap citra, sistem melakukan
perbaikan orientasi dan ukuran, peningkatan iluminasi, deteksi serta pelurusan
wajah, pemeriksaan oklusi, lalu ekstraksi embedding menggunakan tiga model:
InsightFace, ArcFace, dan FaceNet-512. Embedding dibandingkan dengan data
referensi menggunakan jarak kosinus. Hasil pengenalan dapat dicatat ke SQLite.

Sistem memiliki dua jalur evaluasi:

1. **LFW:** pelatihan classifier SVM per model untuk pengenalan subjek yang
   diketahui dan penolakan subjek yang tidak dilatih.
2. **Dataset siswa SMK:** pencocokan embedding langsung pada siswa referensi
   dengan variasi kondisi citra, pengukuran metrik, uji McNemar, dan skor
   komposit untuk rekomendasi model.

Jalur evaluasi tersebut terpisah dari jalur presensi langsung. Presensi langsung
menggunakan mekanisme *Single Identity Consensus Lock*, bukan classifier SVM.

## Bahasa dan teknologi

### Bahasa dan format

| Bahasa/format | Penggunaan |
|---|---|
| Python | Aplikasi Streamlit, prapemrosesan citra, ekstraksi embedding, pencocokan, evaluasi, serta akses basis data. |
| SQL | Definisi tabel dan indeks basis data pada `database/schema.sql`; tabel aplikasi juga dibuat/dimigrasikan saat runtime. |
| CSS | Penyesuaian tampilan kamera dan komponen antarmuka pada `static/css/style.css`. |
| Bash | Otomatisasi pembuatan virtual environment, instalasi dependensi, dan menjalankan aplikasi pada `run.sh`. |
| JSON | Penyimpanan embedding sebagai JSON di SQLite, konfigurasi/editor, dan keluaran evaluasi. |
| CSV | Daftar siswa uji dan ekspor log kehadiran maupun hasil uji. |

Tampilan dan interaksi utama dibuat dengan komponen Streamlit. Implementasi inti
tidak menggunakan aplikasi JavaScript tersendiri.

### Pustaka dan komponen

Daftar dependensi Python ada di [`requirements.txt`](requirements.txt).

| Komponen | Peran |
|---|---|
| Streamlit | Antarmuka web lokal, input kamera, navigasi modul, tabel, dan unduhan CSV. |
| OpenCV (`opencv-python-headless`) | Konversi warna, CLAHE, transformasi citra, dan Haar Cascade. |
| Pillow | Membaca citra, koreksi orientasi EXIF, dan pengubahan ukuran. |
| NumPy | Operasi vektor, normalisasi embedding, jarak, dan statistik numerik. |
| pandas | Penyajian dan ekspor data tabular. |
| DeepFace | Pemanggilan model ArcFace dan FaceNet-512 serta backend detektor MTCNN. |
| InsightFace | Deteksi SCRFD dan embedding InsightFace model `buffalo_l`. |
| ONNX Runtime | Inferensi InsightFace pada CPU (`CPUExecutionProvider`). |
| scikit-learn | SVC, dataset LFW, metrik klasifikasi, dan direktori dataset. |
| SciPy | Distribusi chi-kuadrat untuk nilai-p uji McNemar. |
| joblib | Menyimpan dan memuat classifier SVM LFW. |
| SQLite (`sqlite3`) | Penyimpanan lokal data siswa dan catatan aktivitas. |
| `tf-keras`, `mtcnn`, `pillow`, `scipy` | Dependensi yang disertakan untuk runtime DeepFace/detektor dan pengolahan citra. |

Versi dependensi belum dikunci pada `requirements.txt`; lingkungan yang berbeda
dapat memasang versi pustaka atau model yang berbeda.

## Metode pengenalan

### 1. Prapemrosesan citra

Fungsi berada di [`core/preprocessor.py`](core/preprocessor.py).

1. Membaca citra, menerapkan orientasi EXIF, mengubah ke RGB, dan mengecilkan
   ukuran maksimum menjadi 640 × 640 piksel. Citra dari kamera dapat dicerminkan
   agar sesuai dengan tampilan kamera.
2. Meningkatkan kontras pada kanal luminans LAB menggunakan CLAHE
   (`clipLimit=2.2`, grid 8 × 8). Jika iluminasi rendah atau kontras menyebar,
   koreksi gamma 0,72 juga diterapkan.
3. Mendeteksi wajah secara bertingkat:
   - SCRFD melalui InsightFace;
   - MTCNN melalui DeepFace sebagai fallback;
   - OpenCV Haar Cascade sebagai fallback terakhir.
4. Jika beberapa wajah ditemukan, bounding box terluas dipilih. Area wajah
   diberi padding sekitar 10%; bila landmark mata tersedia, wajah diputar
   dengan transformasi affine untuk meluruskan garis mata.
5. Jika semua detektor gagal, citra tidak diteruskan ke pencocokan.

### 2. Pemeriksaan oklusi

Fungsi [`deteksi_oklusi_anatomis`](core/occlusion_detector.py) memeriksa area
dahi, wajah bagian bawah, dan bibir pada ruang warna YCrCb. Implementasi saat
ini memakai aturan heuristik:

- Rasio piksel kulit pada area bawah wajah `< 0,25` diberi label **Masker**.
- Jika bukan masker, selisih `Cr` persentil ke-75 area bibir dengan median `Cr`
  dahi `< 4,0`, diberi label **Oklusi Tangan**.
- Selain itu labelnya **Normal**.

Jika oklusi terdeteksi, pencocokan memakai nilai ambang oklusi bersama untuk
ketiga model. Ini adalah detektor berbasis aturan warna/area, bukan model
klasifikasi oklusi terlatih.

### 3. Ekstraksi embedding

Fungsi berada di [`core/embedding_extractor.py`](core/embedding_extractor.py).
Vektor keluaran dinormalisasi dengan normalisasi L2.

| Nama dalam aplikasi | Implementasi yang dipanggil | Dimensi |
|---|---|---:|
| InsightFace | Model recognition InsightFace `buffalo_l` melalui ONNX Runtime; dijalankan pada CPU. | 512 |
| ArcFace | Model `ArcFace` DeepFace. | 512 |
| FaceNet-512 | Model `Facenet512` DeepFace. | 512 |

DeepFace dipanggil dengan `detector_backend="skip"` untuk embedding agar
deteksi wajah tidak diulang sesudah tahap deteksi dan crop.

### 4. Pencocokan dan konsensus

Fungsi utama ada di [`core/consensus_engine.py`](core/consensus_engine.py).
Jarak kosinus dihitung sebagai:

```text
d(u, v) = 1 - (u · v) / (||u|| × ||v||)
```

Nilainya dibatasi ke rentang 0–2; **nilai lebih rendah berarti embedding lebih
mirip**. Proses *Single Identity Consensus Lock*:

1. Model `Primary Anchor` memilih **satu kandidat siswa** dengan jarak terkecil
   di antara referensi yang memiliki embedding model tersebut.
2. Ketiga model menghitung jarak terhadap kandidat yang sama—model tidak
   memilih kandidat berbeda-beda.
3. Setiap jarak dibandingkan dengan ambang model terkait.
4. Kandidat dikenali jika model anchor lolos ambangnya **atau** setidaknya dua
   dari tiga model menyatakan lolos. Jika tidak, identitas ditolak.
5. Jika embedding model anchor untuk citra uji tidak tersedia, mesin konsensus
   memakai ArcFace sebagai anchor cadangan.

## Alur penggunaan

### Presensi langsung

1. Operator membuka modul **Pemindaian Presensi Langsung** dan mengambil citra
   melalui kamera.
2. Aplikasi memuat siswa yang terdaftar pada basis data, lalu memproses citra
   dan mengekstrak tiga embedding.
3. Sistem menentukan status oklusi, memilih ambang normal atau ambang oklusi,
   lalu menjalankan konsensus.
4. Jika lolos, presensi **Hadir** disimpan beserta model anchor, jarak, status
   oklusi, dan konsensus. Satu siswa hanya dapat dicatat sekali pada tanggal
   yang sama; presensi kedua menampilkan pesan bahwa kehadiran sudah dicatat.
5. Hasil komparasi ketiga model (status, jarak, dan durasi ekstraksi) dicatat
   untuk riwayat evaluasi.
6. Jika wajah gagal dideteksi atau ditolak, sistem tidak menyimpan presensi
   hadir, namun hasil komparasi pemindaian tetap dicatat setelah tahap
   pencocokan.

Modul presensi hanya memakai kamera langsung. Opsi unggah citra tersedia untuk
pendaftaran dan inspeksi/pengujian, bukan untuk presensi langsung.

### Pendaftaran siswa

1. Operator mengisi NISN/kode subjek, nama, kelas, informasi kacamata, dan
   mengambil atau mengunggah foto referensi frontal.
2. Aplikasi menjalankan prapemrosesan, deteksi, dan ekstraksi embedding.
3. Jika wajah valid, metadata, tiga embedding yang tersedia, waktu daftar, dan
   byte foto disimpan ke tabel `siswa_referensi`.
4. NISN unik. Jika sudah ada, penyimpanan ditolak dengan pesan kesalahan.

### Pengujian foto dari CSV

CSV menjadi indeks metadata dan path foto lokal, bukan sumber embedding
referensi. Buka **Data Siswa & Log Kehadiran** > **Pengujian Foto CSV** untuk
memeriksa daftar dan status pencocokan NISN. Tombol **Uji Semua Foto CSV**
menjalankan pengujian terhadap embedding siswa yang sudah ada:

1. Memvalidasi kolom `nisn`, `nama_siswa`, `kelas`, `jenis_kelamin`, dan
   `foto_file`, NISN duplikat, serta lokasi foto di dalam direktori dataset.
2. Mengaitkan baris CSV dengan siswa berembedding di SQLite.
3. Mengekstrak embedding dari setiap foto, menjalankan konsensus, dan
   mengategorikan hasil antara lain **Dikenali**, **Salah Identitas**,
   **Ditolak**, **NISN Belum Terdaftar**, atau **Wajah Tidak Terdeteksi**.
4. Menyimpan satu batch hasil uji ke log pengujian yang dapat dilihat dan
   diunduh sebagai CSV.

### Flowchart presensi langsung

```mermaid
flowchart TD
    A([Mulai]) --> B[Ambil foto dari kamera]
    B --> C[Koreksi orientasi EXIF dan resize]
    C --> D[Peningkatan iluminasi adaptif]
    D --> E{Deteksi wajah bertingkat}
    E -- Tidak ditemukan --> F[Tampilkan gagal deteksi]
    F --> Z([Selesai tanpa presensi])
    E -- Ditemukan --> G[Crop dan selaraskan wajah]
    G --> H[Deteksi oklusi anatomis]
    H --> I[Ekstrak embedding InsightFace, ArcFace, FaceNet-512]
    I --> J{Ada siswa referensi di database?}
    J -- Tidak --> K[Tampilkan belum ada siswa terdaftar]
    K --> Z
    J -- Ya --> L{Oklusi terdeteksi?}
    L -- Ya --> M[Pakai ambang oklusi]
    L -- Tidak --> N[Pakai ambang normal per model]
    M --> O[Primary Anchor memilih satu kandidat terdekat]
    N --> O
    O --> P[Hitung jarak kosinus 3 model pada kandidat yang sama]
    P --> Q{Anchor lolos atau minimal 2 dari 3 lolos?}
    Q -- Tidak --> R[Tolak identitas]
    Q -- Ya --> S{Sudah presensi hari ini?}
    S -- Ya --> T[Tampilkan presensi sudah tercatat]
    S -- Tidak --> U[Simpan presensi Hadir di SQLite]
    R --> V[Simpan riwayat komparasi]
    T --> V
    U --> V
    V --> W[Tampilkan status, skor, dan durasi model]
    W --> Z
```

## Flowchart sistem

Diagram berikut menunjukkan proses utama aplikasi dari awal hingga masing-masing
modul:

```mermaid
flowchart TD
    A([Mulai aplikasi]) --> B[Inisialisasi Streamlit dan CSS]
    B --> C[Inisialisasi atau migrasi tabel SQLite]
    C --> D[Muat InsightFace buffalo_l]
    D --> E{Pilih modul}
    E --> F[Presensi langsung]
    E --> G[Pendaftaran one-shot]
    E --> H[Data siswa dan log]
    E --> I[Evaluasi model]
    E --> J[Pengujian kondisi dan oklusi]
    E --> K[Pengaturan ambang]
    F --> L[Pipeline citra dan konsensus]
    G --> M[Pipeline citra dan simpan referensi]
    H --> N[Baca tabel SQLite dan CSV uji]
    I --> O[Jalankan atau tampilkan evaluasi LFW / siswa SMK]
    J --> P[Uji citra LFW atau inspeksi citra]
    K --> Q[Atur model anchor dan nilai ambang di session state]
    L --> R[(SQLite: presensi dan komparasi)]
    M --> R
    N --> R
    O --> S[(JSON: hasil evaluasi)]
    O --> T[(Joblib: classifier SVM LFW)]
    P --> U[Hasil pengujian di antarmuka]
    Q --> E
    R --> E
    S --> E
    T --> E
    U --> E
```

## Modul aplikasi

Navigasi di [`app.py`](app.py) menyediakan enam modul:

| Modul | Kegunaan |
|---|---|
| Pemindaian Presensi Langsung | Ambil citra dari kamera, proses wajah, jalankan konsensus, catat kehadiran dan komparasi model. |
| Pendaftaran Siswa (One-Shot) | Simpan satu foto referensi dan embedding multi-model untuk NISN baru. |
| Data Siswa & Log Kehadiran | Tampilkan/unduh log presensi, hasil uji CSV, daftar siswa pada CSV, uji semua foto, dan hapus data siswa. |
| Evaluasi & Rekomendasi Model | Siapkan/evaluasi LFW, evaluasi dataset siswa SMK, tampilkan hasil evaluasi, serta riwayat scan. |
| Pengujian Kondisi & Oklusi | Uji satu citra LFW dengan SVM atau inspeksi kondisi/oklusi dan skor kecocokan citra unggahan. |
| Pengaturan Ambang Batas | Pilih Primary Anchor dan sesuaikan ambang model normal serta ambang oklusi. |

## Evaluasi model

### Jalur 1 — LFW dengan SVM

Dataset Labeled Faces in the Wild diunduh melalui scikit-learn dan dipartisi
secara deterministik dengan seed 42. Partisi yang dibuat:

- 100 subjek referensi: hingga 8 citra untuk `train_100`, satu untuk
  `cal_genuine_100`, dan satu untuk `test_genuine_100`;
- 50 subjek berbeda untuk `cal_unknown_50`;
- 50 subjek berbeda untuk `test_unknown_50`.

Untuk masing-masing model embedding, sistem melatih `SVC(kernel="linear")`.
Classifier disimpan sebagai `data/models_lfw/svm_lfw_<model>.pkl`.
Ketidakpastian prediksi menjadi skor open-set. Ambang `tau_eer` dikalibrasi
dengan mencari titik pada grid 0,00–1,00 (langkah 0,01) yang meminimalkan
selisih *False Acceptance Rate* dan *False Rejection Rate* pada data kalibrasi.
Evaluasi menghasilkan akurasi, precision/recall/F1 makro, F1 mikro, EER,
penolakan subjek tak terlatih, waktu latih, dan rata-rata waktu uji.

Model terbaik LFW ditentukan berdasarkan F1 makro tertinggi. Hasil ditulis ke
`data/hasil_evaluasi_lfw.json`; aplikasi juga menyediakan uji satu citra LFW
dengan classifier dan ambang hasil evaluasi.

### Jalur 2 — Dataset siswa SMK

Evaluator membaca foto referensi dan foto uji dari struktur folder khusus.
Untuk kondisi normal, redup, dan backlight, jika tersedia minimal dua foto per
siswa, satu dipakai untuk validasi dan satu untuk uji akhir. Kondisi lain
digunakan untuk uji akhir. Tiga model diuji dengan pencocokan tetangga terdekat
ke embedding referensi.

Ambang normal dikalibrasi per model menggunakan skor genuine dan impostor pada
subset validasi (EER). Pada evaluasi agregat, ambang 0,55 digunakan untuk
sampel yang terdeteksi mengalami oklusi; sampel lain menggunakan ambang EER.
Hasil mencakup:

- akurasi, precision/recall/F1 makro, F1 mikro, EER, serta waktu CPU;
- analisis per kondisi visual dan atribut berkacamata;
- perbandingan pasangan model menggunakan uji McNemar dengan koreksi
  kontinuitas, serta koreksi Bonferroni untuk tiga pasangan (`alpha = 0,0167`);
- skor komposit:

  ```text
  S = w × F1_norm + (1 - w) × (1 - waktu_norm)
  ```

  dengan bobot yang diuji `w = 0,7`, `0,5`, dan `0,9`. Rekomendasi yang
  ditampilkan sebagai utama memakai `w = 0,7`.

Hasilnya ditulis ke `data/hasil_evaluasi.json`. Jalur SMK memerlukan dataset
sendiri dan tidak otomatis menggunakan CSV siswa uji pada modul presensi.

### Flowchart evaluasi

```mermaid
flowchart TD
    A([Pilih jalur evaluasi]) --> B{Jalur LFW atau SMK?}
    B -- LFW --> C[Unduh dan partisi 200 subjek]
    C --> D[Deteksi wajah dan ekstrak 3 embedding]
    D --> E[Latih SVM linear untuk tiap model]
    E --> F[Kalibrasi ambang EER dari genuine dan unknown]
    F --> G[Uji subjek dikenal dan tak terlatih]
    G --> H[Hitung metrik dan pilih F1 makro tertinggi]
    H --> I[Simpan JSON dan model SVM joblib]
    B -- Dataset SMK --> J[Baca foto referensi, kondisi uji, dan metadata opsional]
    J --> K[Ekstrak embedding dan partisi validasi / uji]
    K --> L[Kalibrasi EER per model pada validasi]
    L --> M[Uji nearest-reference dan ambang adaptif oklusi]
    M --> N[Hitung metrik agregat dan per kondisi]
    N --> O[Uji McNemar dan skor komposit]
    O --> P[Simpan hasil JSON]
    I --> Q([Tampilkan hasil])
    P --> Q
```

## Struktur proyek

```text
.
├── app.py                         # Antarmuka dan orkestrasi enam modul
├── core/
│   ├── consensus_engine.py        # Jarak kosinus dan konsensus identitas
│   ├── embedding_extractor.py     # InsightFace, ArcFace, FaceNet-512
│   ├── evaluator.py               # Evaluasi LFW dan dataset SMK
│   ├── occlusion_detector.py      # Heuristik deteksi masker/oklusi tangan
│   └── preprocessor.py            # Koreksi citra, deteksi, alignment
├── database/
│   ├── db_manager.py              # SQLite, CRUD, dan pembacaan CSV uji
│   └── schema.sql                 # Referensi skema SQL
├── data/
│   ├── hasil_evaluasi_lfw.json    # Hasil evaluasi LFW yang tersimpan
│   ├── siswa_pgri_uji.csv         # Indeks metadata/path foto uji
│   ├── siswa_pgri_uji/foto/       # Foto lokal untuk uji CSV
│   ├── lfw_200/                   # Dibuat saat menyiapkan LFW
│   ├── smk_dataset/               # Dataset untuk evaluator SMK
│   └── models_lfw/                # SVM, dibuat saat evaluasi LFW
├── presensi_smk.db                # Basis data SQLite lokal
├── scripts/
│   ├── siapkan_dataset_lfw.py     # Siapkan partisi LFW
│   └── jalankan_semua_evaluasi.py # Jalankan dua jalur evaluasi
├── static/css/style.css           # Penyesuaian tampilan
├── requirements.txt               # Dependensi Python
├── run.sh                         # Setup dan jalankan aplikasi
└── settings.json                  # Pengaturan interpreter/analisis VS Code
```

Direktori `data/lfw_200`, `data/smk_dataset`, dan `data/models_lfw` dibuat atau
diisi sesuai kebutuhan; keberadaannya bergantung pada langkah yang sudah
dijalankan. Basis data lokal `presensi_smk.db` berisi data operasional dan tidak
sebaiknya dibagikan jika memuat data siswa.

## Struktur data dan basis data

### CSV siswa uji

`data/siswa_pgri_uji.csv` menggunakan kolom:

| Kolom | Makna |
|---|---|
| `nisn` | Kunci untuk mencocokkan siswa CSV dengan referensi di SQLite. |
| `nama_siswa` | Nama untuk tampilan hasil uji. |
| `kelas` | Kelas siswa. |
| `jenis_kelamin` | Metadata CSV; tidak dipakai dalam rumus pencocokan. |
| `foto_file` | Path foto relatif terhadap `data/`; harus tetap berada dalam direktori foto uji yang diizinkan. |

Foto uji yang dicantumkan CSV harus tersedia pada mesin lokal. Data pada CSV
tidak dengan sendirinya mendaftarkan siswa; embedding harus sudah tersimpan
melalui modul pendaftaran.

### Tabel SQLite

Tabel aktual dibuat dan dimigrasikan oleh `init_db()` dalam
[`database/db_manager.py`](database/db_manager.py):

| Tabel | Fungsi dan data utama |
|---|---|
| `siswa_referensi` | NISN unik, nama, kelas, atribut berkacamata, embedding JSON, tanggal pendaftaran, dan foto referensi BLOB. |
| `log_kehadiran` | Catatan kehadiran, tanggal/waktu, status oklusi, model anchor, skor jarak, serta konsensus. |
| `log_komparasi_scan` | Status, jarak, dan waktu ekstraksi tiap model untuk setiap scan. |
| `log_pengujian_presensi` | Hasil pengujian batch CSV, identitas acuan/hasil, status, dan rincian skor model. |

Basis data menggunakan indeks NISN unik dan mengaktifkan foreign key pada
koneksi aplikasi. Implementasi runtime adalah acuan untuk skema saat ini;
`database/schema.sql` merupakan file skema referensi yang tidak memuat seluruh
kolom yang dibuat atau dimigrasikan runtime. File SQL tersebut juga memiliki
baris contoh untuk tabel komparasi; aplikasi tidak mengeksekusi file itu saat
inisialisasi, sehingga baris contoh tersebut bukan hasil scan runtime.

## Persyaratan dan instalasi

- Python 3 dan `pip`.
- Kamera yang dapat diakses browser untuk presensi dan pendaftaran via kamera.
- Koneksi internet saat memasang paket, mengunduh bobot model yang belum ada,
  atau menyiapkan dataset LFW.
- Ruang penyimpanan untuk dependensi, model DeepFace/InsightFace, dan dataset.
- Instalasi model pengenalan wajah dapat memerlukan waktu dan ruang yang
  signifikan. Inferensi InsightFace dikonfigurasi untuk CPU.

### Instalasi manual

Dari direktori root proyek:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install insightface onnxruntime
```

Pada Windows, aktifkan environment dengan:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika proses instalasi InsightFace/ONNX gagal, pastikan versi Python dan sistem
operasi memiliki wheel yang sesuai. `requirements.txt` belum menetapkan versi
paket secara eksplisit.

## Menjalankan aplikasi

Dengan environment aktif:

```bash
streamlit run app.py
```

Kemudian buka alamat lokal yang ditampilkan Streamlit (umumnya
`http://localhost:8501`) di browser dan izinkan akses kamera bila diperlukan.

Pada macOS/Linux tersedia skrip:

```bash
./run.sh
```

Skrip tersebut membuat `.venv` bila belum ada, memasang dependensi, lalu
menjalankan Streamlit. Instalasi manual di atas lebih sesuai jika ingin melihat
pesan kesalahan `pip` secara langsung.

## Menjalankan evaluasi

### Siapkan dataset LFW

Melalui tombol di modul **Evaluasi & Rekomendasi Model**, atau:

```bash
python scripts/siapkan_dataset_lfw.py
```

Perhatian: fungsi penyiapan menghapus dan membuat ulang direktori target
`data/lfw_200` jika direktori tersebut sudah ada. Simpan data lain terlebih
dahulu; jangan gunakan target yang berisi file yang ingin dipertahankan.

### Evaluasi LFW

Jalankan tombol **Jalankan Evaluasi LFW (SVM)** di modul evaluasi, atau
jalankan seluruh proses:

```bash
python scripts/jalankan_semua_evaluasi.py
```

Classifier akan dibuat di `data/models_lfw/` dan hasil evaluasi LFW disimpan
di `data/hasil_evaluasi_lfw.json`.

### Evaluasi dataset siswa SMK

Siapkan dataset dengan struktur berikut:

```text
data/smk_dataset/
├── referensi/
│   ├── Siswa-01.jpg
│   └── ...
├── metadata_siswa.csv              # Opsional: kode_subjek, berkacamata (0/1)
└── uji/
    ├── normal/
    ├── redup/
    ├── backlight/
    ├── masker/
    ├── oklusi_tangan/
    └── sudut_miring/
```

Nama file citra uji diawali kode subjek yang cocok dengan nama file referensi
(contoh `Siswa-01_02.jpg`). Jalankan tombol evaluasi SMK pada aplikasi atau:

```bash
python scripts/jalankan_semua_evaluasi.py
```

Hasil evaluasi SMK ditulis ke `data/hasil_evaluasi.json`. Perintah script
menjalankan evaluasi LFW lebih dahulu, lalu mencoba jalur SMK.

## Konfigurasi dan ambang

Nilai awal di `app.py` disimpan dalam `st.session_state`:

| Pengaturan | Nilai awal |
|---|---:|
| Primary Anchor | InsightFace |
| Ambang InsightFace (normal) | 0,50 |
| Ambang ArcFace (normal) | 0,50 |
| Ambang FaceNet-512 (normal) | 0,45 |
| Ambang oklusi adaptif | 0,55 |

Pengaturan dapat diganti di modul **Pengaturan Ambang Batas** dan berlaku pada
sesi Streamlit aktif. Tombol reset mengembalikan nilai di atas. Karena metrik
jarak kosinus adalah jarak (bukan kemiripan), jarak harus lebih kecil atau sama
dengan ambang agar satu model dianggap lolos. Nilai ambang perlu dikalibrasi
terhadap data dan kondisi penggunaan yang relevan.

## Catatan operasional dan batasan

- Jika NISN belum terdaftar atau belum mempunyai embedding, siswa CSV tidak
  menjadi kandidat pengenalan. Daftarkan referensi terlebih dahulu.
- `data/hasil_evaluasi_lfw.json` berisi hasil yang sudah tersimpan dari suatu
  eksekusi; angka tersebut bukan jaminan hasil pada perangkat, versi model, atau
  data yang berbeda.
- Ambang untuk presensi langsung dan ambang EER evaluasi merupakan konfigurasi
  jalur yang berbeda. Hasil uji LFW tidak otomatis mengganti nilai ambang
  presensi.
- Evaluasi SMK memakai ambang oklusi 0,55 sesuai implementasinya; UI
  pengaturan ambang presensi tidak mengubah konstanta evaluasi tersebut.
- Sistem menyimpan foto referensi sebagai BLOB dan embedding sebagai JSON di
  SQLite. Lindungi file database serta cadangannya seperti data biometrik.
- Performa dan akurasi dipengaruhi kualitas kamera, pencahayaan, pose, deteksi
  wajah, populasi uji, serta bobot model. Uji lapangan dan validasi kebijakan
  diperlukan sebelum pemakaian operasional.
- Skor model, konsensus, atau deteksi oklusi dapat keliru. Sediakan proses
  koreksi/manual dan jangan menggunakan hasil otomatis sebagai satu-satunya
  dasar keputusan yang berdampak penting.
