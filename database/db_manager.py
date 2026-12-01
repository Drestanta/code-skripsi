"""
Modul Manajemen Basis Data SQLite & CSV Uji (database/db_manager.py)
--------------------------------------------------------------------
Mengelola seluruh operasi baca/tulis pada basis data lokal `presensi_smk.db`
serta pembacaan indeks metadata foto siswa uji (`data/siswa_pgri_uji.csv`):
- Tabel `siswa_referensi`: data master siswa & vektor embedding JSON 3 model.
- Tabel `log_kehadiran`: rekap presensi harian dengan anti-duplikasi (1x/hari).
- Tabel `log_komparasi_scan`: riwayat skor, status, dan durasi 3 model per scan.
- Tabel `log_pengujian_presensi`: riwayat batch pengujian foto CSV siswa SMK.
"""

import csv
import json
import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd

# Lokasi direktori root proyek, file SQLite lokal, dan file CSV pengujian siswa
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_NAME = os.path.join(BASE_DIR, "presensi_smk.db")
CSV_UJI_NAME = os.path.join(BASE_DIR, "data", "siswa_pgri_uji.csv")


# Membuka koneksi ke basis data SQLite lokal dengan constraint foreign key aktif
def get_connection():
    """Membuka koneksi ke basis data SQLite dengan dukungan foreign key aktif."""
    conn = sqlite3.connect(DB_NAME)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


# Membuat tabel utama SQLite bila belum ada dan melakukan migrasi aman kolom tambahan
def init_db():
    """Inisialisasi tabel sesuai Tabel 3.5 BAB III + migrasi aman kolom baru."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS siswa_referensi (
            id_siswa INTEGER PRIMARY KEY AUTOINCREMENT,
            nisn TEXT UNIQUE NOT NULL,
            nama_siswa TEXT NOT NULL,
            kelas TEXT NOT NULL,
            berkacamata INTEGER DEFAULT 0,
            vektor_wajah TEXT NOT NULL,
            tanggal_daftar TEXT NOT NULL,
            foto_blob BLOB
        )
    """)

    cursor.execute("PRAGMA table_info(siswa_referensi)")
    kolom_siswa = [info[1] for info in cursor.fetchall()]
    if "foto_blob" not in kolom_siswa:
        cursor.execute("ALTER TABLE siswa_referensi ADD COLUMN foto_blob BLOB")
    if "berkacamata" not in kolom_siswa:
        cursor.execute("ALTER TABLE siswa_referensi ADD COLUMN berkacamata INTEGER DEFAULT 0")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS log_kehadiran (
            id_presensi INTEGER PRIMARY KEY AUTOINCREMENT,
            id_siswa INTEGER,
            nama_siswa TEXT NOT NULL,
            tanggal TEXT NOT NULL,
            waktu_masuk TEXT NOT NULL,
            status TEXT NOT NULL,
            status_oklusi TEXT DEFAULT 'Normal',
            model_digunakan TEXT NOT NULL,
            skor_jarak REAL,
            status_konsensus TEXT DEFAULT '-',
            FOREIGN KEY (id_siswa) REFERENCES siswa_referensi (id_siswa) ON DELETE CASCADE
        )
    """)

    cursor.execute("PRAGMA table_info(log_kehadiran)")
    kolom_log = [info[1] for info in cursor.fetchall()]
    if "status_oklusi" not in kolom_log:
        cursor.execute("ALTER TABLE log_kehadiran ADD COLUMN status_oklusi TEXT DEFAULT 'Normal'")
    if "status_konsensus" not in kolom_log:
        cursor.execute("ALTER TABLE log_kehadiran ADD COLUMN status_konsensus TEXT DEFAULT '-'")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS log_komparasi_scan (
            id_komparasi INTEGER PRIMARY KEY AUTOINCREMENT,
            tanggal TEXT NOT NULL,
            waktu TEXT NOT NULL,
            mode_oklusi TEXT NOT NULL,
            siswa_teridentifikasi TEXT NOT NULL,
            arcface_status TEXT,
            arcface_jarak REAL,
            arcface_durasi REAL,
            insight_status TEXT,
            insight_jarak REAL,
            insight_durasi REAL,
            facenet_status TEXT,
            facenet_jarak REAL,
            facenet_durasi REAL
        )
    """)
    cursor.execute("PRAGMA table_info(log_komparasi_scan)")
    kolom_komp = [info[1] for info in cursor.fetchall()]
    if "mode_oklusi" not in kolom_komp:
        if "mode_masker" in kolom_komp:
            cursor.execute("ALTER TABLE log_komparasi_scan RENAME COLUMN mode_masker TO mode_oklusi")
        else:
            cursor.execute("ALTER TABLE log_komparasi_scan ADD COLUMN mode_oklusi TEXT NOT NULL DEFAULT 'Normal'")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS log_pengujian_presensi (
            id_uji INTEGER PRIMARY KEY AUTOINCREMENT,
            id_batch TEXT NOT NULL,
            tanggal TEXT NOT NULL,
            waktu TEXT NOT NULL,
            nisn_target TEXT NOT NULL,
            nama_target TEXT NOT NULL,
            nisn_teridentifikasi TEXT,
            nama_teridentifikasi TEXT,
            hasil TEXT NOT NULL,
            status_oklusi TEXT NOT NULL,
            model_digunakan TEXT NOT NULL,
            skor_jarak REAL,
            status_konsensus TEXT NOT NULL,
            detail_model TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# Menyimpan data siswa baru beserta 3 vektor embedding JSON dan foto referensi ke `siswa_referensi`
def simpan_siswa_multi_model(nisn, nama_siswa, kelas, vektor_dict, berkacamata=0, foto_bytes=None):
    """
    Mendaftarkan siswa baru beserta 3 vektor embedding 512-D (disimpan sebagai JSON)
    dan byte foto referensi ke tabel `siswa_referensi`. Menolak otomatis jika NISN duplikat.
    """
    conn = get_connection()
    cursor = conn.cursor()

    vektor_serial = {
        k: v.tolist() if isinstance(v, np.ndarray) else v
        for k, v in vektor_dict.items()
        if v is not None
    }
    vektor_str = json.dumps(vektor_serial)
    tanggal_daftar = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        cursor.execute(
            """
            INSERT INTO siswa_referensi (nisn, nama_siswa, kelas, berkacamata, vektor_wajah, tanggal_daftar, foto_blob)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (nisn, nama_siswa, kelas, int(berkacamata), vektor_str, tanggal_daftar, foto_bytes),
        )
        conn.commit()
        sukses = True
        pesan = f"Siswa {nama_siswa} (Kode/NISN: {nisn}) berhasil disimpan ke presensi_smk.db."
    except sqlite3.IntegrityError:
        sukses = False
        pesan = f"Error: Kode/NISN {nisn} sudah terdaftar di basis data."
    finally:
        conn.close()

    return sukses, pesan


# Mengambil seluruh siswa terdaftar beserta vektor embedding 3 model dalam bentuk array NumPy
def ambil_semua_siswa():
    """
    Mengambil seluruh daftar siswa terdaftar dari `siswa_referensi` dan mengonversi
    embedding JSON kembali ke dictionary array NumPy (float64) untuk pencocokan kosinus.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id_siswa, nisn, nama_siswa, kelas, berkacamata, vektor_wajah, foto_blob FROM siswa_referensi"
    )
    rows = cursor.fetchall()
    conn.close()

    daftar_siswa = []
    for r in rows:
        raw_vektor = json.loads(r[5])
        vektor_dict = {k: np.array(v, dtype=np.float64) for k, v in raw_vektor.items()}
        daftar_siswa.append(
            {
                "id_siswa": r[0],
                "nisn": r[1],
                "nama_siswa": r[2],
                "kelas": r[3],
                "berkacamata": int(r[4] or 0),
                "vektor_dict": vektor_dict,
                "foto_blob": r[6],
            }
        )
    return daftar_siswa


# Membaca, memvalidasi, dan mencocokkan daftar siswa pada CSV uji dengan embedding di SQLite
def ambil_siswa_dataset_uji():
    """
    Membaca dan memvalidasi indeks siswa uji dari `data/siswa_pgri_uji.csv`
    (kelengkapan kolom, keunikan NISN, keamanan path foto), lalu mengaitkan tiap baris
    dengan vektor embedding siswa terdaftar di SQLite (`terdaftar=True/False`).
    """
    required_columns = {"nisn", "nama_siswa", "kelas", "jenis_kelamin", "foto_file"}
    with open(CSV_UJI_NAME, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(f"CSV dataset harus memiliki kolom: {', '.join(sorted(required_columns))}")

        rows = []
        seen_nisn = set()
        for row_number, row in enumerate(reader, start=2):
            siswa_csv = {key: (row.get(key) or "").strip() for key in required_columns}
            nisn = siswa_csv["nisn"]
            if not nisn or not siswa_csv["nama_siswa"] or not siswa_csv["kelas"]:
                raise ValueError(f"Data NISN, nama, atau kelas kosong pada baris CSV {row_number}")
            if nisn in seen_nisn:
                raise ValueError(f"NISN duplikat pada baris CSV {row_number}")
            foto_path = os.path.abspath(os.path.join(BASE_DIR, "data", siswa_csv["foto_file"]))
            photo_root = os.path.abspath(os.path.join(BASE_DIR, "data", "siswa_pgri_uji", "foto"))
            if os.path.commonpath((photo_root, foto_path)) != photo_root:
                raise ValueError(f"Path foto keluar dari folder dataset pada baris CSV {row_number}")
            if not os.path.isfile(foto_path):
                raise FileNotFoundError(f"Foto lokal tidak ditemukan pada baris CSV {row_number}")
            siswa_csv["foto_file"] = foto_path
            seen_nisn.add(nisn)
            rows.append(siswa_csv)

    siswa_terdaftar = {siswa["nisn"]: siswa for siswa in ambil_semua_siswa()}
    daftar_siswa = []
    for siswa_csv in rows:
        siswa_db = siswa_terdaftar.get(siswa_csv["nisn"])
        if siswa_db is None:
            daftar_siswa.append(
                {
                    "id_siswa": None,
                    "nisn": siswa_csv["nisn"],
                    "nama_siswa": siswa_csv["nama_siswa"],
                    "kelas": siswa_csv["kelas"],
                    "jenis_kelamin": siswa_csv["jenis_kelamin"],
                    "foto_file": siswa_csv["foto_file"],
                    "berkacamata": 0,
                    "vektor_dict": {},
                    "foto_blob": None,
                    "terdaftar": False,
                }
            )
        else:
            daftar_siswa.append(
                {
                    **siswa_db,
                    "nama_siswa": siswa_csv["nama_siswa"],
                    "kelas": siswa_csv["kelas"],
                    "jenis_kelamin": siswa_csv["jenis_kelamin"],
                    "foto_file": siswa_csv["foto_file"],
                    "terdaftar": True,
                }
            )
    return daftar_siswa


# Mencatat kehadiran siswa harian ke `log_kehadiran` dengan proteksi anti-duplikasi 1x per tanggal
def catat_presensi(id_siswa, nama_siswa, model="InsightFace", skor_jarak=0.0, status_oklusi="Normal", status_konsensus="3/3"):
    """
    Mencatat kehadiran siswa berstatus 'Hadir' ke `log_kehadiran`.
    Menerapkan aturan anti-duplikasi harian: 1 siswa hanya dapat dicatat 1x per tanggal.
    """
    conn = get_connection()
    cursor = conn.cursor()
    sekarang = datetime.now()
    tgl = sekarang.strftime("%Y-%m-%d")
    jam = sekarang.strftime("%H:%M:%S")

    cursor.execute(
        "SELECT id_presensi FROM log_kehadiran WHERE id_siswa = ? AND tanggal = ?",
        (id_siswa, tgl),
    )
    if cursor.fetchone():
        conn.close()
        return False, f"{nama_siswa} sudah melakukan presensi hari ini."

    cursor.execute(
        """
        INSERT INTO log_kehadiran (
            id_siswa, nama_siswa, tanggal, waktu_masuk, status,
            status_oklusi, model_digunakan, skor_jarak, status_konsensus
        )
        VALUES (?, ?, ?, ?, 'Hadir', ?, ?, ?, ?)
        """,
        (id_siswa, nama_siswa, tgl, jam, status_oklusi, model, float(skor_jarak), status_konsensus),
    )
    conn.commit()
    conn.close()
    return True, f"Presensi berhasil dicatat: {nama_siswa} ({jam} WIB)"


# Mengambil rekap catatan presensi harian (termasuk NISN & Kelas) untuk ditampilkan/diunduh
def ambil_log_presensi_df():
    """Mengambil rekap kehadiran harian dari `log_kehadiran` (join NISN & Kelas) sebagai DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT l.id_presensi AS "ID",
               COALESCE(s.nisn, '-') AS "NISN",
               l.nama_siswa AS "Nama Siswa",
               COALESCE(s.kelas, '-') AS "Kelas",
               l.tanggal AS "Tanggal",
               l.waktu_masuk AS "Jam Masuk",
               l.status AS "Status",
               l.status_oklusi AS "Status Oklusi",
               l.model_digunakan AS "Model Penentu",
               ROUND(l.skor_jarak, 4) AS "Skor Jarak",
               l.status_konsensus AS "Konsensus"
        FROM log_kehadiran l
        LEFT JOIN siswa_referensi s ON s.id_siswa = l.id_siswa
        ORDER BY l.id_presensi DESC
        """,
        conn,
    )
    conn.close()
    return df


# Menyimpan seluruh baris hasil satu batch pengujian foto CSV ke tabel `log_pengujian_presensi`
def simpan_log_pengujian_csv(id_batch, hasil_pengujian):
    """Menyimpan satu batch lengkap hasil pengujian foto CSV ke tabel `log_pengujian_presensi`."""
    sekarang = datetime.now()
    tanggal = sekarang.strftime("%Y-%m-%d")
    waktu = sekarang.strftime("%H:%M:%S")
    rows = [
        (
            id_batch,
            tanggal,
            waktu,
            hasil["nisn_target"],
            hasil["nama_target"],
            hasil["nisn_teridentifikasi"],
            hasil["nama_teridentifikasi"],
            hasil["hasil"],
            hasil["status_oklusi"],
            hasil["model_digunakan"],
            hasil["skor_jarak"],
            hasil["status_konsensus"],
            json.dumps(hasil["detail_model"], ensure_ascii=False),
        )
        for hasil in hasil_pengujian
    ]
    conn = get_connection()
    try:
        conn.executemany(
            """
            INSERT INTO log_pengujian_presensi (
                id_batch, tanggal, waktu, nisn_target, nama_target,
                nisn_teridentifikasi, nama_teridentifikasi, hasil,
                status_oklusi, model_digunakan, skor_jarak,
                status_konsensus, detail_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


# Mengambil seluruh riwayat pengujian foto CSV dari `log_pengujian_presensi` sebagai DataFrame
def ambil_log_pengujian_csv_df():
    """Mengambil seluruh riwayat hasil pengujian batch CSV dari `log_pengujian_presensi` sebagai DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT id_uji AS "ID Uji", id_batch AS "Batch",
               tanggal AS "Tanggal", waktu AS "Waktu",
               nisn_target AS "NISN Acuan", nama_target AS "Siswa Diuji",
               nisn_teridentifikasi AS "NISN Teridentifikasi",
               nama_teridentifikasi AS "Siswa Teridentifikasi",
               hasil AS "Hasil Uji", status_oklusi AS "Status Oklusi",
               model_digunakan AS "Model Penentu",
               ROUND(skor_jarak, 4) AS "Skor Jarak",
               status_konsensus AS "Konsensus"
        FROM log_pengujian_presensi
        ORDER BY id_uji DESC
        """,
        conn,
    )
    conn.close()
    return df


# Mengambil rincian batch pengujian foto CSV paling baru lengkap dengan JSON skor tiap model
def ambil_batch_pengujian_csv_terbaru():
    """Mengambil seluruh baris dari batch pengujian foto CSV terbaru beserta detail_model JSON."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id_batch, tanggal, waktu FROM log_pengujian_presensi ORDER BY id_uji DESC LIMIT 1"
    )
    header = cursor.fetchone()
    if not header:
        conn.close()
        return None, None, None, []

    batch_id, tanggal, waktu = header
    cursor.execute(
        """
        SELECT nisn_target, nama_target, nisn_teridentifikasi, nama_teridentifikasi,
               hasil, status_oklusi, model_digunakan, skor_jarak, status_konsensus, detail_model
        FROM log_pengujian_presensi
        WHERE id_batch = ?
        ORDER BY id_uji ASC
        """,
        (batch_id,),
    )
    rows = []
    for r in cursor.fetchall():
        try:
            detail_dict = json.loads(r[9]) if r[9] else {}
        except (TypeError, ValueError):
            detail_dict = {}
        rows.append(
            {
                "nisn_target": r[0],
                "nama_target": r[1],
                "nisn_teridentifikasi": r[2],
                "nama_teridentifikasi": r[3],
                "hasil": r[4],
                "status_oklusi": r[5],
                "model_digunakan": r[6],
                "skor_jarak": r[7],
                "status_konsensus": r[8],
                "detail_model": detail_dict,
            }
        )
    conn.close()
    return batch_id, tanggal, waktu, rows


# Menyimpan hasil perbandingan serentak 3 model (status, jarak, durasi ms) ke `log_komparasi_scan`
def simpan_log_komparasi(data_log):
    """Menyimpan log perbandingan serentak 3 model (status, jarak kosinus, durasi ms) ke `log_komparasi_scan`."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO log_komparasi_scan (
            tanggal, waktu, mode_oklusi, siswa_teridentifikasi,
            arcface_status, arcface_jarak, arcface_durasi,
            insight_status, insight_jarak, insight_durasi,
            facenet_status, facenet_jarak, facenet_durasi
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data_log["tanggal"], data_log["waktu"], data_log["mode_oklusi"], data_log["siswa_teridentifikasi"],
            data_log["arcface_status"], data_log["arcface_jarak"], data_log["arcface_durasi"],
            data_log["insight_status"], data_log["insight_jarak"], data_log["insight_durasi"],
            data_log["facenet_status"], data_log["facenet_jarak"], data_log["facenet_durasi"],
        ),
    )
    conn.commit()
    conn.close()


# Mengambil riwayat komparasi 3 model dari `log_komparasi_scan` sebagai DataFrame
def ambil_log_komparasi_df():
    """Mengambil riwayat komparasi pemindaian 3 model dari `log_komparasi_scan` sebagai DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT id_komparasi AS "ID", tanggal AS "Tanggal", waktu AS "Waktu",
               mode_oklusi AS "Kondisi Oklusi", siswa_teridentifikasi AS "Siswa Teridentifikasi",
               insight_status AS "InsightFace Status", ROUND(insight_jarak, 4) AS "InsightFace Jarak", ROUND(insight_durasi, 1) AS "InsightFace ms",
               arcface_status AS "ArcFace Status", ROUND(arcface_jarak, 4) AS "ArcFace Jarak", ROUND(arcface_durasi, 1) AS "ArcFace ms",
               facenet_status AS "FaceNet-512 Status", ROUND(facenet_jarak, 4) AS "FaceNet-512 Jarak", ROUND(facenet_durasi, 1) AS "FaceNet-512 ms"
        FROM log_komparasi_scan ORDER BY id_komparasi DESC
        """,
        conn,
    )
    conn.close()
    return df


# Menghapus data referensi siswa beserta log kehadirannya berdasarkan id_siswa
def hapus_siswa(id_siswa):
    """Menghapus data siswa dari `siswa_referensi` beserta catatan kehadirannya di `log_kehadiran`."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM log_kehadiran WHERE id_siswa = ?", (id_siswa,))
    cursor.execute("DELETE FROM siswa_referensi WHERE id_siswa = ?", (id_siswa,))
    conn.commit()
    conn.close()
    return True