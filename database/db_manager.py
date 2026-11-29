import json
import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_NAME = os.path.join(BASE_DIR, "presensi_smk.db")


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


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

    conn.commit()
    conn.close()


def simpan_siswa_multi_model(nisn, nama_siswa, kelas, vektor_dict, berkacamata=0, foto_bytes=None):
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


def ambil_semua_siswa():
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


def catat_presensi(id_siswa, nama_siswa, model="InsightFace", skor_jarak=0.0, status_oklusi="Normal", status_konsensus="3/3"):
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


def ambil_log_presensi_df():
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT id_presensi AS "ID", nama_siswa AS "Nama Siswa", tanggal AS "Tanggal",
               waktu_masuk AS "Jam Masuk", status AS "Status",
               status_oklusi AS "Status Oklusi", model_digunakan AS "Model Penentu",
               ROUND(skor_jarak, 4) AS "Skor Jarak", status_konsensus AS "Konsensus"
        FROM log_kehadiran ORDER BY id_presensi DESC
        """,
        conn,
    )
    conn.close()
    return df


def simpan_log_komparasi(data_log):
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


def ambil_log_komparasi_df():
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


def hapus_siswa(id_siswa):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM log_kehadiran WHERE id_siswa = ?", (id_siswa,))
    cursor.execute("DELETE FROM siswa_referensi WHERE id_siswa = ?", (id_siswa,))
    conn.commit()
    conn.close()
    return True