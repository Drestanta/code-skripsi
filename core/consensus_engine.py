"""
Modul Pencocokan & Mesin Konsensus Identitas (core/consensus_engine.py)
-----------------------------------------------------------------------
Menghitung jarak kemiripan embedding menggunakan Cosine Distance dan mengambil
keputusan pengenalan wajah melalui mekanisme Single Identity Consensus Lock
pada tiga model (InsightFace, ArcFace, FaceNet-512).
"""

import time
import numpy as np


# Menghitung jarak kemiripan kosinus (Cosine Distance) antara dua vektor embedding 512-D
def hitung_jarak_cosine(v1, v2):
    """
    Menghitung Cosine Distance antara dua vektor embedding (Persamaan 2.2):
        d(u, v) = 1 - (u · v) / (||u|| * ||v||)
    Rentang keluaran [0.0, 2.0]; nilai semakin kecil berarti wajah semakin mirip.
    """
    vec1 = np.array(v1, dtype=np.float64)
    vec2 = np.array(v2, dtype=np.float64)
    n1 = np.linalg.norm(vec1)
    n2 = np.linalg.norm(vec2)
    # Jika salah satu vektor bernilai nol, kembalikan jarak maksimal standar 1.0
    if n1 == 0 or n2 == 0:
        return 1.0
    cos_sim = float(np.clip(np.dot(vec1 / n1, vec2 / n2), -1.0, 1.0))
    return float(max(0.0, min(2.0, 1.0 - cos_sim)))


# Menjalankan konsensus identitas tunggal (Single Identity Consensus Lock) untuk 3 model AI
def evaluasi_konsensus(
    daftar_siswa,
    vektor_hasil,
    ambang_batas,
    primary_anchor="InsightFace",
):
    """
    Algoritma Single Identity Consensus Lock (Subbab 2.2.12):
    1. Mengunci 1 kandidat siswa terdekat berdasarkan model penentu utama (primary_anchor).
    2. Menguji jarak kosinus ketiga model pada kandidat tunggal yang sama tersebut.
    3. Kandidat dinyatakan lolos jika primary_anchor lolos ambang ATAU minimal 2/3 model sepakat.
    Mengembalikan: (kandidat_terbaik, siswa_lolos, hasil_komparasi, status_konsensus, durasi_matching_ms).
    """
    t0 = time.perf_counter()
    kandidat_terbaik = None
    jarak_terkecil = float("inf")

    # Jika embedding model anchor utama gagal diekstrak, otomatis gunakan ArcFace sebagai cadangan
    if primary_anchor not in vektor_hasil or vektor_hasil[primary_anchor] is None:
        primary_anchor = "ArcFace"

    # Tahap 1: Cari & kunci satu kandidat siswa dengan jarak kosinus paling dekat pada primary_anchor
    for s in daftar_siswa:
        v_dict = s.get("vektor_dict", {})
        v_ref = v_dict.get(primary_anchor)
        if v_ref is not None and len(vektor_hasil[primary_anchor]) == len(v_ref):
            jarak = hitung_jarak_cosine(vektor_hasil[primary_anchor], v_ref)
            if jarak < jarak_terkecil:
                jarak_terkecil = jarak
                kandidat_terbaik = s

    hasil_komparasi = {}
    siswa_lolos = None

    # Tahap 2: Evaluasi kandidat tunggal yang sama pada ketiga model secara serentak
    if kandidat_terbaik is not None:
        v_dict = kandidat_terbaik.get("vektor_dict", {})
        for model_key in ["InsightFace", "ArcFace", "Facenet512"]:
            v_uji = vektor_hasil.get(model_key)
            v_ref = v_dict.get(model_key)
            tau = ambang_batas.get(model_key, 0.50)

            if v_uji is not None and v_ref is not None and len(v_uji) == len(v_ref):
                jarak = hitung_jarak_cosine(v_uji, v_ref)
            else:
                jarak = 1.0

            hasil_komparasi[model_key] = {
                "jarak": jarak,
                "threshold": tau,
                "status": "Dikenali" if jarak <= tau else "Ditolak",
            }

        # Tahap 3: Keputusan akhir konsensus (anchor lolos ATAU mayoritas >= 2 dari 3 model lolos)
        total_sepakat = sum(1 for m in hasil_komparasi.values() if m["status"] == "Dikenali")
        anchor_lolos = hasil_komparasi.get(primary_anchor, {}).get("status") == "Dikenali"
        if anchor_lolos or total_sepakat >= 2:
            siswa_lolos = kandidat_terbaik

    durasi_matching_ms = (time.perf_counter() - t0) * 1000.0
    status_konsensus = f"{sum(1 for m in hasil_komparasi.values() if m['status'] == 'Dikenali')}/3"
    return kandidat_terbaik, siswa_lolos, hasil_komparasi, status_konsensus, durasi_matching_ms