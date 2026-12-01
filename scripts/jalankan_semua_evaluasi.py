"""
Skrip CLI Eksekusi Evaluasi Lengkap Dua Jalur (scripts/jalankan_semua_evaluasi.py)
----------------------------------------------------------------------------------
Menjalankan proses evaluasi secara berurutan dari terminal tanpa membuka UI Streamlit:
1. Menyiapkan partisi dataset LFW (`data/lfw_200`) bila belum tersedia.
2. Menjalankan Evaluasi Jalur 1 (LFW Baseline SVM) -> `data/hasil_evaluasi_lfw.json`.
3. Menjalankan Evaluasi Jalur 2 (Dataset Folder SMK) -> `data/hasil_evaluasi.json`.
"""

import os
import sys

# Tambahkan direktori root proyek ke sys.path agar impor modul `core` selalu berhasil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.embedding_extractor import inisialisasi_insightface
from core.evaluator import jalankan_evaluasi_lfw, jalankan_evaluasi_smk, siapkan_dataset_lfw

if __name__ == "__main__":
    # Tahap 1: Pastikan partisi dataset LFW 200 subjek sudah tersedia
    if not os.path.isdir("data/lfw_200"):
        print("[1/3] Menyiapkan dataset baseline LFW (200 subjek)...")
        siapkan_dataset_lfw("data/lfw_200")

    # Muat model InsightFace buffalo_l sekali untuk dipakai di seluruh tahap evaluasi
    app_insight = inisialisasi_insightface()

    # Tahap 2: Latih classifier SVM per model dan evaluasi performa pada LFW
    print("[2/3] Menjalankan Evaluasi Jalur 1: LFW Baseline (SVM)...")
    res_lfw = jalankan_evaluasi_lfw("data/lfw_200", app_insight)
    print("Model Terbaik LFW:", res_lfw.get("model_terbaik_lfw"))

    # Tahap 3: Evaluasi dataset folder siswa SMK multi-kondisi (jika tersedia)
    print("[3/3] Menjalankan Evaluasi Jalur 2: Dataset Siswa SMK...")
    res_smk = jalankan_evaluasi_smk("data/smk_dataset", app_insight)
    if "rekomendasi_optimal" in res_smk:
        print("Rekomendasi Model Optimal Sekolah:", res_smk["rekomendasi_optimal"])
    else:
        print("Info SMK:", res_smk.get("status"))