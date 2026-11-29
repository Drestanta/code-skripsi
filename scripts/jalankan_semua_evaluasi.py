import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.embedding_extractor import inisialisasi_insightface
from core.evaluator import jalankan_evaluasi_lfw, jalankan_evaluasi_smk, siapkan_dataset_lfw

if __name__ == "__main__":
    if not os.path.isdir("data/lfw_200"):
        print("[1/3] Menyiapkan dataset baseline LFW (200 subjek)...")
        siapkan_dataset_lfw("data/lfw_200")

    app_insight = inisialisasi_insightface()

    print("[2/3] Menjalankan Evaluasi Jalur 1: LFW Baseline (SVM)...")
    res_lfw = jalankan_evaluasi_lfw("data/lfw_200", app_insight)
    print("Model Terbaik LFW:", res_lfw.get("model_terbaik_lfw"))

    print("[3/3] Menjalankan Evaluasi Jalur 2: Dataset Siswa SMK...")
    res_smk = jalankan_evaluasi_smk("data/smk_dataset", app_insight)
    if "rekomendasi_optimal" in res_smk:
        print("Rekomendasi Model Optimal Sekolah:", res_smk["rekomendasi_optimal"])
    else:
        print("Info SMK:", res_smk.get("status"))