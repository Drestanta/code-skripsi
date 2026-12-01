"""
Skrip CLI Penyiapan Dataset Baseline LFW (scripts/siapkan_dataset_lfw.py)
-------------------------------------------------------------------------
Menjalankan pengunduhan dan partisi deterministik (seed=42) dataset LFW menjadi
200 subjek (100 subjek referensi latih/kalibrasi/uji + 50 subjek kalibrasi asing
+ 50 subjek uji asing) pada folder `data/lfw_200`.
"""

import os
import sys

# Tambahkan direktori root proyek ke sys.path agar modul `core` dapat diimpor dari CLI
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.evaluator import siapkan_dataset_lfw

# Titik masuk skrip CLI untuk mengunduh dan mempartisi dataset LFW menjadi 200 subjek
if __name__ == "__main__":
    print("Mengunduh dan mempartisi dataset baseline LFW (200 subjek)...")
    manifest = siapkan_dataset_lfw(target_dir="data/lfw_200", seed=42)
    print("Selesai! Ringkasan dataset LFW:")
    for k, v in manifest.items():
        print(f"  - {k}: {v}")