import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.evaluator import siapkan_dataset_lfw

if __name__ == "__main__":
    print("Mengunduh dan mempartisi dataset baseline LFW (200 subjek)...")
    manifest = siapkan_dataset_lfw(target_dir="data/lfw_200", seed=42)
    print("Selesai! Ringkasan dataset LFW:")
    for k, v in manifest.items():
        print(f"  - {k}: {v}")