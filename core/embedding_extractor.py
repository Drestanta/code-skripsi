"""
Modul Ekstraksi Embedding Wajah 512-D (core/embedding_extractor.py)
-------------------------------------------------------------------
Mengubah citra wajah menjadi vektor fitur numerik 512 dimensi ternormalisasi L2
menggunakan tiga arsitektur model pembanding:
1. InsightFace (buffalo_l / ONNX Runtime CPU).
2. ArcFace (melalui pustaka DeepFace).
3. FaceNet-512 (melalui pustaka DeepFace).
"""

import time
import numpy as np
from deepface import DeepFace

# Pengecekan ketersediaan pustaka InsightFace secara aman
try:
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False


# Memuat model InsightFace buffalo_l (SCRFD + ResNet-50) menggunakan ONNX Runtime CPU
def inisialisasi_insightface():
    """
    Memuat model InsightFace paket buffalo_l (detektor SCRFD + pengenal ResNet-50)
    menggunakan ONNX Runtime pada CPU agar dapat berjalan tanpa GPU khusus.
    """
    if not HAS_INSIGHTFACE:
        return None
    try:
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        return app
    except Exception:
        return None


# Melakukan normalisasi panjang vektor ke skala L2 (unit vector) sebelum pencocokan kosinus
def _norm_l2(vec):
    """
    Menormalisasi vektor embedding ke panjang satuan (norm L2 = 1) agar perhitungan
    jarak kosinus antar-model berada pada skala yang stabil dan setara.
    """
    arr = np.array(vec, dtype=np.float64).flatten()
    norm = np.linalg.norm(arr)
    return (arr / norm) if norm > 0 else arr


# Mengekstrak vektor fitur wajah 512-D menggunakan InsightFace langsung dari citra penuh
def ekstrak_insightface(app_insight, img_bgr_full, _unused=None):
    """
    Ekstraksi vektor 512-D InsightFace (Buffalo_L ONNX) langsung dari citra penuh
    agar alignment 5-point landmark internal InsightFace berjalan akurat.
    Mengembalikan tuple (embedding_512d_ternormalisasi, durasi_ms).
    """
    if app_insight is None or img_bgr_full is None:
        return None, 0.0
    t0 = time.perf_counter()
    try:
        faces = app_insight.get(img_bgr_full)
        durasi_ms = (time.perf_counter() - t0) * 1000.0
        if len(faces) > 0:
            # Ambil wajah terbesar apabila terdapat lebih dari satu orang di dalam frame
            wajah = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return _norm_l2(wajah.embedding), durasi_ms
    except Exception:
        pass
    return None, 0.0


# Mengekstrak vektor fitur wajah 512-D menggunakan model ArcFace atau Facenet512 via DeepFace
def ekstrak_deepface_model(img_path_or_bgr, model_name):
    """
    Ekstraksi vektor embedding 512-D untuk model ArcFace atau Facenet512 via DeepFace.
    Menggunakan detector_backend='skip' karena wajah sudah dideteksi & dipotong pada
    tahap prapemrosesan sebelumnya. Mengembalikan (embedding_512d, durasi_ms).
    """
    t0 = time.perf_counter()
    res = DeepFace.represent(
        img_path=img_path_or_bgr,
        model_name=model_name,
        detector_backend="skip",
        enforce_detection=False,
    )
    durasi_ms = (time.perf_counter() - t0) * 1000.0
    return _norm_l2(res[0]["embedding"]), durasi_ms