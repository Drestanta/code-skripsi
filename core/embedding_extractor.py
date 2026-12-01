import time
import numpy as np
from deepface import DeepFace

try:
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False


def inisialisasi_insightface():
    """Memuat model InsightFace Buffalo_L via ONNX Runtime mode CPU."""
    if not HAS_INSIGHTFACE:
        return None
    try:
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        return app
    except Exception:
        return None


def _norm_l2(vec):
    arr = np.array(vec, dtype=np.float64).flatten()
    norm = np.linalg.norm(arr)
    return (arr / norm) if norm > 0 else arr


def ekstrak_insightface(app_insight, img_bgr_full, _unused=None):
    """
    Ekstraksi vektor 512-D InsightFace (Buffalo_L ONNX) langsung dari citra penuh
    agar alignment 5-point landmark internal InsightFace berjalan akurat.
    """
    if app_insight is None or img_bgr_full is None:
        return None, 0.0
    t0 = time.perf_counter()
    try:
        faces = app_insight.get(img_bgr_full)
        durasi_ms = (time.perf_counter() - t0) * 1000.0
        if len(faces) > 0:
            wajah = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return _norm_l2(wajah.embedding), durasi_ms
    except Exception:
        pass
    return None, 0.0


def ekstrak_deepface_model(img_path_or_bgr, model_name):
    """Ekstraksi embedding 512-D ArcFace atau Facenet512 via DeepFace."""
    t0 = time.perf_counter()
    res = DeepFace.represent(
        img_path=img_path_or_bgr,
        model_name=model_name,
        detector_backend="skip",
        enforce_detection=False,
    )
    durasi_ms = (time.perf_counter() - t0) * 1000.0
    return _norm_l2(res[0]["embedding"]), durasi_ms