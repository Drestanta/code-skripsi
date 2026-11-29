import time
import cv2
import numpy as np
from deepface import DeepFace

try:
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False


def inisialisasi_insightface():
    """Memuat model InsightFace Buffalo_L via ONNX Runtime pada mode CPU."""
    if not HAS_INSIGHTFACE:
        return None
    try:
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        return app
    except Exception:
        return None


def _norm_l2(vec):
    arr = np.array(vec, dtype=np.float64).flatten()
    norm = np.linalg.norm(arr)
    return (arr / norm) if norm > 0 else arr


def ekstrak_insightface(app_insight, face_bgr, full_img_bgr=None):
    """
    Ekstraksi vektor 512-D InsightFace (Buffalo_L ONNX).
    Mengutamakan model pengenal langsung pada wajah terpotong (112x112)
    agar waktu ekstraksi terpisah dari tahap deteksi.
    """
    if app_insight is None:
        return None, 0.0

    t0 = time.perf_counter()
    try:
        rec_model = app_insight.models.get("recognition") if hasattr(app_insight, "models") else None
        if rec_model is not None and face_bgr is not None and face_bgr.size > 0:
            aligned_112 = cv2.resize(face_bgr, (112, 112), interpolation=cv2.INTER_AREA)
            emb = rec_model.get_feat(aligned_112)
            durasi_ms = (time.perf_counter() - t0) * 1000.0
            return _norm_l2(emb), durasi_ms
    except Exception:
        pass

    # Cadangan jika memanggil pipeline penuh pada citra penuh
    try:
        target = full_img_bgr if full_img_bgr is not None else face_bgr
        faces = app_insight.get(target)
        durasi_ms = (time.perf_counter() - t0) * 1000.0
        if len(faces) > 0:
            wajah = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return _norm_l2(wajah.embedding), durasi_ms
    except Exception:
        pass

    return None, 0.0


def ekstrak_deepface_model(face_bgr, model_name):
    """
    Ekstraksi embedding 512-D melalui DeepFace (ArcFace atau Facenet512)
    tanpa deteksi ulang (detector_backend='skip').
    """
    t0 = time.perf_counter()
    res = DeepFace.represent(
        img_path=face_bgr,
        model_name=model_name,
        detector_backend="skip",
        enforce_detection=False,
    )
    durasi_ms = (time.perf_counter() - t0) * 1000.0
    return _norm_l2(res[0]["embedding"]), durasi_ms