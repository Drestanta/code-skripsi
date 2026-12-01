"""
Modul Prapemrosesan Citra Wajah (core/preprocessor.py)
------------------------------------------------------
Bertanggung jawab menyiapkan citra mentah sebelum masuk ke deteksi oklusi dan
ekstraksi embedding 512-D:
1. Koreksi orientasi EXIF, mirroring kamera, dan penyeragaman ukuran (maks 640 px).
2. Normalisasi pencahayaan adaptif (CLAHE pada kanal L-LAB + koreksi gamma).
3. Deteksi wajah bertingkat (SCRFD -> MTCNN -> Haar Cascade) dan pelurusan mata
   menggunakan transformasi affine.
"""

import time
import cv2  
import numpy as np
from PIL import Image, ImageOps
from deepface import DeepFace


# Membaca citra, memperbaiki rotasi EXIF, mirroring kamera opsional, dan mengecilkan resolusi maks 640 px
def perbaiki_orientasi_dan_resize(uploaded_file, is_mirror=False, max_size=640):
    """
    Membaca citra dari berkas/kamera, memperbaiki rotasi EXIF, melakukan pencerminan
    opsional (untuk input webcam), serta mengecilkan resolusi maks 640x640 piksel.
    Mengembalikan tuple (img_bgr untuk OpenCV, img_pil untuk tampilan Streamlit).
    """
    # Buka gambar dan terapkan orientasi EXIF agar foto HP tidak miring/terbalik
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img).convert("RGB")
    # Cerminkan horizontal bila berasal dari kamera langsung agar sesuai pratinjau
    if is_mirror:
        img = ImageOps.mirror(img)
    # Perkecil dimensi maksimum sambil mempertahankan rasio aspek (filter LANCZOS)
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    # Konversi format warna RGB (PIL) ke BGR (standar OpenCV)
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return img_bgr, img


# Meningkatkan kontras pencahayaan pada kanal L-LAB memakai CLAHE dan koreksi gamma adaptif
def perbaiki_iluminasi_adaptif(img_bgr):
    """
    Meningkatkan kontras pencahayaan pada kanal luminans (L) ruang warna LAB memakai
    CLAHE (clipLimit=2.2, grid 8x8). Jika citra terdeteksi gelap (mean L < 100) atau
    kontras ekstrem/backlight (std L > 60), koreksi gamma 0.72 ikut diterapkan.
    """
    try:
        # Pisahkan kanal pencahayaan (L) dari kanal warna (A, B) agar warna kulit tidak rusak
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        mean_l = float(np.mean(l_chan))
        std_l = float(np.std(l_chan))

        # Terapkan pemerataan histogram lokal adaptif (CLAHE) pada kanal L
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_chan)

        # Aktifkan pencerahan gamma 0.72 secara kondisional untuk foto redup atau backlight
        if mean_l < 100.0 or std_l > 60.0:
            gamma = 0.72
            table = np.array(
                [((i / 255.0) ** gamma) * 255 for i in range(256)],
                dtype=np.uint8,
            )
            l_clahe = cv2.LUT(l_clahe, table)

        # Gabungkan kembali kanal LAB dan kembalikan ke BGR
        merged = cv2.merge((l_clahe, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    except Exception:
        return img_bgr


# Meluruskan posisi wajah berdasarkan garis mata (rotasi affine) lalu memotong area bounding box
def _selaraskan_mata(img_bgr, bbox, eye_l, eye_r):
    """
    Meluruskan kemiringan kepala dengan transformasi rotasi affine berdasarkan
    posisi landmark mata kiri dan mata kanan, lalu memotong area bounding box wajah.
    """
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = bbox

    # Hitung sudut kemiringan garis antar-mata; putar citra bila miring > 1 derajat
    if eye_l is not None and eye_r is not None:
        dx = float(eye_r[0] - eye_l[0])
        dy = float(eye_r[1] - eye_l[1])
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) > 1.0:
            center = (
                float((eye_l[0] + eye_r[0]) / 2.0),
                float((eye_l[1] + eye_r[1]) / 2.0),
            )
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            img_bgr = cv2.warpAffine(
                img_bgr, rot_mat, (w_img, h_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )

    # Potong area wajah sesuai koordinat bounding box yang aman di dalam batas citra
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w_img, int(x + w))
    y2 = min(h_img, int(y + h))
    return img_bgr[y1:y2, x1:x2]


# Mendeteksi wajah secara bertingkat (SCRFD -> MTCNN -> Haar Cascade) dan menyelaraskan area wajah
def deteksi_dan_selaraskan_wajah(img_bgr, app_insight=None):
    """
    Deteksi wajah bertingkat (SCRFD -> MTCNN -> Haar Cascade),
    memilih bounding box wajah terluas, menambahkan padding 10%, lalu meluruskan mata (affine).
    Mengembalikan: (face_crop_bgr, bbox, backend_name, durasi_ms, valid).
    """
    t0 = time.perf_counter()
    h_img, w_img = img_bgr.shape[:2]

    # 1. Prioritas Utama: SCRFD (InsightFace) - cepat dan akurat lengkap dengan 5 landmark
    if app_insight is not None:
        try:
            faces = app_insight.get(img_bgr)
            if len(faces) > 0:
                # Pilih satu wajah terluas (subjek utama di depan kamera)
                wajah = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                x1, y1, x2, y2 = wajah.bbox.astype(int)
                # Beri margin 10% agar area dahi dan dagu tidak terpotong rapat
                pad_w = int((x2 - x1) * 0.10)
                pad_h = int((y2 - y1) * 0.10)
                x = max(0, x1 - pad_w)
                y = max(0, y1 - pad_h)
                w = min(w_img - x, (x2 - x1) + 2 * pad_w)
                h = min(h_img - y, (y2 - y1) + 2 * pad_h)

                eye_l = wajah.kps[0] if getattr(wajah, "kps", None) is not None and len(wajah.kps) > 0 else None
                eye_r = wajah.kps[1] if getattr(wajah, "kps", None) is not None and len(wajah.kps) > 1 else None
                crop = _selaraskan_mata(img_bgr, (x, y, w, h), eye_l, eye_r)
                durasi_ms = (time.perf_counter() - t0) * 1000.0
                if crop.size > 0:
                    return crop, (x, y, w, h), "SCRFD", durasi_ms, True
        except Exception:
            pass

    # 2. Cadangan Pertama: MTCNN (DeepFace) jika SCRFD tidak mendeteksi wajah
    try:
        face_objs = DeepFace.extract_faces(
            img_path=img_bgr, detector_backend="mtcnn", enforce_detection=False
        )
        if len(face_objs) > 0:
            best = max(face_objs, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
            fa = best["facial_area"]
            # Tolak hasil fallback palsu DeepFace yang mengembalikan hampir seluruh kanvas gambar
            if not (fa["w"] >= w_img * 0.95 and fa["h"] >= h_img * 0.95):
                bbox = (max(0, fa["x"]), max(0, fa["y"]), fa["w"], fa["h"])
                eye_l = fa.get("left_eye")
                eye_r = fa.get("right_eye")
                # DeepFace kadang menukar label left/right dari sudut pandang citra
                if eye_l and eye_r and eye_l[0] > eye_r[0]:
                    eye_l, eye_r = eye_r, eye_l
                crop = _selaraskan_mata(img_bgr, bbox, eye_l, eye_r)
                durasi_ms = (time.perf_counter() - t0) * 1000.0
                if crop.size > 0:
                    return crop, bbox, "MTCNN", durasi_ms, True
    except Exception:
        pass

    # 3. Cadangan Kedua: OpenCV Haar Cascade sebagai fallback terakhir
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
        if len(h_faces) > 0:
            x, y, w, h = max(h_faces, key=lambda f: f[2] * f[3])
            crop = img_bgr[y : y + h, x : x + w]
            durasi_ms = (time.perf_counter() - t0) * 1000.0
            if crop.size > 0:
                return crop, (int(x), int(y), int(w), int(h)), "Haar Cascade", durasi_ms, True
    except Exception:
        pass

    # Semua detektor gagal menemukan wajah
    durasi_ms = (time.perf_counter() - t0) * 1000.0
    return None, (0, 0, 0, 0), "Gagal", durasi_ms, False