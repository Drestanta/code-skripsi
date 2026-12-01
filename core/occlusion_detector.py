"""
Modul Deteksi Oklusi Anatomis (core/occlusion_detector.py)
----------------------------------------------------------
Mendeteksi penutupan area wajah bagian bawah (Masker atau Oklusi Tangan) secara
heuristik pada ruang warna YCrCb untuk menentukan apakah sistem perlu mengaktifkan
ambang batas adaptif (tau_oklusi).
"""

import cv2
import numpy as np


# Mendeteksi oklusi wajah bagian bawah (Masker atau Oklusi Tangan) pada ruang warna YCrCb
def deteksi_oklusi_anatomis(face_bgr):
    """
    Verifikasi Anatomis Bertingkat pada ruang warna YCrCb (133 <= Cr <= 173, 77 <= Cb <= 127):
    1. Disparitas kulit wajah bawah (0.48h - 0.95h) < 0.25 -> Masker.
    2. Selisih rona mukosa bibir Delta Cr (persentil ke-75 bibir - median dahi) < 4.0 -> Oklusi Tangan.
    3. Selain itu -> Normal.
    Mengembalikan: (is_occluded: bool, status_label: str, detail: dict).
    """
    try:
        fh, fw = face_bgr.shape[:2]
        # Abaikan potongan wajah yang terlalu kecil agar pembacaan ROI tidak bias
        if fh < 40 or fw < 40:
            return False, "Normal", {"rasio_kulit_bawah": 1.0, "delta_cr": 99.0}

        # Tentukan 3 Region of Interest (ROI): dahi, wajah bagian bawah, dan area bibir
        dahi_roi = face_bgr[int(fh * 0.05) : int(fh * 0.35), int(fw * 0.20) : int(fw * 0.80)]
        bawah_roi = face_bgr[int(fh * 0.48) : int(fh * 0.95), int(fw * 0.15) : int(fw * 0.85)]
        bibir_roi = face_bgr[int(fh * 0.62) : int(fh * 0.85), int(fw * 0.25) : int(fw * 0.75)]

        if dahi_roi.size == 0 or bawah_roi.size == 0 or bibir_roi.size == 0:
            return False, "Normal", {"rasio_kulit_bawah": 1.0, "delta_cr": 99.0}

        # Konversi ketiga ROI ke ruang warna YCrCb untuk segmentasi kulit & rona merah bibir
        ycrcb_dahi = cv2.cvtColor(dahi_roi, cv2.COLOR_BGR2YCrCb)
        ycrcb_bawah = cv2.cvtColor(bawah_roi, cv2.COLOR_BGR2YCrCb)
        ycrcb_bibir = cv2.cvtColor(bibir_roi, cv2.COLOR_BGR2YCrCb)

        # Rentang standar piksel kulit manusia pada YCrCb
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)

        # Hitung proporsi piksel kulit yang terlihat di wajah bagian bawah
        mask_bawah = cv2.inRange(ycrcb_bawah, lower_skin, upper_skin)
        rasio_kulit_bawah = float(np.sum(mask_bawah > 0) / mask_bawah.size)

        # Persamaan (2.4): Delta Cr = Cr_bibir^(75%) - median(Cr_dahi) untuk deteksi tertutup tangan
        cr_dahi_med = float(np.median(ycrcb_dahi[:, :, 1]))
        cr_bibir_75 = float(np.percentile(ycrcb_bibir[:, :, 1], 75))
        delta_cr = cr_bibir_75 - cr_dahi_med

        detail = {
            "rasio_kulit_bawah": round(rasio_kulit_bawah, 4),
            "delta_cr": round(delta_cr, 4),
        }

        # Aturan 1: Bila kulit bawah wajah sangat sedikit (< 25%), tandai sebagai Masker
        if rasio_kulit_bawah < 0.25:
            return True, "Masker", detail

        # Aturan 2: Bila kulit terdeteksi tetapi kontras rona bibir hilang (< 4.0), tandai Oklusi Tangan
        if delta_cr < 4.0:
            return True, "Oklusi Tangan", detail

        return False, "Normal", detail
    except Exception:
        return False, "Normal", {"rasio_kulit_bawah": 1.0, "delta_cr": 99.0}