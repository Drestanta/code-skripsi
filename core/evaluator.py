import json
import os
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.svm import SVC
from scipy.stats import chi2

from core.consensus_engine import hitung_jarak_cosine
from core.embedding_extractor import (
    ekstrak_deepface_model,
    ekstrak_insightface,
    inisialisasi_insightface,
)
from core.occlusion_detector import deteksi_oklusi_anatomis
from core.preprocessor import (
    deteksi_dan_selaraskan_wajah,
    perbaiki_iluminasi_adaptif,
    perbaiki_orientasi_dan_resize,
)

MODELS = ["InsightFace", "ArcFace", "Facenet512"]


def kalibrasi_eer(skor_genuine, skor_impostor):
    """
    Persamaan (2.5) & (2.6): Pemindaian tau in [0.00, 1.00] langkah 0.01
    untuk mencari titik Equal Error Rate (FAR ~= FRR).
    """
    gen = np.array(skor_genuine, dtype=np.float64)
    imp = np.array(skor_impostor, dtype=np.float64)
    if len(gen) == 0 or len(imp) == 0:
        return 0.50, 0.0

    best_tau = 0.50
    best_diff = float("inf")
    best_eer = 1.0

    for tau in np.arange(0.00, 1.01, 0.01):
        far = float(np.mean(imp <= tau))
        frr = float(np.mean(gen > tau))
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_tau = float(round(tau, 2))
            best_eer = (far + frr) / 2.0

    return best_tau, round(best_eer, 4)


def hitung_metrik_multikelas(y_true, y_pred):
    """Persamaan (2.7) s.d. (2.9): Akurasi, Presisi, Recall, F1-Score makro & mikro."""
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_mic, r_mic, f1_mic, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    return {
        "akurasi": round(acc * 100, 2),
        "presisi_makro": round(float(p_mac) * 100, 2),
        "recall_makro": round(float(r_mac) * 100, 2),
        "f1_makro": round(float(f1_mac) * 100, 2),
        "f1_mikro": round(float(f1_mic) * 100, 2),
    }


def uji_mcnemar_berpasangan(benar_a, benar_b, jumlah_pasangan=3):
    """Persamaan (2.11): Uji McNemar koreksi kontinuitas + koreksi Bonferroni."""
    a_arr = np.array(benar_a, dtype=bool)
    b_arr = np.array(benar_b, dtype=bool)
    b_val = int(np.sum(a_arr & (~b_arr)))
    c_val = int(np.sum((~a_arr) & b_arr))
    alpha_bonferroni = round(0.05 / jumlah_pasangan, 4)

    if (b_val + c_val) == 0:
        return {"b": b_val, "c": c_val, "chi2": 0.0, "p_value": 1.0, "signifikan": False}

    chi2_val = ((abs(b_val - c_val) - 1.0) ** 2) / (b_val + c_val)
    p_val = float(chi2.sf(chi2_val, df=1))
    return {
        "b": b_val,
        "c": c_val,
        "chi2": round(float(chi2_val), 4),
        "p_value": round(p_val, 4),
        "signifikan": bool(p_val < alpha_bonferroni),
    }


def hitung_rekomendasi_komposit(f1_dict, waktu_dict, w_list=(0.7, 0.5, 0.9)):
    """Persamaan (2.10): Skor Komposit Ternormalisasi S = w*F1_norm + (1-w)*(1 - t_norm)."""
    f1_vals = list(f1_dict.values())
    t_vals = list(waktu_dict.values())
    f1_min, f1_max = min(f1_vals), max(f1_vals)
    t_min, t_max = min(t_vals), max(t_vals)

    hasil = {}
    for w in w_list:
        skor_per_model = {}
        for m in MODELS:
            f1_norm = 1.0 if f1_max == f1_min else (f1_dict[m] - f1_min) / (f1_max - f1_min)
            t_norm = 0.0 if t_max == t_min else (waktu_dict[m] - t_min) / (t_max - t_min)
            s_val = w * f1_norm + (1.0 - w) * (1.0 - t_norm)
            skor_per_model[m] = round(float(s_val), 4)
        pemenang = max(skor_per_model, key=skor_per_model.get)
        hasil[f"w={w}"] = {"skor": skor_per_model, "terbaik": pemenang}
    return hasil


def _ekstrak_satu_citra(path_foto, app_insight, ulang_waktu=3):
    """Menjalankan prapemrosesan seragam dan mengukur waktu per tahap (warm-up dibuang)."""
    img_bgr, _ = perbaiki_orientasi_dan_resize(path_foto, is_mirror=False)
    img_bgr = perbaiki_iluminasi_adaptif(img_bgr)
    crop_bgr, _, backend, t_det, valid = deteksi_dan_selaraskan_wajah(img_bgr, app_insight)
    if not valid or crop_bgr is None:
        return None

    is_oklusi, status_oklusi, _ = deteksi_oklusi_anatomis(crop_bgr)
    vektor = {}
    t_eks = {}

    for model_name in MODELS:
        durasi_list = []
        emb_terakhir = None
        for _ in range(ulang_waktu + 1):  # iterasi ke-0 = warm-up run
            if model_name == "InsightFace":
                emb, dur = ekstrak_insightface(app_insight, crop_bgr, img_bgr)
            else:
                emb, dur = ekstrak_deepface_model(crop_bgr, model_name)
            emb_terakhir = emb
            durasi_list.append(dur)
        vektor[model_name] = emb_terakhir
        t_eks[model_name] = float(np.mean(durasi_list[1:])) if len(durasi_list) > 1 else durasi_list[0]

    return {
        "vektor": vektor,
        "t_deteksi_ms": t_det,
        "t_ekstraksi_ms": t_eks,
        "is_oklusi": is_oklusi,
        "status_oklusi": status_oklusi,
        "detector": backend,
    }


def jalankan_evaluasi_lfw(lfw_root, app_insight):
    """
    Jalur 1 (LFW):
    lfw_root/train_100/<subjek>/*.jpg
    lfw_root/cal_genuine_100/<subjek>/*.jpg & lfw_root/cal_unknown_50/<subjek>/*.jpg
    lfw_root/test_genuine_100/<subjek>/*.jpg & lfw_root/test_unknown_50/<subjek>/*.jpg
    """
    def muat_folder(subpath):
        full = os.path.join(lfw_root, subpath)
        data = []
        if not os.path.isdir(full):
            return data
        for subj in sorted(os.listdir(full)):
            subj_dir = os.path.join(full, subj)
            if not os.path.isdir(subj_dir):
                continue
            for fn in sorted(os.listdir(subj_dir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    res = _ekstrak_satu_citra(os.path.join(subj_dir, fn), app_insight, ulang_waktu=1)
                    if res is not None:
                        data.append({"label": subj, **res})
        return data

    train_data = muat_folder("train_100")
    cal_gen = muat_folder("cal_genuine_100")
    cal_unk = muat_folder("cal_unknown_50")
    test_gen = muat_folder("test_genuine_100")
    test_unk = muat_folder("test_unknown_50")

    if not train_data or not test_gen or not test_unk:
        return {"status": "Data LFW belum lengkap di folder yang ditentukan."}

    laporan_lfw = {}
    for m in MODELS:
        X_train = np.array([d["vektor"][m] for d in train_data])
        y_train = [d["label"] for d in train_data]

        clf = SVC(kernel="linear", probability=True, random_state=42)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t_train_ms = (time.perf_counter() - t0) * 1000.0

        # Kalibrasi tau* memakai skor ketidakyakinan (1 - max_prob)
        gen_scores = [1.0 - float(np.max(clf.predict_proba([d["vektor"][m]])[0])) for d in cal_gen] if cal_gen else [0.1]
        imp_scores = [1.0 - float(np.max(clf.predict_proba([d["vektor"][m]])[0])) for d in cal_unk] if cal_unk else [0.9]
        tau_star, eer = kalibrasi_eer(gen_scores, imp_scores)

        # Evaluasi Akhir (100 subjek terdaftar + 50 subjek tak terlatih)
        y_true, y_pred, waktu_uji = [], [], []
        for d in test_gen + test_unk:
            is_known = d in test_gen
            y_true.append(d["label"] if is_known else "Tidak Dikenali")

            t_m0 = time.perf_counter()
            probs = clf.predict_proba([d["vektor"][m]])[0]
            best_idx = int(np.argmax(probs))
            score = 1.0 - float(probs[best_idx])
            pred_label = clf.classes_[best_idx] if score <= tau_star else "Tidak Dikenali"
            t_match = (time.perf_counter() - t_m0) * 1000.0

            y_pred.append(pred_label)
            waktu_uji.append(d["t_deteksi_ms"] + d["t_ekstraksi_ms"][m] + t_match)

        metrik = hitung_metrik_multikelas(y_true, y_pred)
        tn_unk = sum(1 for yt, yp in zip(y_true[len(test_gen):], y_pred[len(test_gen):]) if yp == "Tidak Dikenali")
        penolakan_unk = round((tn_unk / len(test_unk)) * 100, 2)

        laporan_lfw[m] = {
            **metrik,
            "tau_eer": tau_star,
            "eer": eer,
            "penolakan_subjek_tak_terlatih_persen": penolakan_unk,
            "waktu_latih_svm_ms": round(t_train_ms, 2),
            "rerata_waktu_uji_ms": round(float(np.mean(waktu_uji)), 2),
        }

    terbaik_lfw = max(laporan_lfw, key=lambda k: laporan_lfw[k]["f1_makro"])
    return {"model": laporan_lfw, "model_terbaik_lfw": terbaik_lfw}