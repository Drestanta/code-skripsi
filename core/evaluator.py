"""
Modul Evaluasi Empiris & Statistik Model AI (core/evaluator.py)
---------------------------------------------------------------
Menangani seluruh perhitungan evaluasi BAB IV pada dua jalur terpisah:
- Jalur 1 (Dataset Baseline LFW): penyiapan 200 subjek, pelatihan Linear SVM per model,
  kalibrasi ambang EER, pengujian open-set (100 terlatih vs 50 asing), dan uji satuan 1 citra.
- Jalur 2 (Dataset Siswa SMK): evaluasi berbasis folder multi-kondisi maupun simulasi
  perturbasi 6 kondisi terkontrol pada 31 foto CSV, termasuk metrik multikelas
  (Akurasi, Presisi, Recall, F1-Score), Uji Statistik McNemar (Bonferroni), dan
  Skor Komposit S untuk penentuan rekomendasi model optimal.
"""

import csv
import json
import os
import random
import shutil
import tempfile
import time
import cv2
import joblib
import numpy as np
from scipy.stats import chi2
from sklearn.datasets import fetch_lfw_people, get_data_home
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.svm import SVC

from core.consensus_engine import hitung_jarak_cosine
from core.embedding_extractor import (
    ekstrak_deepface_model,
    ekstrak_insightface,
)
from core.occlusion_detector import deteksi_oklusi_anatomis
from core.preprocessor import (
    deteksi_dan_selaraskan_wajah,
    perbaiki_iluminasi_adaptif,
    perbaiki_orientasi_dan_resize,
)

# Daftar tiga model pengenalan wajah yang dibandingkan secara serentak
MODELS = ["InsightFace", "ArcFace", "Facenet512"]


# Mengunduh dan mempartisi dataset LFW menjadi 200 subjek (100 latih/uji + 50 kalibrasi asing + 50 uji asing)
def siapkan_dataset_lfw(target_dir="data/lfw_200", seed=42):
    """
    Mengunduh dataset baseline LFW melalui scikit-learn (lfw_home/lfw_funneled)
    lalu menyalin tepat 200 subjek ke target_dir secara hemat RAM:
    - 100 subjek (min. 7 foto): train_100 (maks. 8 foto), cal_genuine_100 (1 foto), test_genuine_100 (1 foto)
    - 50 subjek berbeda: cal_unknown_50
    - 50 subjek berbeda: test_unknown_50
    """
    import ssl
    import urllib.request
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass

    data_home = get_data_home()
    lfw_funneled_dir = os.path.join(data_home, "lfw_home", "lfw_funneled")

    if not os.path.isdir(lfw_funneled_dir):
        try:
            fetch_lfw_people(min_faces_per_person=100, download_if_missing=True)
        except Exception:
            ssl._create_default_https_context = ssl._create_unverified_context
            urllib.request._opener = None
            fetch_lfw_people(min_faces_per_person=100, download_if_missing=True)

    if not os.path.isdir(lfw_funneled_dir):
        raise RuntimeError(f"Direktori LFW tidak ditemukan di: {lfw_funneled_dir}")

    semua_subjek = {}
    for nama in sorted(os.listdir(lfw_funneled_dir)):
        folder = os.path.join(lfw_funneled_dir, nama)
        if not os.path.isdir(folder):
            continue
        fotos = [
            os.path.join(folder, f)
            for f in sorted(os.listdir(folder))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if fotos:
            semua_subjek[nama] = fotos

    rng = random.Random(seed)
    kandidat_multi = [k for k, v in semua_subjek.items() if len(v) >= 7]
    if len(kandidat_multi) < 100:
        kandidat_multi = [k for k, v in semua_subjek.items() if len(v) >= 3]
    rng.shuffle(kandidat_multi)
    subjek_100 = kandidat_multi[:100]

    sisa_subjek = [k for k in semua_subjek.keys() if k not in set(subjek_100)]
    rng.shuffle(sisa_subjek)
    subjek_cal_50 = sisa_subjek[:50]
    subjek_test_50 = sisa_subjek[50:100]

    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)

    for sd in ["train_100", "cal_genuine_100", "test_genuine_100", "cal_unknown_50", "test_unknown_50"]:
        os.makedirs(os.path.join(target_dir, sd), exist_ok=True)

    total_train, total_cal_gen, total_test_gen = 0, 0, 0
    for subj in subjek_100:
        fotos = list(semua_subjek[subj])
        rng.shuffle(fotos)
        f_cal, f_test, f_train_list = fotos[0], fotos[1], fotos[2:10]

        for dst_sub, files in [
            ("cal_genuine_100", [f_cal]),
            ("test_genuine_100", [f_test]),
            ("train_100", f_train_list),
        ]:
            d = os.path.join(target_dir, dst_sub, subj)
            os.makedirs(d, exist_ok=True)
            for src in files:
                shutil.copy2(src, os.path.join(d, os.path.basename(src)))

        total_cal_gen += 1
        total_test_gen += 1
        total_train += len(f_train_list)

    for subj in subjek_cal_50:
        d = os.path.join(target_dir, "cal_unknown_50", subj)
        os.makedirs(d, exist_ok=True)
        shutil.copy2(semua_subjek[subj][0], os.path.join(d, os.path.basename(semua_subjek[subj][0])))

    for subj in subjek_test_50:
        d = os.path.join(target_dir, "test_unknown_50", subj)
        os.makedirs(d, exist_ok=True)
        shutil.copy2(semua_subjek[subj][0], os.path.join(d, os.path.basename(semua_subjek[subj][0])))

    manifest = {
        "total_subjek": 200,
        "subjek_referensi_latih": len(subjek_100),
        "citra_train_100": total_train,
        "citra_cal_genuine_100": total_cal_gen,
        "citra_test_genuine_100": total_test_gen,
        "subjek_cal_unknown_50": len(subjek_cal_50),
        "subjek_test_unknown_50": len(subjek_test_50),
    }
    with open(os.path.join(target_dir, "manifest_lfw.json"), "w", encoding="utf-8") as fm:
        json.dump(manifest, fm, indent=2)
    return manifest


# Mencari ambang batas optimal (tau_eer) yang menyamakan False Acceptance Rate (FAR) dan False Rejection Rate (FRR)
def kalibrasi_eer(skor_genuine, skor_impostor):
    """Persamaan (2.5) & (2.6): Mencari titik temu FAR dan FRR (EER)."""
    gen = np.array(skor_genuine, dtype=np.float64)
    imp = np.array(skor_impostor, dtype=np.float64)
    if len(gen) == 0 or len(imp) == 0:
        return 0.50, 0.0

    best_tau, best_diff, best_eer = 0.50, float("inf"), 1.0
    for tau in np.arange(0.00, 1.01, 0.01):
        far = float(np.mean(imp <= tau))
        frr = float(np.mean(gen > tau))
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_tau = float(round(tau, 2))
            best_eer = (far + frr) / 2.0
    return best_tau, round(best_eer, 4)


# Menghitung metrik evaluasi multikelas: Akurasi, Presisi Makro, Recall Makro, F1-Score Makro & Mikro (%)
def hitung_metrik_multikelas(y_true, y_pred):
    """Persamaan (2.7) s.d. (2.9): Akurasi, Presisi, Recall, F1-Score makro & mikro."""
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_mic, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    return {
        "akurasi": round(acc * 100, 2),
        "presisi_makro": round(float(p_mac) * 100, 2),
        "recall_makro": round(float(r_mac) * 100, 2),
        "f1_makro": round(float(f1_mac) * 100, 2),
        "f1_mikro": round(float(f1_mic) * 100, 2),
    }


# Menjalankan uji signifikansi statistik McNemar berpasangan dengan koreksi kontinuitas dan Bonferroni
def uji_mcnemar_berpasangan(benar_a, benar_b, jumlah_pasangan=3):
    """Persamaan (2.11): Uji McNemar koreksi kontinuitas + Bonferroni alpha'=0.0167."""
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


# Menyaring model pada bidang Pareto (memaksimalkan F1-Score Makro dan meminimalkan waktu CPU)
def hitung_status_pareto(f1_dict, waktu_dict):
    """
    Menentukan status dominansi bidang Pareto (Subbab 2.2.14 & 3.9):
    Model B dinyatakan 'Terdominasi' apabila ada Model A dengan F1_A >= F1_B dan
    waktu_A <= waktu_B (minimal satu ketat). Model yang tidak terdominasi berstatus 'Pareto Optimal'.
    """
    status = {}
    for m_b in MODELS:
        f1_b = float(f1_dict.get(m_b, 0.0))
        t_b = float(waktu_dict.get(m_b, float("inf")))
        didominasi_oleh = []
        for m_a in MODELS:
            if m_a == m_b:
                continue
            f1_a = float(f1_dict.get(m_a, 0.0))
            t_a = float(waktu_dict.get(m_a, float("inf")))
            if (f1_a >= f1_b and t_a <= t_b) and (f1_a > f1_b or t_a < t_b):
                didominasi_oleh.append(m_a)
        if didominasi_oleh:
            status[m_b] = f"Terdominasi ({', '.join(didominasi_oleh)})"
        else:
            status[m_b] = "Pareto Optimal"
    return status


# Menghitung skor komposit S = w*F1_norm + (1-w)*(1 - t_norm) untuk menentukan model paling optimal
def hitung_rekomendasi_komposit(f1_dict, waktu_dict, w_list=(0.7, 0.5, 0.9)):
    """Persamaan (2.10): Skor Komposit S = w*F1_norm + (1-w)*(1 - t_norm)."""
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


# Mengekstrak 3 embedding, status oklusi, dan rerata waktu CPU dari satu file foto untuk keperluan evaluasi
def _ekstrak_satu_citra(path_foto, app_insight, ulang_waktu=3):
    """
    Menjalankan pipeline lengkap pada satu file citra untuk kebutuhan evaluasi:
    prapemrosesan -> deteksi & pelurusan wajah -> deteksi oklusi -> ekstraksi 3 embedding
    beserta pengukuran rerata waktu CPU (dengan 1x warm-up run).
    """
    img_bgr, _ = perbaiki_orientasi_dan_resize(path_foto, is_mirror=False)
    img_bgr = perbaiki_iluminasi_adaptif(img_bgr)
    crop_bgr, _, backend, t_det, valid = deteksi_dan_selaraskan_wajah(img_bgr, app_insight)
    if not valid or crop_bgr is None:
        return None

    is_oklusi, status_oklusi, _ = deteksi_oklusi_anatomis(crop_bgr)
    vektor, t_eks = {}, {}

    for model_name in MODELS:
        durasi_list = []
        emb_terakhir = None
        for _ in range(ulang_waktu + 1):  # iterasi ke-0 = warm-up run
            if model_name == "InsightFace":
                emb, dur = ekstrak_insightface(app_insight, img_bgr)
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


# Menghitung prediksi kelas teratas dan skor ketidakpastian SVM (1 - probabilitas) untuk open-set LFW
def _skor_ketidakpastian_svm(clf, vec, pakai_probabilitas):
    """
    Menghitung label prediksi teratas dan skor ketidakpastian (1 - probabilitas)
    dari classifier SVM untuk penolakan open-set (subjek tak terlatih) pada LFW.
    Nilai skor lebih rendah berarti keyakinan prediksi lebih tinggi.
    """
    if pakai_probabilitas:
        probs = clf.predict_proba([vec])[0]
        idx = int(np.argmax(probs))
        return clf.classes_[idx], 1.0 - float(probs[idx])
    margins = clf.decision_function([vec])[0]
    idx = int(np.argmax(margins))
    prob_approx = 1.0 / (1.0 + float(np.exp(-margins[idx])))
    return clf.classes_[idx], 1.0 - prob_approx


# Menjalankan evaluasi Jalur 1 (LFW): melatih SVM per model, kalibrasi EER, dan menguji penolakan subjek asing
def jalankan_evaluasi_lfw(
    lfw_root="data/lfw_200",
    app_insight=None,
    output_json_path="data/hasil_evaluasi_lfw.json",
    model_dir="data/models_lfw",
):
    """Jalur 1 (LFW): Latih SVM 100 subjek, kalibrasi EER 50 subjek, uji 50 subjek tak terlatih."""
    # Fungsi bantu memuat dan mengekstrak seluruh citra wajah dari satu subfolder partisi LFW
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
                    if res is not None and all(res["vektor"].get(m) is not None for m in MODELS):
                        data.append({"label": subj, **res})
        return data

    train_data = muat_folder("train_100")
    cal_gen = muat_folder("cal_genuine_100")
    cal_unk = muat_folder("cal_unknown_50")
    test_gen = muat_folder("test_genuine_100")
    test_unk = muat_folder("test_unknown_50")

    if not train_data or not test_gen or not test_unk:
        return {"status": "Data LFW di folder belum lengkap. Jalankan penyiapan dataset LFW terlebih dahulu."}

    os.makedirs(model_dir, exist_ok=True)
    _, counts = np.unique([d["label"] for d in train_data], return_counts=True)
    pakai_prob = bool(np.min(counts) >= 5)

    laporan_lfw = {}
    for m in MODELS:
        X_train = np.array([d["vektor"][m] for d in train_data])
        y_train = [d["label"] for d in train_data]

        clf = SVC(kernel="linear", probability=pakai_prob, random_state=42)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t_train_ms = (time.perf_counter() - t0) * 1000.0
        joblib.dump(clf, os.path.join(model_dir, f"svm_lfw_{m}.pkl"))

        gen_scores = [_skor_ketidakpastian_svm(clf, d["vektor"][m], pakai_prob)[1] for d in cal_gen]
        imp_scores = [_skor_ketidakpastian_svm(clf, d["vektor"][m], pakai_prob)[1] for d in cal_unk]
        tau_star, eer = kalibrasi_eer(gen_scores, imp_scores)

        y_true, y_pred, waktu_uji = [], [], []
        for idx_i, d in enumerate(test_gen + test_unk):
            is_known = idx_i < len(test_gen)
            y_true.append(d["label"] if is_known else "Tidak Dikenali")

            t_m0 = time.perf_counter()
            kandidat, score = _skor_ketidakpastian_svm(clf, d["vektor"][m], pakai_prob)
            pred_label = kandidat if score <= tau_star else "Tidak Dikenali"
            t_match = (time.perf_counter() - t_m0) * 1000.0

            y_pred.append(pred_label)
            waktu_uji.append(d["t_deteksi_ms"] + d["t_ekstraksi_ms"][m] + t_match)

        metrik = hitung_metrik_multikelas(y_true, y_pred)
        tn_unk = sum(1 for yp in y_pred[len(test_gen):] if yp == "Tidak Dikenali")
        penolakan_unk = round((tn_unk / len(test_unk)) * 100, 2)

        laporan_lfw[m] = {
            **metrik,
            "tau_eer": tau_star,
            "eer": eer,
            "penolakan_tak_terlatih_persen": penolakan_unk,
            "waktu_latih_svm_ms": round(t_train_ms, 2),
            "rerata_waktu_uji_ms": round(float(np.mean(waktu_uji)), 2),
        }

    terbaik_lfw = max(laporan_lfw, key=lambda k: laporan_lfw[k]["f1_makro"])
    hasil_final = {
        "model_terbaik_lfw": terbaik_lfw,
        "jumlah_sampel": {
            "train": len(train_data),
            "cal_genuine": len(cal_gen),
            "cal_unknown": len(cal_unk),
            "test_genuine": len(test_gen),
            "test_unknown": len(test_unk),
        },
        "model": laporan_lfw,
    }
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as fj:
        json.dump(hasil_final, fj, indent=2)
    return hasil_final


# Menjalankan evaluasi Jalur 2 berbasis folder dataset siswa SMK multi-kondisi (data/smk_dataset)
def jalankan_evaluasi_smk(
    smk_root="data/smk_dataset",
    app_insight=None,
    output_json_path="data/hasil_evaluasi.json",
):
    """
    Jalur 2 (Siswa SMK):
    Struktur folder yang dibaca:
    - smk_root/referensi/<Siswa-XX>.jpg (30 siswa)
    - smk_root/metadata_siswa.csv (kolom: kode_subjek, berkacamata [0/1]) [opsional]
    - smk_root/uji/{normal,redup,backlight,masker,oklusi_tangan,sudut_miring}/<Siswa-XX>_*.jpg
    """
    ref_dir = os.path.join(smk_root, "referensi")
    uji_dir = os.path.join(smk_root, "uji")
    if not os.path.isdir(ref_dir) or not os.path.isdir(uji_dir):
        return {"status": f"Folder referensi atau uji di '{smk_root}' tidak ditemukan."}

    # Muat metadata berkacamata (jika tersedia)
    kacamata_map = {}
    meta_csv = os.path.join(smk_root, "metadata_siswa.csv")
    if os.path.exists(meta_csv):
        with open(meta_csv, "r", encoding="utf-8") as fc:
            for row in csv.DictReader(fc):
                kacamata_map[row["kode_subjek"].strip()] = int(row.get("berkacamata", 0))

    # 1. Ekstrak 30 citra referensi
    ref_db = {}
    for fn in sorted(os.listdir(ref_dir)):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        kode = os.path.splitext(fn)[0]
        res = _ekstrak_satu_citra(os.path.join(ref_dir, fn), app_insight, ulang_waktu=1)
        if res is not None:
            ref_db[kode] = res["vektor"]

    if len(ref_db) == 0:
        return {"status": "Tidak ada citra referensi valid pada folder referensi/."}

    # 2. Muat dan partisi citra uji secara bebas bocor (Validasi vs Uji Akhir)
    kondisi_list = ["normal", "redup", "backlight", "masker", "oklusi_tangan", "sudut_miring"]
    validasi_set, uji_set = [], []

    for kond in kondisi_list:
        k_dir = os.path.join(uji_dir, kond)
        if not os.path.isdir(k_dir):
            continue
        per_siswa = {}
        for fn in sorted(os.listdir(k_dir)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            kode = fn.split("_")[0]
            if kode not in ref_db:
                continue
            res = _ekstrak_satu_citra(os.path.join(k_dir, fn), app_insight, ulang_waktu=3)
            if res is not None:
                per_siswa.setdefault(kode, []).append({"kode": kode, "kondisi": kond, "kacamata": kacamata_map.get(kode, 0), **res})

        for kode, items in per_siswa.items():
            if kond in ("normal", "redup", "backlight") and len(items) >= 2:
                validasi_set.append(items[0])
                uji_set.extend(items[1:2])
            else:
                uji_set.extend(items)

    if not validasi_set or not uji_set:
        return {"status": "Data validasi atau uji akhir SMK masih kosong."}

    # 3. Kalibrasi EER per model pada Subset Validasi (skor genuine vs silang 29 siswa)
    tau_eer_map, eer_map = {}, {}
    for m in MODELS:
        gen_scores, imp_scores = [], []
        for item in validasi_set:
            v_uji = item["vektor"][m]
            for kode_ref, v_ref_dict in ref_db.items():
                jarak = hitung_jarak_cosine(v_uji, v_ref_dict[m])
                if kode_ref == item["kode"]:
                    gen_scores.append(jarak)
                else:
                    imp_scores.append(jarak)
        tau_star, eer_val = kalibrasi_eer(gen_scores, imp_scores)
        tau_eer_map[m] = tau_star
        eer_map[m] = eer_val

    # 4. Evaluasi Agregat pada Subset Uji Akhir
    agregat_list = []
    pred_benar_per_model = {}
    f1_makro_map, waktu_total_map = {}, {}

    # Fungsi bantu mencocokkan satu citra uji ke referensi terdekat dengan ambang normal atau adaptif 0.55
    def _prediksi_open_set(item, m, pakai_adaptif=False):
        t_m0 = time.perf_counter()
        best_kode, best_dist = None, float("inf")
        for kode_ref, v_ref_dict in ref_db.items():
            d_val = hitung_jarak_cosine(item["vektor"][m], v_ref_dict[m])
            if d_val < best_dist:
                best_dist = d_val
                best_kode = kode_ref
        t_match = (time.perf_counter() - t_m0) * 1000.0
        tau_pakai = 0.55 if (pakai_adaptif and item["is_oklusi"]) else tau_eer_map[m]
        pred = best_kode if best_dist <= tau_pakai else "Tidak Dikenali"
        return pred, best_dist, t_match

    for m in MODELS:
        y_true, y_pred, waktu_ms = [], [], []
        for item in uji_set:
            pred, _, t_match = _prediksi_open_set(item, m, pakai_adaptif=True)
            y_true.append(item["kode"])
            y_pred.append(pred)
            waktu_ms.append(item["t_deteksi_ms"] + item["t_ekstraksi_ms"][m] + t_match)

        pred_benar_per_model[m] = [yt == yp for yt, yp in zip(y_true, y_pred)]
        met = hitung_metrik_multikelas(y_true, y_pred)
        rerata_t = round(float(np.mean(waktu_ms)), 2)
        f1_makro_map[m] = met["f1_makro"]
        waktu_total_map[m] = rerata_t
        agregat_list.append({
            "Model": m,
            "Tau EER": tau_eer_map[m],
            "EER": eer_map[m],
            "Akurasi (%)": met["akurasi"],
            "Presisi Makro (%)": met["presisi_makro"],
            "Recall Makro (%)": met["recall_makro"],
            "F1-Score Makro (%)": met["f1_makro"],
            "F1-Score Mikro (%)": met["f1_mikro"],
            "Waktu CPU (ms)": rerata_t,
        })

    # 5. Evaluasi Per Kondisi (termasuk masker & oklusi tangan dgn tau* vs adaptif 0.55) + Kacamata
    per_kondisi_list = []
    for kond in kondisi_list:
        sub = [x for x in uji_set if x["kondisi"] == kond]
        if not sub:
            continue
        mode_opsi = [(False, "Tau EER"), (True, "Adaptif 0.55")] if kond in ("masker", "oklusi_tangan") else [(False, "Tau EER")]
        for use_adapt, label_tau in mode_opsi:
            for m in MODELS:
                yt_k = [x["kode"] for x in sub]
                yp_k = [_prediksi_open_set(x, m, pakai_adaptif=use_adapt)[0] for x in sub]
                met_k = hitung_metrik_multikelas(yt_k, yp_k)
                per_kondisi_list.append({
                    "Kondisi": f"{kond} ({label_tau})",
                    "Model": m,
                    "Jumlah": len(sub),
                    "Akurasi (%)": met_k["akurasi"],
                    "F1-Score Makro (%)": met_k["f1_makro"],
                })

    for label_kc, flag in [("Berkacamata", 1), ("Tidak Berkacamata", 0)]:
        sub_kc = [x for x in uji_set if x["kacamata"] == flag]
        if not sub_kc:
            continue
        for m in MODELS:
            yt_k = [x["kode"] for x in sub_kc]
            yp_k = [_prediksi_open_set(x, m, pakai_adaptif=True)[0] for x in sub_kc]
            met_k = hitung_metrik_multikelas(yt_k, yp_k)
            per_kondisi_list.append({
                "Kondisi": f"Atribut: {label_kc}",
                "Model": m,
                "Jumlah": len(sub_kc),
                "Akurasi (%)": met_k["akurasi"],
                "F1-Score Makro (%)": met_k["f1_makro"],
            })

    # 6. Uji McNemar & Skor Komposit S
    pasangan = [("InsightFace", "ArcFace"), ("InsightFace", "Facenet512"), ("ArcFace", "Facenet512")]
    mcnemar_list = []
    for a, b in pasangan:
        res_mc = uji_mcnemar_berpasangan(pred_benar_per_model[a], pred_benar_per_model[b], jumlah_pasangan=3)
        mcnemar_list.append({"Pasangan": f"{a} vs {b}", **res_mc})

    rekomendasi = hitung_rekomendasi_komposit(f1_makro_map, waktu_total_map, w_list=(0.7, 0.5, 0.9))
    status_pareto = hitung_status_pareto(f1_makro_map, waktu_total_map)

    hasil_smk = {
        "rekomendasi_optimal": rekomendasi["w=0.7"]["terbaik"],
        "metode_evaluasi": "Dataset Folder SMK Multi-Kondisi (data/smk_dataset)",
        "jumlah_sampel_uji": len(uji_set),
        "status_pareto": status_pareto,
        "skor_komposit": rekomendasi,
        "agregat": agregat_list,
        "per_kondisi": per_kondisi_list,
        "mcnemar": mcnemar_list,
    }
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as fs:
        json.dump(hasil_smk, fs, indent=2)
    return hasil_smk


# Membuat 6 variasi kondisi uji terkontrol (normal, redup, backlight, masker, oklusi tangan, sudut miring 15°)
def _buat_variasi_kondisi_uji(img_bgr, bbox):
    """
    Menghasilkan 6 skenario pengujian terkontrol (stress-testing) dari 1 foto normal nyata:
    normal (asli), redup, backlight, masker (sintetis), oklusi_tangan (sintetis), sudut_miring (15°).
    """
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = bbox
    variasi = {"normal": img_bgr.copy()}

    # 1. Redup (Low-light): gamma 2.3 + penurunan kecerahan 50%
    lut_redup = np.array([((i / 255.0) ** 2.3) * 255 * 0.55 for i in range(256)], dtype=np.uint8)
    variasi["redup"] = cv2.LUT(img_bgr, lut_redup)

    # 2. Backlight: latar belakang sangat terang + area wajah lebih gelap
    bl = np.clip(img_bgr.astype(np.float32) * 1.45 + 55.0, 0, 255)
    y1, y2 = max(0, y), min(h_img, y + h)
    x1, x2 = max(0, x), min(w_img, x + w)
    if y2 > y1 and x2 > x1:
        bl[y1:y2, x1:x2] = np.clip(img_bgr[y1:y2, x1:x2].astype(np.float32) * 0.55, 0, 255)
    variasi["backlight"] = bl.astype(np.uint8)

    # 3. Masker sintetis (biru medis) pada area hidung–dagu (0.50h–0.96h)
    img_masker = img_bgr.copy()
    if w > 20 and h > 20:
        pts = np.array(
            [
                [int(x + 0.08 * w), int(y + 0.52 * h)],
                [int(x + 0.50 * w), int(y + 0.46 * h)],
                [int(x + 0.92 * w), int(y + 0.52 * h)],
                [int(x + 0.88 * w), int(y + 0.93 * h)],
                [int(x + 0.50 * w), int(y + 0.98 * h)],
                [int(x + 0.12 * w), int(y + 0.93 * h)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img_masker, [pts], color=(220, 178, 108))
        cv2.polylines(img_masker, [pts], isClosed=True, color=(190, 145, 80), thickness=2)
    variasi["masker"] = img_masker

    # 4. Oklusi tangan sintetis (menutupi area bibir–mulut dgn rona kulit dahi -> Delta Cr rendah)
    img_tangan = img_bgr.copy()
    if w > 20 and h > 20:
        dahi_y1, dahi_y2 = max(0, int(y + 0.08 * h)), min(h_img, int(y + 0.30 * h))
        dahi_x1, dahi_x2 = max(0, int(x + 0.25 * w)), min(w_img, int(x + 0.75 * w))
        if dahi_y2 > dahi_y1 and dahi_x2 > dahi_x1:
            warna_kulit = tuple(int(c) for c in np.median(img_bgr[dahi_y1:dahi_y2, dahi_x1:dahi_x2].reshape(-1, 3), axis=0))
        else:
            warna_kulit = (145, 165, 200)
        cx = int(x + 0.50 * w)
        cy = int(y + 0.75 * h)
        ax = max(10, int(0.32 * w))
        ay = max(8, int(0.16 * h))
        cv2.ellipse(img_tangan, (cx, cy), (ax, ay), 0, 0, 360, warna_kulit, -1)
    variasi["oklusi_tangan"] = img_tangan

    # 5. Sudut miring (rotasi +15 derajat)
    rot_mat = cv2.getRotationMatrix2D((w_img / 2.0, h_img / 2.0), 15.0, 1.0)
    variasi["sudut_miring"] = cv2.warpAffine(
        img_bgr, rot_mat, (w_img, h_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return variasi


# Menjalankan evaluasi Jalur 2A pada foto siswa SMK CSV (normal asli + 5 simulasi kondisi terkontrol)
def jalankan_evaluasi_smk_csv_simulasi(
    daftar_siswa_csv,
    app_insight=None,
    output_json_path="data/hasil_evaluasi.json",
    progress_callback=None,
):
    """
    Jalur 2 Alternatif (Stress-Test Terkontrol pada Foto Nyata Siswa SMK CSV):
    Menggunakan embedding referensi asli di SQLite (siswa_referensi) dan 31 foto uji nyata CSV,
    lalu menguji 6 kondisi (normal asli + 5 simulasi terkontrol: redup, backlight, masker,
    oklusi_tangan, sudut_miring) secara end-to-end (EER, metrik %, McNemar, Skor Komposit S).
    """
    siswa_valid = [
        s for s in daftar_siswa_csv
        if s.get("terdaftar")
        and all(s.get("vektor_dict", {}).get(m) is not None for m in MODELS)
        and os.path.isfile(s.get("foto_file", ""))
    ]
    if len(siswa_valid) < 2:
        return {"status": "Minimal diperlukan 2 siswa CSV terdaftar dengan embedding lengkap ketiga model."}

    ref_db = {s["nisn"]: s["vektor_dict"] for s in siswa_valid}
    kondisi_list = ["normal", "redup", "backlight", "masker", "oklusi_tangan", "sudut_miring"]
    uji_items = []

    total_steps = len(siswa_valid) * len(kondisi_list)
    step_now = 0

    for s in siswa_valid:
        nisn = s["nisn"]
        img_raw, _ = perbaiki_orientasi_dan_resize(s["foto_file"], is_mirror=False)
        _, bbox_raw, _, _, valid_raw = deteksi_dan_selaraskan_wajah(perbaiki_iluminasi_adaptif(img_raw), app_insight)
        if not valid_raw:
            h0, w0 = img_raw.shape[:2]
            bbox_raw = (int(w0 * 0.2), int(h0 * 0.15), int(w0 * 0.6), int(h0 * 0.7))

        variasi_dict = _buat_variasi_kondisi_uji(img_raw, bbox_raw)
        for kond in kondisi_list:
            step_now += 1
            if progress_callback:
                progress_callback(step_now / total_steps, f"Menguji {s['nama_siswa']} — kondisi: {kond} ({step_now}/{total_steps})")

            img_norm = perbaiki_iluminasi_adaptif(variasi_dict[kond])
            crop_bgr, _, backend, t_det, valid_det = deteksi_dan_selaraskan_wajah(img_norm, app_insight)
            if not valid_det or crop_bgr is None or crop_bgr.size == 0:
                uji_items.append({
                    "kode": nisn,
                    "kondisi": kond,
                    "terdeteksi": False,
                    "is_oklusi": kond in ("masker", "oklusi_tangan"),
                    "status_oklusi": "Gagal Deteksi",
                    "vektor": {m: None for m in MODELS},
                    "t_deteksi_ms": t_det,
                    "t_ekstraksi_ms": {m: 0.0 for m in MODELS},
                })
                continue

            is_oklusi, status_oklusi, _ = deteksi_oklusi_anatomis(crop_bgr)
            temp_crop_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f_tmp:
                    temp_crop_path = f_tmp.name
                cv2.imwrite(temp_crop_path, crop_bgr)
                emb_arc, t_arc = ekstrak_deepface_model(temp_crop_path, "ArcFace")
                emb_fn, t_fn = ekstrak_deepface_model(temp_crop_path, "Facenet512")
            finally:
                if temp_crop_path and os.path.exists(temp_crop_path):
                    try:
                        os.remove(temp_crop_path)
                    except OSError:
                        pass

            emb_ins, t_ins = ekstrak_insightface(app_insight, img_norm)
            uji_items.append({
                "kode": nisn,
                "kondisi": kond,
                "terdeteksi": True,
                "is_oklusi": is_oklusi,
                "status_oklusi": status_oklusi,
                "vektor": {"InsightFace": emb_ins, "ArcFace": emb_arc, "Facenet512": emb_fn},
                "t_deteksi_ms": t_det,
                "t_ekstraksi_ms": {"InsightFace": t_ins, "ArcFace": t_arc, "Facenet512": t_fn},
            })

    # Kalibrasi EER per model menggunakan subset normal (genuine vs seluruh pasangan silang impostor)
    normal_items = [x for x in uji_items if x["kondisi"] == "normal" and x["terdeteksi"]]
    tau_eer_map, eer_map = {}, {}
    for m in MODELS:
        gen_scores, imp_scores = [], []
        for item in normal_items:
            v_uji = item["vektor"].get(m)
            if v_uji is None:
                continue
            for kode_ref, v_ref_dict in ref_db.items():
                jarak = hitung_jarak_cosine(v_uji, v_ref_dict[m])
                if kode_ref == item["kode"]:
                    gen_scores.append(jarak)
                else:
                    imp_scores.append(jarak)
        tau_star, eer_val = kalibrasi_eer(gen_scores, imp_scores)
        tau_eer_map[m] = tau_star
        eer_map[m] = eer_val

    # Fungsi bantu memprediksi identitas satu citra uji simulasi terhadap seluruh embedding referensi siswa
    def _prediksi(item, m, pakai_adaptif=False):
        v_uji = item["vektor"].get(m)
        if not item["terdeteksi"] or v_uji is None:
            return "Tidak Dikenali", 1.0, 0.0
        t_m0 = time.perf_counter()
        best_kode, best_dist = None, float("inf")
        for kode_ref, v_ref_dict in ref_db.items():
            d_val = hitung_jarak_cosine(v_uji, v_ref_dict[m])
            if d_val < best_dist:
                best_dist = d_val
                best_kode = kode_ref
        t_match = (time.perf_counter() - t_m0) * 1000.0
        tau_pakai = 0.55 if (pakai_adaptif and item["is_oklusi"]) else tau_eer_map[m]
        pred = best_kode if best_dist <= tau_pakai else "Tidak Dikenali"
        return pred, best_dist, t_match

    # Evaluasi Agregat seluruh 6 kondisi (31 x 6 = 186 citra)
    agregat_list = []
    pred_benar_per_model = {}
    f1_makro_map, waktu_total_map = {}, {}
    for m in MODELS:
        y_true, y_pred, waktu_ms = [], [], []
        for item in uji_items:
            pred, _, t_match = _prediksi(item, m, pakai_adaptif=True)
            y_true.append(item["kode"])
            y_pred.append(pred)
            if item["terdeteksi"] and item["t_ekstraksi_ms"][m] > 0:
                waktu_ms.append(item["t_deteksi_ms"] + item["t_ekstraksi_ms"][m] + t_match)

        pred_benar_per_model[m] = [yt == yp for yt, yp in zip(y_true, y_pred)]
        met = hitung_metrik_multikelas(y_true, y_pred)
        rerata_t = round(float(np.mean(waktu_ms)), 2) if waktu_ms else 0.0
        f1_makro_map[m] = met["f1_makro"]
        waktu_total_map[m] = rerata_t
        agregat_list.append({
            "Model": m,
            "Tau EER": tau_eer_map[m],
            "EER": eer_map[m],
            "Akurasi (%)": met["akurasi"],
            "Presisi Makro (%)": met["presisi_makro"],
            "Recall Makro (%)": met["recall_makro"],
            "F1-Score Makro (%)": met["f1_makro"],
            "F1-Score Mikro (%)": met["f1_mikro"],
            "Waktu CPU (ms)": rerata_t,
        })

    # Evaluasi per kondisi (termasuk perbandingan Tau EER vs Adaptif 0.55 untuk masker & oklusi tangan)
    per_kondisi_list = []
    for kond in kondisi_list:
        sub = [x for x in uji_items if x["kondisi"] == kond]
        if not sub:
            continue
        mode_opsi = [(False, "Tau EER"), (True, "Adaptif 0.55")] if kond in ("masker", "oklusi_tangan") else [(False, "Tau EER")]
        for use_adapt, label_tau in mode_opsi:
            for m in MODELS:
                yt_k = [x["kode"] for x in sub]
                yp_k = [_prediksi(x, m, pakai_adaptif=use_adapt)[0] for x in sub]
                met_k = hitung_metrik_multikelas(yt_k, yp_k)
                per_kondisi_list.append({
                    "Kondisi": f"{kond} ({label_tau})",
                    "Model": m,
                    "Jumlah": len(sub),
                    "Akurasi (%)": met_k["akurasi"],
                    "F1-Score Makro (%)": met_k["f1_makro"],
                })

    pasangan = [("InsightFace", "ArcFace"), ("InsightFace", "Facenet512"), ("ArcFace", "Facenet512")]
    mcnemar_list = []
    for a, b in pasangan:
        res_mc = uji_mcnemar_berpasangan(pred_benar_per_model[a], pred_benar_per_model[b], jumlah_pasangan=3)
        mcnemar_list.append({"Pasangan": f"{a} vs {b}", **res_mc})

    rekomendasi = hitung_rekomendasi_komposit(f1_makro_map, waktu_total_map, w_list=(0.7, 0.5, 0.9))
    status_pareto = hitung_status_pareto(f1_makro_map, waktu_total_map)

    hasil_smk = {
        "rekomendasi_optimal": rekomendasi["w=0.7"]["terbaik"],
        "metode_evaluasi": (
            f"{len(siswa_valid)} Foto Uji Asli Siswa SMK (Normal) + Simulasi Perturbasi 5 Kondisi Terkontrol "
            f"(Redup, Backlight, Masker Sintetis, Oklusi Tangan Sintetis, Sudut Miring 15°)"
        ),
        "jumlah_siswa": len(siswa_valid),
        "jumlah_sampel_uji": len(uji_items),
        "status_pareto": status_pareto,
        "skor_komposit": rekomendasi,
        "agregat": agregat_list,
        "per_kondisi": per_kondisi_list,
        "mcnemar": mcnemar_list,
    }
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as fs:
        json.dump(hasil_smk, fs, indent=2)
    return hasil_smk

# Mengambil daftar seluruh file sampel uji LFW (100 subjek terlatih dan 50 subjek asing) untuk menu demo
def daftar_sampel_uji_lfw(lfw_root="data/lfw_200"):
    """Mengambil daftar file uji dari test_genuine_100 (terlatih) & test_unknown_50 (tak terlatih)."""
    sampel = []
    for folder_name, status_label in [
        ("test_genuine_100", "Terlatih (100 Subjek Referensi)"),
        ("test_unknown_50", "Tidak Terlatih (50 Subjek Asing)"),
    ]:
        full = os.path.join(lfw_root, folder_name)
        if not os.path.isdir(full):
            continue
        for subj in sorted(os.listdir(full)):
            subj_dir = os.path.join(full, subj)
            if not os.path.isdir(subj_dir):
                continue
            for fn in sorted(os.listdir(subj_dir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    sampel.append({
                        "label_asli": subj if folder_name == "test_genuine_100" else f"{subj} (Tak Terlatih)",
                        "subjek": subj,
                        "kelompok": status_label,
                        "path": os.path.join(subj_dir, fn),
                    })
    return sampel


# Menguji satu citra LFW memakai model SVM terlatih dan ambang EER tersimpan untuk demo satuan
def uji_satu_citra_lfw(
    img_path,
    app_insight,
    model_dir="data/models_lfw",
    eval_json_path="data/hasil_evaluasi_lfw.json",
):
    """Menguji satu foto dari dataset baseline LFW menggunakan model SVM & tau* EER tersimpan."""
    res = _ekstrak_satu_citra(img_path, app_insight, ulang_waktu=1)
    if res is None:
        return {"status": "Wajah gagal terdeteksi pada citra uji."}

    tau_map = {m: 0.50 for m in MODELS}
    if os.path.exists(eval_json_path):
        with open(eval_json_path, "r", encoding="utf-8") as fj:
            data_eval = json.load(fj)
            for m in MODELS:
                if m in data_eval.get("model", {}):
                    tau_map[m] = data_eval["model"][m].get("tau_eer", 0.50)

    hasil_model = {}
    for m in MODELS:
        pkl_path = os.path.join(model_dir, f"svm_lfw_{m}.pkl")
        if not os.path.exists(pkl_path):
            hasil_model[m] = {"Prediksi": "Model SVM belum dilatih", "Skor Ketidakpastian": "-", "Tau EER": tau_map[m]}
            continue
        clf = joblib.load(pkl_path)
        pakai_prob = hasattr(clf, "predict_proba") and getattr(clf, "probability", False)
        kandidat, skor = _skor_ketidakpastian_svm(clf, res["vektor"][m], pakai_prob)
        pred = kandidat if skor <= tau_map[m] else "Tidak Dikenali"
        hasil_model[m] = {
            "Prediksi": pred,
            "Skor Ketidakpastian": round(skor, 4),
            "Tau EER": tau_map[m],
            "Status": "Dikenali" if pred != "Tidak Dikenali" else "Ditolak (Tidak Dikenali)",
            "Waktu Ekstraksi (ms)": round(res["t_ekstraksi_ms"][m], 2),
        }

    return {"detektor": res["detector"], "t_deteksi_ms": round(res["t_deteksi_ms"], 2), "hasil": hasil_model}