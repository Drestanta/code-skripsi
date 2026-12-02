"""
Aplikasi Utama Sistem Presensi Biometrik Wajah — SMK PGRI Sukoharjo (app.py)
----------------------------------------------------------------------------
Antarmuka web berbasis Streamlit yang mengorkestrasi seluruh 6 modul sistem:
1. Presensi Siswa               : Pemindaian kamera langsung + konsensus 3 model + catat kehadiran harian.
2. Registrasi Siswa Baru        : Pendaftaran one-shot (1 foto frontal -> 3 vektor embedding 512-D).
3. Data Siswa & Log Kehadiran   : Rekap hadir harian, manajemen data siswa, dan uji batch foto CSV.
4. Laporan Evaluasi Skripsi     : Evaluasi Jalur 1 (LFW SVM), Jalur 2 (Siswa SMK 6 kondisi), & komparasi BAB IV.
5. Simulasi & Demo Uji Satuan   : Demo uji 1 foto LFW dan inspeksi kondisi/oklusi unggahan tanpa simpan log hadir.
6. Pengaturan Sistem            : Pemilihan Primary Anchor & pengaturan ambang batas Cosine Distance (session_state).
"""

import json
import os
import tempfile
import time
import uuid
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import database.db_manager as db
from core.consensus_engine import evaluasi_konsensus
from core.embedding_extractor import (
    ekstrak_deepface_model,
    ekstrak_insightface,
    inisialisasi_insightface,
)
import core.evaluator as evaluator_mod
from core.evaluator import (
    daftar_sampel_uji_lfw,
    hitung_metrik_multikelas,
    hitung_rekomendasi_komposit,
    jalankan_evaluasi_lfw,
    jalankan_evaluasi_smk,
    siapkan_dataset_lfw,
    uji_satu_citra_lfw,
)
from core.occlusion_detector import deteksi_oklusi_anatomis
from core.preprocessor import (
    deteksi_dan_selaraskan_wajah,
    perbaiki_iluminasi_adaptif,
    perbaiki_orientasi_dan_resize,
)

# ============================================================
# KONFIGURASI HALAMAN STREAMLIT
# ============================================================
st.set_page_config(
    page_title="Sistem Presensi Biometrik Wajah - SMK PGRI Sukoharjo",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# INJEKSI CSS MODERN DARK ENTERPRISE
# ============================================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background-color: #0b0f19 !important;
        color: #f1f5f9 !important;
    }
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        z-index: 999999 !important;
    }
    #MainMenu, footer, div[data-testid="stDecoration"], div[data-testid="stStatusWidget"], .stDeployButton {
        display: none !important;
        visibility: hidden !important;
    }
    button[data-testid="stSidebarCollapsedControl"], button[data-testid="stSidebarCollapseButton"] {
        color: #f1f5f9 !important;
        background-color: #111827 !important;
        border: 1px solid #374151 !important;
        border-radius: 8px !important;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid #1e293b !important;
    }
    section[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1rem !important; }
    .sidebar-brand {
        padding-bottom: 1rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #1e293b;
    }
    .brand-title { font-size: 1.05rem; font-weight: 700; color: #f8fafc !important; }
    .brand-sub { font-size: 0.78rem; color: #64748b !important; margin-top: 0.25rem; }
    section[data-testid="stSidebar"] div.stButton > button {
        width: 100% !important;
        height: 38px !important;
        padding: 0 12px !important;
        border-radius: 6px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        background: transparent !important; color: #94a3b8 !important; font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.05) !important; color: #f8fafc !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: #1e293b !important; color: #ffffff !important; font-weight: 600 !important;
    }
    .sidebar-footer { margin-top: 2rem; }
    .footer-divider { height: 1px; background: #1e293b; margin-bottom: 0.85rem; }
    .footer-row {
        display: flex; justify-content: space-between; font-size: 0.76rem;
        color: #64748b; margin-bottom: 0.35rem; padding: 0 0.25rem;
    }
    .footer-val { color: #38bdf8; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
    .page-header-box {
        background: #111827; border: 1px solid #1f2937;
        border-radius: 12px; padding: 1.4rem 1.75rem; margin-bottom: 1.5rem;
    }
    .page-category {
        font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.08em; color: #38bdf8 !important; margin-bottom: 0.3rem;
    }
    .page-title { font-size: 1.55rem; font-weight: 800; color: #ffffff !important; margin: 0; }
    .page-desc { font-size: 0.88rem; color: #94a3b8 !important; margin-top: 0.4rem; line-height: 1.5; }
    .dark-panel {
        background: #111827; border: 1px solid #1f2937;
        border-radius: 12px; padding: 1.4rem; margin-bottom: 1.2rem;
    }
    .dark-panel-title { font-size: 1.05rem; font-weight: 700; color: #ffffff !important; margin-bottom: 0.25rem; }
    .dark-panel-desc { font-size: 0.82rem; color: #94a3b8 !important; margin-bottom: 1rem; }
    div[data-testid="stCameraInput"] video {
        transform: scaleX(-1); border-radius: 10px; border: 1px solid #374151; width: 100% !important;
    }
    .attendance-pass {
        background: #0f172a; border: 1px solid #059669; border-radius: 12px; overflow: hidden; margin-bottom: 1rem;
    }
    .pass-topbar {
        background: rgba(5, 150, 105, 0.15); border-bottom: 1px solid rgba(5, 150, 105, 0.3);
        padding: 0.75rem 1.2rem; display: flex; justify-content: space-between; align-items: center;
    }
    .pass-badge {
        font-size: 0.72rem; font-weight: 800; text-transform: uppercase; color: #34d399 !important;
        background: rgba(5, 150, 105, 0.2); border: 1px solid #059669; padding: 0.2rem 0.65rem; border-radius: 9999px;
    }
    .pass-content { padding: 1.3rem; }
    .pass-fullname { font-size: 1.4rem; font-weight: 800; color: #ffffff !important; margin: 0; }
    .pass-info-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 0.85rem; margin-top: 1rem; padding-top: 1rem; border-top: 1px dashed #334155;
    }
    .pass-info-item-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; color: #94a3b8 !important; }
    .pass-info-item-val { font-size: 0.95rem; font-weight: 700; color: #f1f5f9 !important; margin-top: 0.2rem; }
    .attendance-pass-fail {
        background: #0f172a; border: 1px solid #dc2626; border-radius: 12px; overflow: hidden; margin-bottom: 1rem;
    }
    .pass-topbar-fail {
        background: rgba(220, 38, 38, 0.15); border-bottom: 1px solid rgba(220, 38, 38, 0.3);
        padding: 0.75rem 1.2rem; display: flex; justify-content: space-between; align-items: center;
    }
    .pass-badge-fail {
        font-size: 0.72rem; font-weight: 800; text-transform: uppercase; color: #f87171 !important;
        background: rgba(220, 38, 38, 0.2); border: 1px solid #dc2626; padding: 0.2rem 0.65rem; border-radius: 9999px;
    }
    div.stButton > button[kind="primary"] {
        background: #2563eb !important; color: #ffffff !important; border: 1px solid #3b82f6 !important; border-radius: 8px;
    }
    div.stButton > button[kind="secondary"] {
        background: #1f2937 !important; color: #f1f5f9 !important; border: 1px solid #374151 !important; border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# Inisialisasi/migrasi tabel SQLite lokal (`presensi_smk.db`) saat aplikasi dijalankan
db.init_db()


# Memuat model InsightFace buffalo_l satu kali dan menyimpannya di cache agar tidak dimuat ulang
@st.cache_resource
def muat_model_insightface():
    """Memuat model InsightFace buffalo_l sekali saja dan menyimpannya di cache resource Streamlit."""
    return inisialisasi_insightface()


# Muat instance InsightFace (SCRFD + ResNet-50) untuk deteksi & ekstraksi vektor
app_insight = muat_model_insightface()

# State default ambang batas Cosine Distance (512-D) dan menu aktif per sesi pengguna
st.session_state.setdefault("primary_anchor", "InsightFace")
st.session_state.setdefault("thresh_insight", 0.50)
st.session_state.setdefault("thresh_arcface", 0.50)
st.session_state.setdefault("thresh_facenet", 0.45)
st.session_state.setdefault("thresh_oklusi", 0.55)
st.session_state.setdefault("menu", "Presensi Siswa")


# Menjalankan pipeline lengkap pada satu foto: prapemrosesan, deteksi wajah, deteksi oklusi, dan ekstraksi 3 embedding
def proses_ekstraksi_citra(uploaded_file, is_mirror=False):
    """
    Menjalankan alur BAB III Gambar 3.1 secara andal:
    1. EXIF + Resize + Mirroring (jika kamera)
    2. CLAHE LAB + Gamma adaptif
    3. Deteksi wajah (SCRFD -> MTCNN -> Haar) + Affine Eye Alignment
    4. Simpan crop ke temp JPEG agar DeepFace.represent stabil membaca wajah
    5. Ekstrak InsightFace langsung dari img_norm penuh & ArcFace/Facenet512 dari crop
    """
    img_bgr, img_pil = perbaiki_orientasi_dan_resize(uploaded_file, is_mirror=is_mirror)
    img_norm = perbaiki_iluminasi_adaptif(img_bgr)
    face_crop, bbox, det_name, t_det, valid = deteksi_dan_selaraskan_wajah(img_norm, app_insight)

    if not valid or face_crop is None or face_crop.size == 0:
        return None, img_pil, "Gagal Deteksi", False, "Gagal", {}, {}, {}

    is_oklusi, status_oklusi, detail_oklusi = deteksi_oklusi_anatomis(face_crop)

    temp_crop_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f_tmp:
            temp_crop_path = f_tmp.name
        cv2.imwrite(temp_crop_path, face_crop)

        emb_arc, t_arc = ekstrak_deepface_model(temp_crop_path, "ArcFace")
        emb_fn, t_fn = ekstrak_deepface_model(temp_crop_path, "Facenet512")
    finally:
        if temp_crop_path and os.path.exists(temp_crop_path):
            try:
                os.remove(temp_crop_path)
            except Exception:
                pass

    emb_ins, t_ins = ekstrak_insightface(app_insight, img_norm)
    # Jangan mengganti emb_ins yang gagal dengan emb_arc karena berbeda ruang vektor;
    # consensus_engine sudah memiliki fallback anchor otomatis ke ArcFace bila InsightFace None.

    vektor = {
        "InsightFace": emb_ins,
        "ArcFace": emb_arc,
        "Facenet512": emb_fn,
    }
    durasi = {
        "Deteksi": round(t_det, 2),
        "InsightFace": round(t_ins, 2),
        "ArcFace": round(t_arc, 2),
        "Facenet512": round(t_fn, 2),
    }
    return face_crop, img_pil, det_name, is_oklusi, status_oklusi, detail_oklusi, vektor, durasi


# Menjalankan uji batch seluruh foto siswa pada CSV terhadap database serta mencatat hasil ke log evaluasi/presensi
def jalankan_uji_dataset_csv(catat_ke_log=True):
    """
    Menjalankan pengujian massal (batch) terhadap seluruh foto siswa pada `data/siswa_pgri_uji.csv`
    menggunakan embedding referensi yang tersimpan di SQLite:
    - Mengekstrak wajah, status oklusi, dan 3 vektor 512-D per foto.
    - Menjalankan konsensus multi-model dan mengategorikan hasil (Dikenali/Salah Identitas/Ditolak/dll.).
    - Menyimpan hasil ke `log_pengujian_presensi`; jika `catat_ke_log=True`, juga mencatat ke
      `log_komparasi_scan` dan (untuk yang Dikenali) ke `log_kehadiran` harian.
    """
    dataset_siswa = db.ambil_siswa_dataset_uji()
    daftar_referensi = [siswa for siswa in dataset_siswa if siswa["terdaftar"]]
    batch_id = uuid.uuid4().hex
    hasil_pengujian = []
    presensi_baru_tercatat = 0
    presensi_sudah_ada = 0

    for siswa in dataset_siswa:
        with open(siswa["foto_file"], "rb") as foto:
            face_crop, _, _, is_oklusi, status_oklusi, _, vektor, durasi = proses_ekstraksi_citra(foto)

        model_penentu = st.session_state["primary_anchor"]
        if face_crop is None:
            hasil_pengujian.append(
                {
                    "nisn_target": siswa["nisn"],
                    "nama_target": siswa["nama_siswa"],
                    "nisn_teridentifikasi": None,
                    "nama_teridentifikasi": None,
                    "hasil": "Wajah Tidak Terdeteksi",
                    "status_oklusi": status_oklusi,
                    "model_digunakan": model_penentu,
                    "skor_jarak": None,
                    "status_konsensus": "-",
                    "detail_model": {},
                }
            )
            continue

        ambang = {
            "InsightFace": st.session_state["thresh_oklusi"] if is_oklusi else st.session_state["thresh_insight"],
            "ArcFace": st.session_state["thresh_oklusi"] if is_oklusi else st.session_state["thresh_arcface"],
            "Facenet512": st.session_state["thresh_oklusi"] if is_oklusi else st.session_state["thresh_facenet"],
        }
        if vektor.get(model_penentu) is None:
            model_penentu = "ArcFace"

        kandidat, lolos, detail_model, konsensus, _ = evaluasi_konsensus(
            daftar_referensi,
            vektor,
            ambang,
            primary_anchor=st.session_state["primary_anchor"],
        )
        if not siswa["terdaftar"]:
            hasil = "NISN Belum Terdaftar"
        elif lolos is None:
            hasil = "Ditolak"
        elif lolos["nisn"] == siswa["nisn"]:
            hasil = "Dikenali"
        else:
            hasil = "Salah Identitas"

        if detail_model.get(model_penentu, {}).get("status") == "Dikenali":
            model_tercatat = model_penentu
            jarak_tercatat = detail_model[model_penentu]["jarak"]
        else:
            lolos_models = [
                (mk, mv["jarak"]) for mk, mv in detail_model.items() if mv.get("status") == "Dikenali"
            ]
            if lolos_models:
                best_m, best_j = min(lolos_models, key=lambda x: x[1])
                model_tercatat = f"Konsensus ({best_m})"
                jarak_tercatat = best_j
            else:
                model_tercatat = model_penentu
                jarak_tercatat = detail_model.get(model_penentu, {}).get("jarak")

        if catat_ke_log:
            tgl_str = time.strftime("%Y-%m-%d")
            jam_str = time.strftime("%H:%M:%S")
            db.simpan_log_komparasi({
                "tanggal": tgl_str,
                "waktu": jam_str,
                "mode_oklusi": status_oklusi,
                "siswa_teridentifikasi": lolos["nama_siswa"] if lolos else "Tidak Dikenali",
                "arcface_status": detail_model.get("ArcFace", {}).get("status", "Ditolak"),
                "arcface_jarak": detail_model.get("ArcFace", {}).get("jarak", 1.0),
                "arcface_durasi": durasi.get("ArcFace", 0.0),
                "insight_status": detail_model.get("InsightFace", {}).get("status", "Ditolak"),
                "insight_jarak": detail_model.get("InsightFace", {}).get("jarak", 1.0),
                "insight_durasi": durasi.get("InsightFace", 0.0),
                "facenet_status": detail_model.get("Facenet512", {}).get("status", "Ditolak"),
                "facenet_jarak": detail_model.get("Facenet512", {}).get("jarak", 1.0),
                "facenet_durasi": durasi.get("Facenet512", 0.0),
            })
            if hasil == "Dikenali" and lolos is not None and lolos.get("id_siswa") is not None:
                ok_pres, _ = db.catat_presensi(
                    id_siswa=lolos["id_siswa"],
                    nama_siswa=lolos["nama_siswa"],
                    model=model_tercatat,
                    skor_jarak=jarak_tercatat if jarak_tercatat is not None else 0.0,
                    status_oklusi=status_oklusi,
                    status_konsensus=konsensus,
                )
                if ok_pres:
                    presensi_baru_tercatat += 1
                else:
                    presensi_sudah_ada += 1

        hasil_pengujian.append(
            {
                "nisn_target": siswa["nisn"],
                "nama_target": siswa["nama_siswa"],
                "nisn_teridentifikasi": kandidat["nisn"] if kandidat else None,
                "nama_teridentifikasi": kandidat["nama_siswa"] if kandidat else None,
                "hasil": hasil,
                "status_oklusi": status_oklusi,
                "model_digunakan": model_tercatat,
                "skor_jarak": jarak_tercatat,
                "status_konsensus": konsensus,
                "detail_model": detail_model,
            }
        )

    db.simpan_log_pengujian_csv(batch_id, hasil_pengujian)
    return batch_id, hasil_pengujian, presensi_baru_tercatat, presensi_sudah_ada


# ============================================================
# SIDEBAR 6 MODUL (SESUAI TABEL 3.2 BAB III)
# ============================================================
with st.sidebar:
    st.markdown("""<div class="sidebar-brand">
<div class="brand-title">SMK PGRI Sukoharjo</div>
<div class="brand-sub">Sistem Presensi Biometrik Wajah</div>
</div>""", unsafe_allow_html=True)

    daftar_menu = [
        "Presensi Siswa",
        "Registrasi Siswa Baru",
        "Data Siswa & Log Kehadiran",
        "Laporan Evaluasi Skripsi",
        "Simulasi & Demo Uji Satuan",
        "Pengaturan Sistem",
    ]
    if st.session_state.get("menu") == "Pengujian Kondisi & LFW":
        st.session_state["menu"] = "Simulasi & Demo Uji Satuan"
    for m in daftar_menu:
        is_active = st.session_state["menu"] == m
        if st.button(m, key=f"nav_btn_{m}", use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state["menu"] = m
            st.rerun()

    st.markdown(f"""<div class="sidebar-footer">
<div class="footer-divider"></div>
<div class="footer-row"><span>Primary Anchor</span><span class="footer-val">{st.session_state['primary_anchor']}</span></div>
<div class="footer-row"><span>Ambang Normal (I/A/F)</span><span class="footer-val">{st.session_state['thresh_insight']:.2f}/{st.session_state['thresh_arcface']:.2f}/{st.session_state['thresh_facenet']:.2f}</span></div>
<div class="footer-row"><span>Ambang Oklusi</span><span class="footer-val">{st.session_state['thresh_oklusi']:.2f}</span></div>
</div>""", unsafe_allow_html=True)

menu = st.session_state["menu"]

# ============================================================
# 1. MODUL PRESENSI SISWA (KAMERA LANGSUNG / DIRECT CAMERA CAPTURE)
# Fungsi: Mengambil foto langsung via webcam, menjalankan pipeline deteksi +
# oklusi + konsensus 3 model, mencatat kehadiran harian bebas duplikasi ke
# `log_kehadiran`, dan menyimpan metrik pemindaian ke `log_komparasi_scan`.
# ============================================================
if menu == "Presensi Siswa":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Modul Operasional (Direct Camera Capture)</div>
            <h1 class="page-title">Presensi Wajah Mandiri Siswa</h1>
            <div class="page-desc">Mengambil foto langsung dari kamera dengan deteksi oklusi anatomis otomatis (masker & tangan) serta konsensus identitas tunggal.</div>
        </div>
    """, unsafe_allow_html=True)

    col_cam, col_res = st.columns([1.1, 1], gap="large")
    with col_cam:
        st.markdown('<div class="dark-panel"><div class="dark-panel-title">Kamera Pemindai</div><div class="dark-panel-desc">Arahkan wajah ke kamera secara langsung (tanpa unggah berkas foto).</div>', unsafe_allow_html=True)
        uploaded_image = st.camera_input("Kamera Presensi Siswa:")
        st.caption("Otomatis mengunci 1 wajah terbesar, mendeteksi oklusi masker/tangan, dan menolak presensi ganda harian.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        st.markdown('<div class="dark-panel"><div class="dark-panel-title">Status Verifikasi Kehadiran</div><div class="dark-panel-desc">Hasil verifikasi ditampilkan setelah pengambilan foto.</div>', unsafe_allow_html=True)
        if uploaded_image is not None:
            daftar_siswa = db.ambil_semua_siswa()
            if not daftar_siswa:
                st.warning("Basis data siswa kosong. Daftarkan siswa terlebih dahulu pada Modul Registrasi Siswa Baru.")
            else:
                with st.spinner("Mendeteksi wajah, mengecek oklusi, dan memverifikasi konsensus 3 model..."):
                    face_crop, _, det_name, is_oklusi, status_oklusi, detail_oklusi, vektor, durasi = proses_ekstraksi_citra(
                        uploaded_image, is_mirror=True
                    )
                if face_crop is None:
                    st.markdown("""
                        <div class="attendance-pass-fail">
                            <div class="pass-topbar-fail"><span class="pass-badge-fail">Wajah Tidak Terdeteksi</span></div>
                            <div class="pass-content">
                                <div style="font-weight:700; color:#f87171; font-size:1.1rem;">Gagal Membaca Wajah</div>
                                <div style="font-size:0.85rem; color:#cbd5e1; margin-top:0.25rem;">Pastikan pencahayaan cukup dan wajah menghadap kamera.</div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    tau_okl = st.session_state["thresh_oklusi"]
                    ambang = {
                        "InsightFace": tau_okl if is_oklusi else st.session_state["thresh_insight"],
                        "ArcFace": tau_okl if is_oklusi else st.session_state["thresh_arcface"],
                        "Facenet512": tau_okl if is_oklusi else st.session_state["thresh_facenet"],
                    }
                    anchor = st.session_state["primary_anchor"]
                    kandidat, lolos, hasil_komp, konsensus, _ = evaluasi_konsensus(
                        daftar_siswa, vektor, ambang, primary_anchor=anchor
                    )
                    tgl_str = time.strftime("%Y-%m-%d")
                    jam_str = time.strftime("%H:%M:%S")

                    if lolos is not None:
                        if hasil_komp.get(anchor, {}).get("status") == "Dikenali":
                            model_tercatat = anchor
                            jarak_tercatat = hasil_komp[anchor]["jarak"]
                        else:
                            model_lolos_list = [
                                (m_k, m_v["jarak"])
                                for m_k, m_v in hasil_komp.items()
                                if m_v.get("status") == "Dikenali"
                            ]
                            if model_lolos_list:
                                best_m, best_j = min(model_lolos_list, key=lambda x: x[1])
                                model_tercatat = f"Konsensus ({best_m})"
                                jarak_tercatat = best_j
                            else:
                                model_tercatat = anchor
                                jarak_tercatat = hasil_komp.get(anchor, {}).get("jarak", 1.0)
                        sukses, pesan = db.catat_presensi(
                            id_siswa=lolos["id_siswa"],
                            nama_siswa=lolos["nama_siswa"],
                            model=model_tercatat,
                            skor_jarak=jarak_tercatat,
                            status_oklusi=status_oklusi,
                            status_konsensus=konsensus,
                        )
                        st.markdown(f"""
                            <div class="attendance-pass">
                                <div class="pass-topbar">
                                    <span class="pass-badge">Hadir Terverifikasi</span>
                                    <span style="font-size:0.75rem; color:#94a3b8; font-weight:600;">{tgl_str}</span>
                                </div>
                                <div class="pass-content">
                                    <div class="pass-fullname">{lolos['nama_siswa']}</div>
                                    <div class="pass-info-grid">
                                        <div><div class="pass-info-item-label">Kode/NISN</div><div class="pass-info-item-val">{lolos['nisn']}</div></div>
                                        <div><div class="pass-info-item-label">Kelas</div><div class="pass-info-item-val">{lolos['kelas']}</div></div>
                                        <div><div class="pass-info-item-label">Jam</div><div class="pass-info-item-val">{jam_str} WIB</div></div>
                                        <div><div class="pass-info-item-label">Kondisi</div><div class="pass-info-item-val">{status_oklusi} ({konsensus})</div></div>
                                    </div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                        if not sukses:
                            st.caption(f"Catatan: {pesan}")
                    else:
                        st.markdown("""
                            <div class="attendance-pass-fail">
                                <div class="pass-topbar-fail"><span class="pass-badge-fail">Verifikasi Gagal</span></div>
                                <div class="pass-content">
                                    <div style="font-weight:700; color:#f87171; font-size:1.1rem;">Wajah Tidak Dikenali</div>
                                    <div style="font-size:0.85rem; color:#cbd5e1; margin-top:0.25rem;">Jarak vektor melebihi ambang batas toleransi yang ditetapkan.</div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)

                    db.simpan_log_komparasi({
                        "tanggal": tgl_str, "waktu": jam_str, "mode_oklusi": status_oklusi,
                        "siswa_teridentifikasi": lolos["nama_siswa"] if lolos else "Tidak Dikenali",
                        "arcface_status": hasil_komp.get("ArcFace", {}).get("status", "Ditolak"),
                        "arcface_jarak": hasil_komp.get("ArcFace", {}).get("jarak", 1.0),
                        "arcface_durasi": durasi.get("ArcFace", 0.0),
                        "insight_status": hasil_komp.get("InsightFace", {}).get("status", "Ditolak"),
                        "insight_jarak": hasil_komp.get("InsightFace", {}).get("jarak", 1.0),
                        "insight_durasi": durasi.get("InsightFace", 0.0),
                        "facenet_status": hasil_komp.get("Facenet512", {}).get("status", "Ditolak"),
                        "facenet_jarak": hasil_komp.get("Facenet512", {}).get("jarak", 1.0),
                        "facenet_durasi": durasi.get("Facenet512", 0.0),
                    })

                    with st.expander("Detail Evaluasi 3 Model AI (512-D Cosine)", expanded=False):
                        st.caption(f"Detektor: {det_name} ({durasi['Deteksi']} ms) | Rasio kulit bawah: {detail_oklusi['rasio_kulit_bawah']} | ΔCr bibir: {detail_oklusi['delta_cr']}")
                        df_metrik = pd.DataFrame([
                            {
                                "Model": m,
                                "Status": hasil_komp[m]["status"],
                                "Jarak Kosinus": f"{hasil_komp[m]['jarak']:.4f}",
                                "Ambang": f"{hasil_komp[m]['threshold']:.2f}",
                                "Latensi": f"{durasi[m]:.1f} ms",
                            }
                            for m in ["InsightFace", "ArcFace", "Facenet512"] if m in hasil_komp
                        ])
                        st.dataframe(df_metrik, use_container_width=True, hide_index=True)
        else:
            st.markdown('<div style="border:1px dashed #374151; border-radius:8px; padding:2.5rem 1rem; text-align:center; color:#94a3b8;">Menunggu pengambilan foto dari kamera.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# 2. MODUL REGISTRASI SISWA BARU (ONE-SHOT)
# Fungsi: Mendaftarkan identitas siswa baru (NISN unik, nama, kelas, atribut
# kacamata) dari 1 foto frontal menjadi 3 vektor embedding 512-D di SQLite.
# ============================================================
elif menu == "Registrasi Siswa Baru":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Administrasi Siswa</div>
            <h1 class="page-title">Pendaftaran Identitas Siswa Baru (One-Shot)</h1>
            <div class="page-desc">Satu foto referensi frontal menghasilkan tiga vektor 512-D ternormalisasi L2 untuk InsightFace, ArcFace, dan FaceNet-512.</div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 1], gap="large")
    with col1:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        nisn = st.text_input("Kode Subjek / NISN:", placeholder="Contoh: Siswa-01 atau 0071234567")
        nama = st.text_input("Nama Lengkap Siswa:")
        kelas = st.selectbox(
            "Tingkat Kelas:",
            ["X RPL", "XI RPL", "XII RPL", "X TKJ", "XI TKJ", "XII TKJ", "X BD", "XI BD", "XII BD", "X MPLB", "XI MPLB", "XII MPLB"],
        )
        berkacamata = st.checkbox("Siswa mengenakan kacamata sehari-hari")
        metode = st.radio("Metode Pengambilan:", ["Kamera Laptop / HP", "Unggah Berkas"], horizontal=True)
        foto_daftar = st.camera_input("Ambil foto:") if metode == "Kamera Laptop / HP" else st.file_uploader("Pilih file foto frontal:", type=["jpg", "jpeg", "png"])
        tombol_daftar = st.button("Daftarkan Siswa ke Basis Data", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="dark-panel">
                <div class="dark-panel-title">Standar Foto Referensi</div>
                <ul style="font-size:0.85rem; color:#cbd5e1; padding-left:1.2rem; line-height:1.6;">
                    <li>Wajah menghadap lurus ke depan (frontal) dengan pencahayaan merata.</li>
                    <li>Tidak mengenakan masker atau penutup tangan saat pendaftaran.</li>
                    <li>Area mata dan dahi terlihat jelas.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
        if tombol_daftar:
            if not nisn or not nama or foto_daftar is None:
                st.warning("Lengkapi Kode/NISN, Nama, dan Foto terlebih dahulu.")
            else:
                with st.spinner("Mengekstrak fitur 512-D ketiga model..."):
                    face_crop, img_pil, _, _, _, _, vektor, _ = proses_ekstraksi_citra(
                        foto_daftar, is_mirror=(metode == "Kamera Laptop / HP")
                    )
                if face_crop is None:
                    st.error("Wajah gagal terdeteksi pada foto pendaftaran.")
                else:
                    st.image(img_pil, caption=f"Foto Pendaftaran: {nama}", width=220)
                    sukses, pesan = db.simpan_siswa_multi_model(
                        nisn=nisn, nama_siswa=nama, kelas=kelas, vektor_dict=vektor,
                        berkacamata=1 if berkacamata else 0, foto_bytes=foto_daftar.getvalue(),
                    )
                    if sukses:
                        st.success(pesan)
                    else:
                        st.error(pesan)

# ============================================================
# 3. MODUL DATA SISWA & LOG KEHADIRAN
# Fungsi: Menampilkan & mengekspor rekap presensi harian (Tab 1), mengelola/
# menghapus data siswa terdaftar (Tab 2), serta memvalidasi & menjalankan
# pengujian batch foto siswa dari `data/siswa_pgri_uji.csv` (Tab 3).
# ============================================================
elif menu == "Data Siswa & Log Kehadiran":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Data Operasional</div>
            <h1 class="page-title">Data Siswa Terdaftar & Log Kehadiran</h1>
            <div class="page-desc">Pengelolaan data siswa di SQLite dan rekap kehadiran harian bebas duplikasi.</div>
        </div>
    """, unsafe_allow_html=True)

    tab_log, tab_siswa, tab_uji_csv = st.tabs([
        "Log Kehadiran Harian",
        "Daftar Siswa Terdaftar",
        "Pengujian Foto CSV",
    ])
    # Tab 1: Menampilkan dan mengunduh rekap kehadiran harian dari tabel `log_kehadiran`
    with tab_log:
        df_log = db.ambil_log_presensi_df()
        if len(df_log) > 0:
            st.dataframe(df_log, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Rekap Kehadiran (.CSV)",
                df_log.to_csv(index=False).encode("utf-8"),
                file_name=f"Presensi_SMK_{time.strftime('%Y%m%d')}.csv",
                mime="text/csv", type="primary",
            )
        else:
            st.info("Belum ada catatan presensi harian.")

    # Tab 2: Menampilkan daftar siswa terdaftar di SQLite beserta fitur hapus siswa
    with tab_siswa:
        daftar_siswa = db.ambil_semua_siswa()
        if daftar_siswa:
            st.dataframe(pd.DataFrame([
                {"ID": s["id_siswa"], "Kode/NISN": s["nisn"], "Nama": s["nama_siswa"], "Kelas": s["kelas"], "Kacamata": "Ya" if s["berkacamata"] else "Tidak"}
                for s in daftar_siswa
            ]), use_container_width=True, hide_index=True)
            pilih = st.selectbox("Pilih siswa:", [f"{s['id_siswa']} - {s['nama_siswa']}" for s in daftar_siswa])
            if st.button("Hapus Siswa Terpilih", type="secondary"):
                db.hapus_siswa(int(pilih.split(" - ")[0]))
                st.success("Data siswa dihapus.")
                st.rerun()
        else:
            st.info("Belum ada siswa terdaftar.")

    # Tab 3: Memvalidasi CSV uji dan menjalankan pencocokan massal foto siswa ke database
    with tab_uji_csv:
        st.caption(
            "Foto pada data/siswa_pgri_uji.csv akan diuji terhadap embedding siswa yang sudah tersimpan. "
            "Pengujian ini tidak mendaftarkan atau mengubah data siswa."
        )
        try:
            dataset_siswa = db.ambil_siswa_dataset_uji()
        except (OSError, ValueError) as error:
            st.error(f"CSV uji tidak dapat dibaca: {error}")
        else:
            jumlah_terdaftar = sum(siswa["terdaftar"] for siswa in dataset_siswa)
            st.info(
                f"Terbaca {len(dataset_siswa)} baris CSV; "
                f"{jumlah_terdaftar} cocok dengan siswa di database dan "
                f"{len(dataset_siswa) - jumlah_terdaftar} belum terdaftar."
            )
            st.dataframe(
                pd.DataFrame([
                    {
                        "NISN": siswa["nisn"],
                        "Nama": siswa["nama_siswa"],
                        "Foto": os.path.relpath(siswa["foto_file"], os.path.dirname(db.CSV_UJI_NAME)),
                        "Status Database": "Embedding tersedia" if siswa["terdaftar"] else "Belum terdaftar",
                    }
                    for siswa in dataset_siswa
                ]),
                use_container_width=True,
                hide_index=True,
            )

            catat_ke_log_csv = st.checkbox(
                "Catat hasil pengujian yang dikenali ke Log Kehadiran Harian & Riwayat Pemindaian",
                value=True,
            )
            if st.button("Uji Semua Foto CSV", type="primary"):
                with st.spinner("Mengekstrak wajah dan mencocokkan foto CSV dengan database..."):
                    batch_id, hasil_pengujian, pres_baru, pres_ada = jalankan_uji_dataset_csv(
                        catat_ke_log=catat_ke_log_csv
                    )
                st.session_state["ringkasan_uji_dataset_csv"] = {
                    "batch_id": batch_id,
                    "dikenali": sum(h["hasil"] == "Dikenali" for h in hasil_pengujian),
                    "salah_identitas": sum(h["hasil"] == "Salah Identitas" for h in hasil_pengujian),
                    "ditolak": sum(h["hasil"] == "Ditolak" for h in hasil_pengujian),
                    "belum_terdaftar": sum(h["hasil"] == "NISN Belum Terdaftar" for h in hasil_pengujian),
                    "wajah_tidak_terdeteksi": sum(h["hasil"] == "Wajah Tidak Terdeteksi" for h in hasil_pengujian),
                    "presensi_baru": pres_baru,
                    "presensi_sudah_ada": pres_ada,
                }
                st.rerun()

            ringkasan = st.session_state.get("ringkasan_uji_dataset_csv")
            if ringkasan:
                info_pres = ""
                if "presensi_baru" in ringkasan:
                    info_pres = (
                        f" | Log Kehadiran: {ringkasan['presensi_baru']} baru dicatat, "
                        f"{ringkasan['presensi_sudah_ada']} sudah tercatat hari ini."
                    )
                st.success(
                    f"Batch {ringkasan['batch_id']}: {ringkasan['dikenali']} dikenali benar, "
                    f"{ringkasan['salah_identitas']} salah identitas, {ringkasan['ditolak']} ditolak, "
                    f"{ringkasan['belum_terdaftar']} belum terdaftar, "
                    f"{ringkasan['wajah_tidak_terdeteksi']} wajah tidak terdeteksi.{info_pres}"
                )

            df_uji = db.ambil_log_pengujian_csv_df()
            if not df_uji.empty:
                st.subheader("Riwayat Hasil Pengujian CSV")
                st.dataframe(df_uji, use_container_width=True, hide_index=True)
                st.download_button(
                    "Unduh Hasil Pengujian CSV",
                    df_uji.to_csv(index=False).encode("utf-8"),
                    file_name=f"Hasil_Uji_Siswa_{time.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                )

# ============================================================
# 4. MODUL LAPORAN EVALUASI SKRIPSI (DATA RIIL LFW & SMK)
# Fungsi: Menyajikan seluruh hasil evaluasi BAB IV dalam 3 tab:
# - Tab 1: Penyiapan, pelatihan SVM, & hasil evaluasi Jalur 1 (LFW 200 subjek).
# - Tab 2: Evaluasi Jalur 2 siswa SMK (simulasi 6 kondisi / folder dataset + McNemar).
# - Tab 3: Ringkasan komparasi BAB IV (Akurasi/Presisi/Recall/F1 %, Ketahanan %,
#          Skor Komposit %, riwayat konsensus, tabel arsitektur, & audit data).
# ============================================================
elif menu == "Laporan Evaluasi Skripsi":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Laporan Evaluasi Empiris (BAB IV)</div>
            <h1 class="page-title">Evaluasi Dua Jalur & Rekomendasi Model Optimal</h1>
            <div class="page-desc">Menjalankan dan menampilkan hasil komputasi aktual Jalur 1 (LFW SVM) dan Jalur 2 (Siswa SMK).</div>
        </div>
    """, unsafe_allow_html=True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    eval_lfw_path = os.path.join(base_dir, "data", "hasil_evaluasi_lfw.json")
    eval_smk_path = os.path.join(base_dir, "data", "hasil_evaluasi.json")

    tab_lfw, tab_smk, tab_live = st.tabs([
        "Jalur 1: Dataset Baseline LFW (SVM)",
        "Jalur 2: Dataset Siswa SMK & Rekomendasi",
        "Komparasi & Riwayat Pemindaian Langsung",
    ])

    # Tab 1: Menyiapkan dataset LFW (200 subjek), melatih SVM 3 model, dan menampilkan metrik LFW
    with tab_lfw:
        lfw_dir = st.text_input("Direktori Dataset LFW (200 Subjek):", value="data/lfw_200")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("1. Unduh & Siapkan LFW (200 Subjek)", type="secondary"):
                with st.spinner("Mengunduh & membagi LFW (100/50/50)..."):
                    manifest = siapkan_dataset_lfw(target_dir=lfw_dir)
                st.success("Dataset baseline LFW siap.")
                st.json(manifest)
        with c2:
            if st.button("2. Latih SVM & Uji LFW", type="primary"):
                with st.spinner("Melatih SVM 100 subjek, kalibrasi EER, dan menguji 50 subjek tak terlatih..."):
                    res_lfw = jalankan_evaluasi_lfw(lfw_dir, app_insight, output_json_path=eval_lfw_path)
                if "model" in res_lfw:
                    st.success(f"Model Terbaik LFW: {res_lfw['model_terbaik_lfw']}")
                else:
                    st.warning(res_lfw.get("status", "Gagal menjalankan evaluasi LFW."))

        if os.path.exists(eval_lfw_path):
            with open(eval_lfw_path, "r", encoding="utf-8") as fl:
                data_lfw = json.load(fl)
            st.info(f"Model Terbaik Baseline LFW: **{data_lfw.get('model_terbaik_lfw', '-')}**")
            df_lfw = pd.DataFrame.from_dict(data_lfw["model"], orient="index").reset_index().rename(columns={"index": "Model"})
            st.dataframe(df_lfw, use_container_width=True, hide_index=True)

    # Tab 2: Menjalankan evaluasi dataset siswa SMK (simulasi 6 kondisi / folder) + uji McNemar
    with tab_smk:
        st.markdown("##### Jalur 2A — Evaluasi Otomatis 31 Siswa SMK (CSV) + Simulasi 6 Kondisi Terkontrol")
        st.caption(
            "Cocok bila foto uji siswa SMK yang tersedia seluruhnya dalam kondisi normal (`data/siswa_pgri_uji.csv`). "
            "Sistem menguji foto asli (**normal**) ditambah **5 simulasi terkontrol** (**redup**, **backlight**, "
            "**masker sintetis**, **oklusi tangan sintetis**, **sudut miring 15°**) terhadap embedding referensi SQLite — "
            "menghasilkan kalibrasi EER, Akurasi/Presisi/Recall/F1 (%), Uji McNemar, dan Skor Komposit."
        )
        if st.button("Jalankan Evaluasi SMK (Siswa CSV + Simulasi 6 Kondisi)", type="primary"):
            import importlib
            if not hasattr(evaluator_mod, "jalankan_evaluasi_smk_csv_simulasi"):
                evaluator_mod = importlib.reload(evaluator_mod)
            try:
                dataset_smk_csv = db.ambil_siswa_dataset_uji()
            except (OSError, ValueError) as err_csv:
                st.error(f"Gagal membaca CSV uji siswa SMK: {err_csv}")
            else:
                prog_bar = st.progress(0.0, text="Memulai evaluasi 6 kondisi siswa SMK...")

                # Callback pembaruan progress bar antarmuka selama proses evaluasi 6 kondisi berjalan
                def _upd_prog(frac, msg):
                    prog_bar.progress(min(1.0, max(0.0, float(frac))), text=msg)

                res_smk_sim = evaluator_mod.jalankan_evaluasi_smk_csv_simulasi(
                    dataset_smk_csv,
                    app_insight,
                    output_json_path=eval_smk_path,
                    progress_callback=_upd_prog,
                )
                prog_bar.empty()
                if "rekomendasi_optimal" in res_smk_sim:
                    st.rerun()
                else:
                    st.warning(res_smk_sim.get("status", "Gagal menjalankan evaluasi simulasi SMK."))

        with st.expander("Jalur 2B — Evaluasi dari Folder Kondisi Asli Terpisah (opsional: data/smk_dataset)", expanded=False):
            smk_dir = st.text_input("Direktori Dataset Siswa SMK:", value="data/smk_dataset")
            if st.button("Jalankan Evaluasi Folder data/smk_dataset", type="secondary"):
                with st.spinner("Mengevaluasi dataset folder siswa SMK (EER, kondisi/oklusi, waktu CPU, McNemar, Skor S)..."):
                    res_smk = jalankan_evaluasi_smk(smk_dir, app_insight, output_json_path=eval_smk_path)
                if "rekomendasi_optimal" in res_smk:
                    st.success(f"Rekomendasi Model Optimal: {res_smk['rekomendasi_optimal']}")
                else:
                    st.warning(res_smk.get("status", "Gagal memuat data SMK."))

        if os.path.exists(eval_smk_path):
            with open(eval_smk_path, "r", encoding="utf-8") as fs:
                hasil_smk = json.load(fs)
            st.success(f"Rekomendasi Model Optimal (w=0,7): **{hasil_smk.get('rekomendasi_optimal', '-')}**")
            if hasil_smk.get("metode_evaluasi"):
                st.caption(f"Metode Evaluasi: {hasil_smk['metode_evaluasi']}")
            if "agregat" in hasil_smk:
                jml_uji_lbl = hasil_smk.get("jumlah_sampel_uji", "-")
                st.subheader(f"Hasil Agregat Evaluasi Siswa SMK ({jml_uji_lbl} Citra Uji)")
                st.dataframe(pd.DataFrame(hasil_smk["agregat"]), use_container_width=True, hide_index=True)
            if "per_kondisi" in hasil_smk:
                st.subheader("Analisis Ketahanan per Kondisi Visual & Oklusi")
                st.dataframe(pd.DataFrame(hasil_smk["per_kondisi"]), use_container_width=True, hide_index=True)
            if "mcnemar" in hasil_smk:
                st.subheader("Uji Statistik McNemar (Koreksi Bonferroni α' = 0,0167)")
                st.dataframe(pd.DataFrame(hasil_smk["mcnemar"]), use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada hasil evaluasi SMK (`data/hasil_evaluasi.json`). Klik tombol **Jalankan Evaluasi SMK (Siswa CSV + Simulasi 6 Kondisi)** di atas untuk menghasilkan laporan lengkap.")

    # Tab 3: Menampilkan ringkasan lengkap BAB IV (Akurasi/Presisi/Recall/F1 %, Ketahanan %, Komposit %, Riwayat)
    with tab_live:
        st.markdown("### Laporan Komparasi & Rekomendasi Model AI (BAB IV)")
        st.caption(
            "Menjawab evaluasi **Akurasi, Presisi, Recall, dan F1-Score (%)** pada data siswa SMK, "
            "**Ketahanan (Robustness) Tertinggi (%)**, serta **Model Paling Optimal (%)** untuk "
            "InsightFace (`buffalo_l` ONNX), ArcFace (DeepFace), dan FaceNet-512 (DeepFace)."
        )

        df_komp = db.ambil_log_komparasi_df()
        if not hasattr(db, "ambil_batch_pengujian_csv_terbaru"):
            import importlib
            db = importlib.reload(db)
        if not hasattr(evaluator_mod, "hitung_status_pareto"):
            import importlib
            evaluator_mod = importlib.reload(evaluator_mod)
        batch_csv_id, batch_csv_tgl, batch_csv_wkt, batch_csv_rows = db.ambil_batch_pengujian_csv_terbaru()
        data_lfw_live = None
        hasil_smk_live = None
        if os.path.exists(eval_lfw_path):
            try:
                with open(eval_lfw_path, "r", encoding="utf-8") as fl_live:
                    data_lfw_live = json.load(fl_live)
            except (OSError, ValueError):
                data_lfw_live = None
        if os.path.exists(eval_smk_path):
            try:
                with open(eval_smk_path, "r", encoding="utf-8") as fs_live:
                    hasil_smk_live = json.load(fs_live)
            except (OSError, ValueError):
                hasil_smk_live = None

        lfw_models = data_lfw_live.get("model", {}) if data_lfw_live else {}
        model_keys = ["InsightFace", "ArcFace", "Facenet512"]
        model_labels = {
            "InsightFace": "InsightFace",
            "ArcFace": "ArcFace",
            "Facenet512": "FaceNet-512",
        }

        # ------------------------------------------------------------
        # HITUNG METRIK SISWA SMK: Prioritas 1 = hasil_evaluasi.json (Jalur 2),
        # Prioritas 2 = Batch Pengujian Foto CSV Siswa SMK terbaru (log_pengujian_presensi)
        # ------------------------------------------------------------
        sumber_smk = None
        smk_metrics_per_model = {}
        smk_rows_table = []
        kondisi_rows_table = []
        ketahanan_score_map = {}
        ketahanan_detail_map = {}
        komposit_res = None
        pareto_status_map = {}
        pareto_f1_map = {}
        pareto_waktu_map = {}
        sumber_waktu_komposit = ""

        if hasil_smk_live and hasil_smk_live.get("agregat"):
            sumber_smk = "Evaluasi Dataset Siswa SMK Multi-Kondisi (`data/hasil_evaluasi.json`)"
            for row in hasil_smk_live["agregat"]:
                m_key = row["Model"]
                smk_metrics_per_model[m_key] = {
                    "akurasi": float(row.get("Akurasi (%)", 0.0)),
                    "presisi_makro": float(row.get("Presisi Makro (%)", 0.0)),
                    "recall_makro": float(row.get("Recall Makro (%)", 0.0)),
                    "f1_makro": float(row.get("F1-Score Makro (%)", 0.0)),
                    "f1_mikro": float(row.get("F1-Score Mikro (%)", 0.0)),
                    "waktu_ms": float(row.get("Waktu CPU (ms)", 0.0)),
                    "eer": row.get("EER", "-"),
                }
                smk_rows_table.append({
                    "Model": model_labels.get(m_key, m_key),
                    "Akurasi (%)": f"{row.get('Akurasi (%)', 0.0):.2f}%",
                    "Presisi Makro (%)": f"{row.get('Presisi Makro (%)', 0.0):.2f}%",
                    "Recall Makro (%)": f"{row.get('Recall Makro (%)', 0.0):.2f}%",
                    "F1-Score Makro (%)": f"{row.get('F1-Score Makro (%)', 0.0):.2f}%",
                    "F1-Score Mikro (%)": f"{row.get('F1-Score Mikro (%)', 0.0):.2f}%",
                    "EER": f"{row.get('EER', 0.0):.4f}",
                    "Waktu CPU (ms)": f"{row.get('Waktu CPU (ms)', 0.0):.1f} ms",
                })

            per_kond_raw = hasil_smk_live.get("per_kondisi", [])
            for rk in per_kond_raw:
                kondisi_rows_table.append({
                    "Kondisi / Atribut": rk["Kondisi"],
                    "Model": model_labels.get(rk["Model"], rk["Model"]),
                    "Jumlah Sampel": rk["Jumlah"],
                    "Tingkat Keberhasilan (%)": f"{rk['Akurasi (%)']:.2f}%",
                    "F1-Score Makro (%)": f"{rk['F1-Score Makro (%)']:.2f}%",
                })

            # Hitung ketahanan rata-rata dari 5 kondisi menantang aktual sistem
            # (untuk masker & oklusi_tangan, ambil mode Adaptif 0.55 agar tidak terhitung ganda dengan Tau EER)
            for m_key in model_keys:
                sub_sulit = []
                for rk in per_kond_raw:
                    if rk["Model"] != m_key:
                        continue
                    k_low = str(rk["Kondisi"]).lower()
                    if k_low.startswith("normal"):
                        continue
                    if (k_low.startswith("masker") or k_low.startswith("oklusi_tangan")) and "tau eer" in k_low:
                        continue
                    sub_sulit.append(rk["Akurasi (%)"])
                if not sub_sulit:
                    sub_sulit = [rk["Akurasi (%)"] for rk in per_kond_raw if rk["Model"] == m_key]
                rata_tahan = float(np.mean(sub_sulit)) if sub_sulit else smk_metrics_per_model.get(m_key, {}).get("akurasi", 0.0)
                ketahanan_score_map[m_key] = round(rata_tahan, 2)
                ketahanan_detail_map[m_key] = (
                    f"Rerata keberhasilan {len(sub_sulit)} kondisi menantang "
                    f"(redup, backlight, sudut miring, masker & oklusi tangan adaptif 0,55): {rata_tahan:.2f}%"
                )

            komposit_res = hasil_smk_live.get("skor_komposit")
            pareto_f1_map = {m_k: smk_metrics_per_model[m_k]["f1_makro"] for m_k in model_keys if m_k in smk_metrics_per_model}
            pareto_waktu_map = {m_k: smk_metrics_per_model[m_k]["waktu_ms"] for m_k in model_keys if m_k in smk_metrics_per_model}
            pareto_status_map = hasil_smk_live.get("status_pareto") or evaluator_mod.hitung_status_pareto(pareto_f1_map, pareto_waktu_map)
            sumber_waktu_komposit = "F1-Score Makro & Waktu CPU Evaluasi SMK (Persamaan 2.10)"

        elif batch_csv_rows:
            sumber_smk = (
                f"Pengujian Batch Foto Siswa SMK CSV (`{len(batch_csv_rows)} siswa`, "
                f"batch `{batch_csv_id[:8]}` pada {batch_csv_tgl} {batch_csv_wkt})"
            )
            valid_csv_rows = [r for r in batch_csv_rows if r["hasil"] != "NISN Belum Terdaftar"]
            for m_key in model_keys:
                y_true, y_pred, dists = [], [], []
                per_kond_map = {}
                for r in valid_csv_rows:
                    dm = r["detail_model"]
                    st_m = dm.get(m_key, {}).get("status", "Ditolak")
                    jarak_m = dm.get(m_key, {}).get("jarak")
                    if jarak_m is not None:
                        dists.append(float(jarak_m))
                    pred_nisn = r["nisn_teridentifikasi"] if (st_m == "Dikenali" and r["nisn_teridentifikasi"]) else "Tidak Dikenali"
                    y_true.append(r["nisn_target"])
                    y_pred.append(pred_nisn)
                    kond = r["status_oklusi"] or "Normal"
                    per_kond_map.setdefault(kond, ([], []))
                    per_kond_map[kond][0].append(r["nisn_target"])
                    per_kond_map[kond][1].append(pred_nisn)

                met = hitung_metrik_multikelas(y_true, y_pred) if y_true else {
                    "akurasi": 0.0, "presisi_makro": 0.0, "recall_makro": 0.0, "f1_makro": 0.0, "f1_mikro": 0.0
                }
                rerata_jarak = float(np.mean(dists)) if dists else 0.0
                waktu_ref = float(lfw_models.get(m_key, {}).get("rerata_waktu_uji_ms", 0.0))
                smk_metrics_per_model[m_key] = {
                    **met,
                    "rerata_jarak": round(rerata_jarak, 4),
                    "waktu_ms": waktu_ref,
                }
                smk_rows_table.append({
                    "Model": model_labels[m_key],
                    "Akurasi (%)": f"{met['akurasi']:.2f}%",
                    "Presisi Makro (%)": f"{met['presisi_makro']:.2f}%",
                    "Recall Makro (%)": f"{met['recall_makro']:.2f}%",
                    "F1-Score Makro (%)": f"{met['f1_makro']:.2f}%",
                    "F1-Score Mikro (%)": f"{met['f1_mikro']:.2f}%",
                    "Rerata Jarak Kosinus": f"{rerata_jarak:.4f}",
                })

                # Breakdown per kondisi oklusi
                skor_non_normal = []
                for kond_lbl, (yt_k, yp_k) in per_kond_map.items():
                    met_k = hitung_metrik_multikelas(yt_k, yp_k)
                    benar_k = sum(a == b for a, b in zip(yt_k, yp_k))
                    kondisi_rows_table.append({
                        "Kondisi / Atribut": kond_lbl,
                        "Model": model_labels[m_key],
                        "Jumlah Sampel": f"{benar_k}/{len(yt_k)}",
                        "Tingkat Keberhasilan (%)": f"{met_k['akurasi']:.2f}%",
                        "F1-Score Makro (%)": f"{met_k['f1_makro']:.2f}%",
                    })
                    if kond_lbl.lower() != "normal":
                        skor_non_normal.append(met_k["akurasi"])

                # Hitung skor ketahanan objektif: kondisi oklusi SMK + penolakan impostor LFW (jika ada) + penolakan scan asing
                komponen_tahan = []
                ket_parts = []
                if skor_non_normal:
                    okl_smk = float(np.mean(skor_non_normal))
                    komponen_tahan.append(okl_smk)
                    ket_parts.append(f"Oklusi SMK {okl_smk:.1f}%")
                else:
                    komponen_tahan.append(met["akurasi"])
                    ket_parts.append(f"SMK {met['akurasi']:.1f}%")

                if m_key in lfw_models:
                    tolak_lfw = float(lfw_models[m_key].get("penolakan_tak_terlatih_persen", 0.0))
                    komponen_tahan.append(tolak_lfw)
                    ket_parts.append(f"Penolakan Impostor LFW {tolak_lfw:.1f}%")

                if len(df_komp) > 0:
                    df_asing = df_komp[df_komp["Siswa Teridentifikasi"] == "Tidak Dikenali"]
                    if len(df_asing) > 0:
                        col_st = f"{model_labels[m_key]} Status"
                        tolak_live = float((df_asing[col_st] == "Ditolak").mean() * 100.0)
                        komponen_tahan.append(tolak_live)
                        ket_parts.append(f"Tolak Wajah Asing Langsung {tolak_live:.1f}%")

                ketahanan_score_map[m_key] = round(float(np.mean(komponen_tahan)), 2)
                ketahanan_detail_map[m_key] = " | ".join(ket_parts)

            # Tambahkan baris Konsensus 3 Model pada tabel metrik SMK
            yt_kons = [r["nisn_target"] for r in valid_csv_rows]
            yp_kons = [
                r["nisn_teridentifikasi"] if (r["hasil"] == "Dikenali" and r["nisn_teridentifikasi"]) else "Tidak Dikenali"
                for r in valid_csv_rows
            ]
            if yt_kons:
                met_kons = hitung_metrik_multikelas(yt_kons, yp_kons)
                smk_rows_table.append({
                    "Model": "Konsensus 3 Model (Sistem)",
                    "Akurasi (%)": f"{met_kons['akurasi']:.2f}%",
                    "Presisi Makro (%)": f"{met_kons['presisi_makro']:.2f}%",
                    "Recall Makro (%)": f"{met_kons['recall_makro']:.2f}%",
                    "F1-Score Makro (%)": f"{met_kons['f1_makro']:.2f}%",
                    "F1-Score Mikro (%)": f"{met_kons['f1_mikro']:.2f}%",
                    "Rerata Jarak Kosinus": "-",
                })

            # Hitung skor komposit S (w=0.7, 0.5, 0.9) dari F1-Score aktual + latensi CPU
            f1_for_komp = {}
            waktu_for_komp = {}
            for m_key in model_keys:
                f1_smk_val = smk_metrics_per_model[m_key]["f1_makro"]
                if m_key in lfw_models:
                    f1_lfw_val = float(lfw_models[m_key].get("f1_makro", f1_smk_val))
                    f1_for_komp[m_key] = round((f1_smk_val + f1_lfw_val) / 2.0, 2)
                    waktu_for_komp[m_key] = float(lfw_models[m_key].get("rerata_waktu_uji_ms", 1.0))
                    sumber_waktu_komposit = "Gabungan F1 Makro SMK & LFW serta Rerata Waktu Uji CPU LFW"
                else:
                    f1_for_komp[m_key] = f1_smk_val
                    col_ms = f"{model_labels[m_key]} ms"
                    waktu_for_komp[m_key] = (
                        float(df_komp[col_ms].dropna().mean())
                        if len(df_komp) > 0 and not df_komp[col_ms].dropna().empty
                        else 1.0
                    )
                    sumber_waktu_komposit = "F1 Makro SMK CSV & Rerata Waktu Pemindaian Langsung"
            komposit_res = hitung_rekomendasi_komposit(f1_for_komp, waktu_for_komp, w_list=(0.7, 0.5, 0.9))
            pareto_f1_map = dict(f1_for_komp)
            pareto_waktu_map = dict(waktu_for_komp)
            pareto_status_map = evaluator_mod.hitung_status_pareto(pareto_f1_map, pareto_waktu_map)

        # Statistik pemindaian langsung (log_komparasi_scan)
        total_scan = len(df_komp)
        ins_ms = float(df_komp["InsightFace ms"].dropna().mean()) if total_scan > 0 and not df_komp["InsightFace ms"].dropna().empty else 0.0
        arc_ms = float(df_komp["ArcFace ms"].dropna().mean()) if total_scan > 0 and not df_komp["ArcFace ms"].dropna().empty else 0.0
        fn_ms = float(df_komp["FaceNet-512 ms"].dropna().mean()) if total_scan > 0 and not df_komp["FaceNet-512 ms"].dropna().empty else 0.0

        # Tentukan pemenang untuk 3 pertanyaan utama skripsi
        best_optimal_key = (
            komposit_res["w=0.7"]["terbaik"]
            if komposit_res and "w=0.7" in komposit_res
            else (data_lfw_live.get("model_terbaik_lfw") if data_lfw_live else "InsightFace")
        )
        best_optimal_skor = (
            komposit_res["w=0.7"]["skor"].get(best_optimal_key, 0.0) * 100.0
            if komposit_res and "w=0.7" in komposit_res
            else 0.0
        )
        best_tahan_key = max(ketahanan_score_map, key=ketahanan_score_map.get) if ketahanan_score_map else best_optimal_key
        best_tahan_pct = ketahanan_score_map.get(best_tahan_key, 0.0)

        best_f1_key = (
            max(
                smk_metrics_per_model,
                key=lambda k: (smk_metrics_per_model[k]["f1_makro"], smk_metrics_per_model[k]["akurasi"], lfw_models.get(k, {}).get("f1_makro", 0.0)),
            )
            if smk_metrics_per_model
            else best_optimal_key
        )
        best_f1_val = smk_metrics_per_model.get(best_f1_key, {}).get("f1_makro", 0.0)
        best_acc_val = smk_metrics_per_model.get(best_f1_key, {}).get("akurasi", 0.0)

        # Banner Jawaban Utama Rumusan Masalah
        ringkasan_optimal_html = (
            f"Sumber Evaluasi SMK Aktif: <b>{sumber_smk}</b>.<br>"
            if sumber_smk
            else "Belum ada data pengujian SMK. Jalankan <b>Uji Semua Foto CSV</b> atau <b>Evaluasi Dataset Siswa SMK</b>.<br>"
        )
        st.markdown(f"""
            <div class="dark-panel" style="border-left: 5px solid #10b981; background: linear-gradient(135deg, rgba(6, 78, 59, 0.35), rgba(15, 23, 42, 0.9));">
                <div style="font-size: 1.15rem; font-weight: 800; color: #ffffff;">
                    Model Paling Optimal: {model_labels.get(best_optimal_key, best_optimal_key)}
                    {f"(Skor Komposit w=0,7: {best_optimal_skor:.1f}%)" if komposit_res else ""}
                </div>
                <div style="font-size: 0.88rem; color: #cbd5e1; margin-top: 0.5rem; line-height: 1.65;">
                    {ringkasan_optimal_html}
                    <b>Ketahanan (Robustness) Tertinggi:</b> <b>{model_labels.get(best_tahan_key, best_tahan_key)}</b>
                    ({best_tahan_pct:.2f}% — {ketahanan_detail_map.get(best_tahan_key, 'berdasarkan evaluasi oklusi & open-set')}).
                </div>
            </div>
        """, unsafe_allow_html=True)

        k_top1, k_top2, k_top3 = st.columns(3)
        k_top1.metric(
            "Model Paling Optimal (w=0,7)",
            model_labels.get(best_optimal_key, best_optimal_key),
            f"Skor Komposit {best_optimal_skor:.1f}%" if komposit_res else "Menunggu evaluasi",
        )
        k_top2.metric(
            "Ketahanan Tertinggi (Robustness)",
            model_labels.get(best_tahan_key, best_tahan_key),
            f"Skor Ketahanan {best_tahan_pct:.2f}%" if ketahanan_score_map else "Menunggu evaluasi",
        )
        k_top3.metric(
            "Performa Tertinggi Data Siswa SMK",
            model_labels.get(best_f1_key, best_f1_key),
            f"Akurasi {best_acc_val:.2f}% | F1 {best_f1_val:.2f}%" if smk_metrics_per_model else "Menunggu evaluasi",
        )

        # ------------------------------------------------------------
        # BAGIAN 1: AKURASI, PRESISI, RECALL, F1-SCORE (%) DATA SISWA SMK
        # ------------------------------------------------------------
        st.markdown("#### 1. Evaluasi Akurasi, Presisi, Recall & F1-Score (%) pada Data Siswa SMK")
        if smk_metrics_per_model:
            c_m1, c_m2, c_m3 = st.columns(3)
            for col_w, m_key in zip([c_m1, c_m2, c_m3], model_keys):
                met_m = smk_metrics_per_model[m_key]
                col_w.metric(
                    f"Akurasi {model_labels[m_key]} (SMK)",
                    f"{met_m['akurasi']:.2f}%",
                    f"Presisi {met_m['presisi_makro']:.1f}% | Recall {met_m['recall_makro']:.1f}% | F1 {met_m['f1_makro']:.1f}%",
                )

            df_smk_tbl = pd.DataFrame(smk_rows_table)
            st.dataframe(df_smk_tbl, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Tabel Metrik SMK (.CSV)",
                df_smk_tbl.to_csv(index=False).encode("utf-8"),
                file_name=f"Metrik_Evaluasi_SMK_{time.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="secondary",
            )
            if not hasil_smk_live:
                st.info(
                    "Metrik di atas dihitung dari **batch pengujian foto siswa SMK CSV terbaru** "
                    f"({len(batch_csv_rows)} siswa di `log_pengujian_presensi`). Untuk evaluasi 6 variasi kondisi lengkap "
                    "(`normal`, `redup`, `backlight`, `masker`, `oklusi_tangan`, `sudut_miring`) beserta uji McNemar, "
                    "lengkapi folder `data/smk_dataset/` lalu jalankan **Evaluasi Dataset Siswa SMK** di Tab 2."
                )
        else:
            st.warning("Belum ada data evaluasi siswa SMK. Jalankan **Uji Semua Foto CSV** (Modul 3) atau **Evaluasi Dataset Siswa SMK** (Tab 2).")

        # ------------------------------------------------------------
        # BAGIAN 2: KETAHANAN (ROBUSTNESS) PER KONDISI & OPEN-SET (%)
        # ------------------------------------------------------------
        st.markdown("#### 2. Analisis Ketahanan (Robustness) per Kondisi Visual, Oklusi & Impostor (%)")
        if ketahanan_score_map:
            ringkas_tahan = []
            for m_key in model_keys:
                row_t = {
                    "Model": model_labels[m_key],
                    "Skor Ketahanan Gabungan (%)": f"{ketahanan_score_map[m_key]:.2f}%",
                    "Rincian Ketahanan": ketahanan_detail_map.get(m_key, "-"),
                }
                if m_key in lfw_models:
                    row_t["Penolakan Impostor LFW (%)"] = f"{lfw_models[m_key].get('penolakan_tak_terlatih_persen', 0.0):.2f}%"
                    row_t["EER LFW"] = f"{lfw_models[m_key].get('eer', 0.0):.4f}"
                ringkas_tahan.append(row_t)
            st.dataframe(pd.DataFrame(ringkas_tahan), use_container_width=True, hide_index=True)

        if kondisi_rows_table:
            st.caption("Rincian tingkat keberhasilan (%) setiap model berdasarkan kondisi visual/oklusi pada pengujian siswa SMK:")
            st.dataframe(pd.DataFrame(kondisi_rows_table), use_container_width=True, hide_index=True)

        # ------------------------------------------------------------
        # BAGIAN 3: BIDANG PARETO, SKOR KOMPOSIT (%) & UJI MCNEMAR
        # ------------------------------------------------------------
        st.markdown("#### 3. Bidang Pareto & Penentuan Model Paling Optimal — Skor Komposit (%)")
        if komposit_res:
            st.caption(
                f"Sesuai Subbab 2.2.14 & Persamaan (2.10), model disaring pada **bidang Pareto** "
                f"($F1_{{\\text{{makro}}}}$ vs Waktu CPU ms), lalu diperingkat menggunakan skor komposit "
                f"$S = w \\times F1_{{\\text{{norm}}}} + (1 - w) \\times (1 - t_{{\\text{{norm}}}})$ dalam persen (0%–100%). "
                f"Basis perhitungan: **{sumber_waktu_komposit}**."
            )
            komp_rows = []
            pareto_chart_rows = []
            for m_key in model_keys:
                f1_p = pareto_f1_map.get(m_key, smk_metrics_per_model.get(m_key, {}).get("f1_makro", 0.0))
                t_p = pareto_waktu_map.get(m_key, smk_metrics_per_model.get(m_key, {}).get("waktu_ms", 0.0))
                st_p = pareto_status_map.get(m_key, "-")
                komp_rows.append({
                    "Model": model_labels[m_key],
                    "F1-Score SMK (%)": f"{smk_metrics_per_model.get(m_key, {}).get('f1_makro', 0.0):.2f}%",
                    "Waktu CPU (ms)": f"{t_p:.2f} ms",
                    "Status Bidang Pareto": st_p,
                    "Skor Komposit w=0,7 (Utama)": f"{komposit_res.get('w=0.7', {}).get('skor', {}).get(m_key, 0.0) * 100:.2f}%",
                    "Skor Komposit w=0,5 (Seimbang)": f"{komposit_res.get('w=0.5', {}).get('skor', {}).get(m_key, 0.0) * 100:.2f}%",
                    "Skor Komposit w=0,9 (Akurasi)": f"{komposit_res.get('w=0.9', {}).get('skor', {}).get(m_key, 0.0) * 100:.2f}%",
                    "Rekomendasi": "Paling Optimal" if m_key == best_optimal_key else "Pembanding",
                })
                pareto_chart_rows.append({
                    "Model": model_labels[m_key],
                    "Waktu CPU (ms)": round(float(t_p), 2),
                    "F1-Score Makro (%)": round(float(f1_p), 2),
                    "Kategori Pareto": "Pareto Optimal" if st_p == "Pareto Optimal" else "Terdominasi",
                })
            st.dataframe(pd.DataFrame(komp_rows), use_container_width=True, hide_index=True)

            # Grafik Bidang Pareto (F1-Score Makro % terhadap Waktu CPU ms)
            if pareto_chart_rows and any(r["Waktu CPU (ms)"] > 0 for r in pareto_chart_rows):
                st.caption("Pemetaan Bidang Pareto (kiri-atas = F1-Score lebih tinggi & waktu CPU lebih cepat):")
                df_pareto_plot = pd.DataFrame(pareto_chart_rows)
                st.vega_lite_chart(
                    df_pareto_plot,
                    {
                        "background": "#111827",
                        "height": 290,
                        "layer": [
                            {
                                "mark": {"type": "point", "filled": True, "size": 220},
                                "encoding": {
                                    "x": {
                                        "field": "Waktu CPU (ms)",
                                        "type": "quantitative",
                                        "scale": {"zero": False, "padding": 40},
                                        "axis": {"titleColor": "#cbd5e1", "labelColor": "#94a3b8", "gridColor": "#1f2937"},
                                    },
                                    "y": {
                                        "field": "F1-Score Makro (%)",
                                        "type": "quantitative",
                                        "scale": {"zero": False, "padding": 20},
                                        "axis": {"titleColor": "#cbd5e1", "labelColor": "#94a3b8", "gridColor": "#1f2937"},
                                    },
                                    "color": {
                                        "field": "Kategori Pareto",
                                        "type": "nominal",
                                        "scale": {"domain": ["Pareto Optimal", "Terdominasi"], "range": ["#10b981", "#f59e0b"]},
                                        "legend": {"titleColor": "#cbd5e1", "labelColor": "#f1f5f9"},
                                    },
                                    "tooltip": [
                                        {"field": "Model", "type": "nominal"},
                                        {"field": "F1-Score Makro (%)", "type": "quantitative"},
                                        {"field": "Waktu CPU (ms)", "type": "quantitative"},
                                        {"field": "Kategori Pareto", "type": "nominal"},
                                    ],
                                },
                            },
                            {
                                "mark": {"type": "text", "align": "left", "dx": 10, "dy": -6, "fontSize": 12, "fontWeight": "bold", "color": "#f8fafc"},
                                "encoding": {
                                    "x": {"field": "Waktu CPU (ms)", "type": "quantitative"},
                                    "y": {"field": "F1-Score Makro (%)", "type": "quantitative"},
                                    "text": {"field": "Model", "type": "nominal"},
                                },
                            },
                        ],
                    },
                    use_container_width=True,
                )

            if hasil_smk_live and hasil_smk_live.get("mcnemar"):
                st.caption("Ringkasan Uji Signifikansi Statistik McNemar (Persamaan 2.11, koreksi Bonferroni α' = 0,0167):")
                st.dataframe(pd.DataFrame(hasil_smk_live["mcnemar"]), use_container_width=True, hide_index=True)

        # ------------------------------------------------------------
        # BAGIAN 4: RIWAYAT PEMINDAIAN LANGSUNG & DETAIL BATCH CSV
        # ------------------------------------------------------------
        st.markdown("#### 4. Riwayat Pemindaian & Konsensus Siswa")
        if total_scan > 0:
            df_dikenali_live = df_komp[df_komp["Siswa Teridentifikasi"] != "Tidak Dikenali"]
            df_ditolak_live = df_komp[df_komp["Siswa Teridentifikasi"] == "Tidak Dikenali"]
            ins_ok = int((df_komp["InsightFace Status"] == "Dikenali").sum())
            ins_no = total_scan - ins_ok
            arc_ok = int((df_komp["ArcFace Status"] == "Dikenali").sum())
            arc_no = total_scan - arc_ok
            fn_ok = int((df_komp["FaceNet-512 Status"] == "Dikenali").sum())
            fn_no = total_scan - fn_ok

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Total Pemindaian (Konsensus)",
                f"{total_scan} Scan",
                f"{len(df_dikenali_live)} dikenali | {len(df_ditolak_live)} ditolak sistem",
            )
            m2.metric(
                "InsightFace",
                f"{ins_ok}/{total_scan} Dikenali ({(ins_ok / total_scan) * 100:.1f}%)",
                f"{ins_no} ditolak | {ins_ms:.0f} ms/scan",
            )
            m3.metric(
                "ArcFace",
                f"{arc_ok}/{total_scan} Dikenali ({(arc_ok / total_scan) * 100:.1f}%)",
                f"{arc_no} ditolak | {arc_ms:.0f} ms/scan",
            )
            m4.metric(
                "FaceNet-512",
                f"{fn_ok}/{total_scan} Dikenali ({(fn_ok / total_scan) * 100:.1f}%)",
                f"{fn_no} ditolak | {fn_ms:.0f} ms/scan",
            )

            df_komp_tampil = df_komp.copy()
            df_komp_tampil.insert(
                5,
                "Hasil Konsensus",
                df_komp_tampil["Siswa Teridentifikasi"].apply(
                    lambda nama: "Ditolak" if nama == "Tidak Dikenali" else "Dikenali"
                ),
            )
            st.caption(
                "Catatan: Kolom **Hasil Konsensus** adalah keputusan akhir sistem (lolos jika Primary Anchor lolos "
                "atau minimal 2/3 model sepakat). Karena itu jumlah `Ditolak` per model (misal InsightFace/ArcFace) "
                "dapat berbeda dari jumlah `Ditolak` sistem apabila 2 model lainnya tetap sepakat meloloskan siswa."
            )
            st.dataframe(df_komp_tampil, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Riwayat Pemindaian & Konsensus (.CSV)",
                df_komp_tampil.to_csv(index=False).encode("utf-8"),
                file_name=f"Riwayat_Pemindaian_Konsensus_{time.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="secondary",
            )
        else:
            st.info("Belum ada riwayat pemindaian langsung.")

        if batch_csv_rows:
            with st.expander(f"Lihat Rincian Batch Pengujian Siswa SMK CSV ({len(batch_csv_rows)} siswa — {batch_csv_tgl} {batch_csv_wkt})", expanded=False):
                df_batch_detail = pd.DataFrame([
                    {
                        "NISN Acuan": r["nisn_target"],
                        "Nama Siswa": r["nama_target"],
                        "Oklusi": r["status_oklusi"],
                        "Hasil Konsensus": r["hasil"],
                        "Konsensus": r["status_konsensus"],
                        "InsightFace": f"{r['detail_model'].get('InsightFace', {}).get('status', '-')} ({r['detail_model'].get('InsightFace', {}).get('jarak', 0.0):.4f})",
                        "ArcFace": f"{r['detail_model'].get('ArcFace', {}).get('status', '-')} ({r['detail_model'].get('ArcFace', {}).get('jarak', 0.0):.4f})",
                        "FaceNet-512": f"{r['detail_model'].get('Facenet512', {}).get('status', '-')} ({r['detail_model'].get('Facenet512', {}).get('jarak', 0.0):.4f})",
                    }
                    for r in batch_csv_rows
                ])
                st.dataframe(df_batch_detail, use_container_width=True, hide_index=True)

        # ------------------------------------------------------------
        # BAGIAN 5: RINGKASAN ANALISIS & TABEL KARAKTERISTIK ARSITEKTUR
        # ------------------------------------------------------------
        st.markdown("---")
        st.markdown("#### 5. Ringkasan Analisis Performa Ketiga Model")
        st.markdown("""
**1. Analisis Ketahanan Variasi Visual & Oklusi**
- **Kondisi Normal & Pencahayaan Adaptif (CLAHE + Gamma):** Prapemrosesan LAB-CLAHE (`clipLimit=2.2`, grid `8×8`) dan koreksi gamma adaptif (`0.72`) membantu ketiga model (**InsightFace**, **ArcFace**, **FaceNet-512**) menjaga konsistensi ekstraksi embedding 512-D pada kondisi normal, redup, maupun backlight.
- **Variasi Hijab, Kacamata & Pose:** Deteksi wajah bertingkat (**SCRFD → MTCNN → Haar Cascade**) diikuti *affine eye alignment* memfokuskan ekstraksi pada geometri inti mata–hidung, sehingga jarak kosinus InsightFace dan ArcFace tetap stabil.
- **Variasi Masker & Oklusi Tangan (Deteksi Anatomis YCrCb):** Modul `deteksi_oklusi_anatomis` mendeteksi **Masker** (rasio kulit wajah bawah `< 0,25`) dan **Oklusi Tangan** ($\\Delta Cr < 4{,}0$) secara otomatis, lalu mengaktifkan ambang adaptif ($\\tau_{\\text{oklusi}} = 0{,}55$).
- **Uji Impostor (Bukan Siswa / Open-Set):** Mekanisme *Single Identity Consensus Lock* (lolos jika `Primary Anchor` lolos ambang **atau** minimal `2/3` model sepakat) menolak wajah tak terdaftar dengan jarak kosinus tinggi untuk mencegah kecurangan presensi.

**2. Penetapan Model & Alasan Ilmiah**
- **Model Utama & Paling Optimal — InsightFace (Native ONNX / `Buffalo_L`):** Berjalan secara *native* di atas **ONNX Runtime (CPU)** dengan detektor SCRFD-10GF dan backbone **ResNet-50** (WebFace600K) berbasis *Additive Angular Margin Loss*. Memberikan keseimbangan terbaik pada bidang Pareto dan Skor Komposit ($w = 0{,}7$) antara akurasi/F1-Score, ketahanan terhadap variasi visual & oklusi, serta penolakan subjek tak terlatih.
- **Model Pembanding — ArcFace (Keras / DeepFace):** Menggunakan backbone **ResNet-34** (MS1MV2/CASIA-WebFace) berbasis *Additive Angular Margin Loss* ($m = 0{,}5$) pada ruang hipersfer 512-D ternormalisasi $L_2$. Berperan sebagai *fallback anchor* otomatis pada mesin konsensus dan verifikator pembanding.
- **Model Pembanding Ringan — FaceNet-512 (DeepFace):** Menggunakan arsitektur **Inception-ResNet-v1** (VGGFace2, input 160 × 160 piksel) berbasis *Triplet Loss* dengan embedding 512-D ternormalisasi $L_2$ dan skala **Cosine Distance** seragam. Unggul dalam kecepatan inferensi CPU pada titik Pareto, tetapi ketahanannya terhadap oklusi berat berada di bawah InsightFace.
        """)

        st.markdown("#### Tabel Perbandingan Karakteristik Arsitektur AI (Sesuai Tabel 2.2 & Tabel 3.6 Naskah)")

        # Memformat ringkasan metrik evaluasi siswa SMK (Akurasi, Presisi, Recall, F1) per model untuk tabel arsitektur
        def _fmt_smk_row(model_key):
            if model_key in smk_metrics_per_model:
                info = smk_metrics_per_model[model_key]
                return f"Akurasi {info['akurasi']:.2f}% | Presisi {info['presisi_makro']:.2f}% | Recall {info['recall_makro']:.2f}% | F1 {info['f1_makro']:.2f}%"
            return "Belum dijalankan"

        # Memformat ringkasan metrik evaluasi LFW (Akurasi, F1 Makro, Penolakan Asing, EER) per model untuk tabel arsitektur
        def _fmt_lfw(model_key):
            if model_key in lfw_models:
                info = lfw_models[model_key]
                return f"Akurasi {info.get('akurasi', 0):.2f}% | F1 Makro {info.get('f1_makro', 0):.2f}% | Tolak Asing {info.get('penolakan_tak_terlatih_persen', 0):.1f}% (EER {info.get('eer', 0):.3f})"
            return "Belum dijalankan"

        tabel_karakteristik = [
            {
                "Parameter": "Fungsi Kerugian Asal",
                "FaceNet-512": "Triplet Loss",
                "ArcFace (Keras)": "Additive Angular Margin Loss",
                "InsightFace (Native ONNX)": "Additive Angular Margin Loss",
            },
            {
                "Parameter": "Arsitektur Jaringan (Backbone)",
                "FaceNet-512": "Inception-ResNet-v1",
                "ArcFace (Keras)": "ResNet-34",
                "InsightFace (Native ONNX)": "ResNet-50 (Buffalo_L)",
            },
            {
                "Parameter": "Data Latih Utama",
                "FaceNet-512": "VGGFace2",
                "ArcFace (Keras)": "MS1MV2 / CASIA-WebFace",
                "InsightFace (Native ONNX)": "WebFace600K",
            },
            {
                "Parameter": "Ukuran Input Citra",
                "FaceNet-512": "160 × 160 piksel",
                "ArcFace (Keras)": "112 × 112 piksel",
                "InsightFace (Native ONNX)": "112 × 112 piksel",
            },
            {
                "Parameter": "Dimensi Embedding & Bobot CNN",
                "FaceNet-512": "512 dimensi (L2), frozen",
                "ArcFace (Keras)": "512 dimensi (L2), frozen",
                "InsightFace (Native ONNX)": "512 dimensi (L2), frozen",
            },
            {
                "Parameter": "Mesin Inferensi",
                "FaceNet-512": "Keras/TensorFlow (CPU)",
                "ArcFace (Keras)": "Keras/TensorFlow (CPU)",
                "InsightFace (Native ONNX)": "ONNX Runtime (CPU)",
            },
            {
                "Parameter": "Detektor Wajah",
                "FaceNet-512": "SCRFD (cadangan MTCNN & Haar)",
                "ArcFace (Keras)": "SCRFD (cadangan MTCNN & Haar)",
                "InsightFace (Native ONNX)": "SCRFD bawaan Buffalo_L",
            },
            {
                "Parameter": "Skema Evaluasi & Metrik Jarak",
                "FaceNet-512": "SVM (LFW) & Kosinus one-shot (SMK)",
                "ArcFace (Keras)": "SVM (LFW) & Kosinus one-shot (SMK)",
                "InsightFace (Native ONNX)": "SVM (LFW) & Kosinus one-shot (SMK)",
            },
            {
                "Parameter": "Ambang Normal (τ*) / Oklusi (τ_oklusi)",
                "FaceNet-512": f"{st.session_state['thresh_facenet']:.2f} / {st.session_state['thresh_oklusi']:.2f}",
                "ArcFace (Keras)": f"{st.session_state['thresh_arcface']:.2f} / {st.session_state['thresh_oklusi']:.2f}",
                "InsightFace (Native ONNX)": f"{st.session_state['thresh_insight']:.2f} / {st.session_state['thresh_oklusi']:.2f}",
            },
            {
                "Parameter": "Evaluasi Data Siswa SMK",
                "FaceNet-512": _fmt_smk_row("Facenet512"),
                "ArcFace (Keras)": _fmt_smk_row("ArcFace"),
                "InsightFace (Native ONNX)": _fmt_smk_row("InsightFace"),
            },
            {
                "Parameter": "Skor Ketahanan (Robustness)",
                "FaceNet-512": f"{ketahanan_score_map.get('Facenet512', 0.0):.2f}%" if ketahanan_score_map else "-",
                "ArcFace (Keras)": f"{ketahanan_score_map.get('ArcFace', 0.0):.2f}%" if ketahanan_score_map else "-",
                "InsightFace (Native ONNX)": f"{ketahanan_score_map.get('InsightFace', 0.0):.2f}%" if ketahanan_score_map else "-",
            },
            {
                "Parameter": "Status Bidang Pareto",
                "FaceNet-512": pareto_status_map.get("Facenet512", "-"),
                "ArcFace (Keras)": pareto_status_map.get("ArcFace", "-"),
                "InsightFace (Native ONNX)": pareto_status_map.get("InsightFace", "-"),
            },
            {
                "Parameter": "Hasil Evaluasi LFW (SVM 200 Subjek)",
                "FaceNet-512": _fmt_lfw("Facenet512"),
                "ArcFace (Keras)": _fmt_lfw("ArcFace"),
                "InsightFace (Native ONNX)": _fmt_lfw("InsightFace"),
            },
        ]
        st.dataframe(pd.DataFrame(tabel_karakteristik), use_container_width=True, hide_index=True)

        # ------------------------------------------------------------
        # BAGIAN 6: AUDIT KELENGKAPAN & VALIDITAS DATA PENGUJIAN
        # ------------------------------------------------------------
        with st.expander("Audit Kelengkapan & Validitas Data Pengujian", expanded=False):
            semua_siswa_audit = db.ambil_semua_siswa()
            siswa_vektor_kurang = [
                f"{s['nama_siswa']} (NISN {s['nisn']} — kurang: {', '.join([k for k in model_keys if k not in s['vektor_dict']])})"
                for s in semua_siswa_audit
                if any(k not in s["vektor_dict"] for k in model_keys)
            ]
            jml_kacamata = sum(1 for s in semua_siswa_audit if s.get("berkacamata") == 1)
            st.markdown(f"""
- **Siswa terdaftar di `siswa_referensi`:** `{len(semua_siswa_audit)}` siswa (`{jml_kacamata}` ditandai berkacamata).
- **Evaluasi Jalur 1 (LFW 200 Subjek):** `{'Tersedia' if data_lfw_live else 'Belum dijalankan'}` (`data/hasil_evaluasi_lfw.json`).
- **Evaluasi Jalur 2 (Dataset SMK 6 Kondisi):** `{'Tersedia' if hasil_smk_live else 'Belum tersedia — folder data/smk_dataset belum dibuat'}` (`data/hasil_evaluasi.json`).
- **Batch Pengujian Siswa SMK CSV Terbaru:** `{len(batch_csv_rows)} siswa` (`{batch_csv_tgl or '-'} {batch_csv_wkt or ''}`).
            """)
            if siswa_vektor_kurang:
                st.warning(
                    "Ditemukan siswa referensi dengan embedding model tidak lengkap (akan menghasilkan jarak `1.0000` / ditolak pada model terkait): "
                    + "; ".join(siswa_vektor_kurang)
                )
            else:
                st.success("Seluruh siswa di `siswa_referensi` memiliki embedding lengkap untuk ketiga model (InsightFace, ArcFace, FaceNet-512).")
# ============================================================
# 5. MODUL SIMULASI & DEMO UJI SATUAN (1 FOTO LFW & OKLUSI SISWA)
# Fungsi: Memungkinkan pengujian diagnostik/demo sidang pada 1 citra secara
# terpisah tanpa mengubah `log_kehadiran` maupun `log_komparasi_scan`:
# - Tab 1: Uji 1 citra uji LFW (terlatih vs asing) memakai model SVM tersimpan.
# - Tab 2: Unggah 1 foto kondisi sekolah untuk inspeksi deteksi oklusi & konsensus.
# ============================================================
elif menu == "Simulasi & Demo Uji Satuan":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Simulasi & Demo Sidang</div>
            <h1 class="page-title">Simulasi Uji Satuan: 1 Foto LFW & Inspeksi Oklusi</h1>
            <div class="page-desc">Menguji satu citra secara langsung tanpa mengubah log kehadiran — baik dari dataset LFW (100 terlatih vs 50 asing) maupun foto unggahan kondisi sekolah.</div>
        </div>
    """, unsafe_allow_html=True)

    base_dir_m5 = os.path.dirname(os.path.abspath(__file__))
    lfw_root_m5 = os.path.join(base_dir_m5, "data", "lfw_200")
    models_lfw_m5 = os.path.join(base_dir_m5, "data", "models_lfw")
    eval_lfw_m5 = os.path.join(base_dir_m5, "data", "hasil_evaluasi_lfw.json")

    tab_lfw_uji, tab_okl = st.tabs(["Demo 1 Foto Dataset Baseline LFW", "Simulasi Kondisi & Oklusi Siswa (Unggah Foto)"])
    # Tab 1: Demo uji 1 citra uji LFW (subjek terlatih vs asing) memakai model SVM tersimpan
    with tab_lfw_uji:
        sampel_lfw = daftar_sampel_uji_lfw(lfw_root_m5)
        if not sampel_lfw:
            st.info("Siapkan dataset LFW dulu di Modul 4 (`1. Unduh & Siapkan LFW`).")
        else:
            opsi_lbl = [f"[{s['kelompok']}] {s['subjek']} - {os.path.basename(s['path'])}" for s in sampel_lfw]
            idx = st.selectbox("Pilih Citra LFW:", range(len(sampel_lfw)), format_func=lambda i: opsi_lbl[i])
            item = sampel_lfw[idx]
            c_img, c_out = st.columns([1, 1.5])
            with c_img:
                st.image(item["path"], caption=f"Label Asli: {item['label_asli']}", width=220)
            with c_out:
                if st.button("Uji dengan SVM Terlatih", type="primary"):
                    semua_pkl_ada = all(
                        os.path.exists(os.path.join(models_lfw_m5, f"svm_lfw_{m}.pkl"))
                        for m in ["InsightFace", "ArcFace", "Facenet512"]
                    )
                    if not semua_pkl_ada:
                        st.warning("Latih ketiga model SVM dulu di Modul 4 (`2. Latih SVM & Uji LFW`).")
                    else:
                        out = uji_satu_citra_lfw(
                            item["path"],
                            app_insight,
                            model_dir=models_lfw_m5,
                            eval_json_path=eval_lfw_m5,
                        )
                        if "hasil" in out:
                            st.write(f"**Detektor:** {out['detektor']} ({out['t_deteksi_ms']} ms)")
                            st.dataframe(pd.DataFrame.from_dict(out["hasil"], orient="index").reset_index().rename(columns={"index": "Model"}), use_container_width=True, hide_index=True)
                        else:
                            st.error(out.get("status", "Gagal deteksi."))

    # Tab 2: Simulasi inspeksi deteksi oklusi & konsensus dari 1 foto unggahan tanpa mencatat presensi
    with tab_okl:
        f_uji = st.file_uploader("Unggah foto uji kondisi sekolah (.jpg/.png):", type=["jpg", "jpeg", "png"])
        if f_uji is not None:
            face_crop, img_pil, det_name, is_oklusi, status_oklusi, detail_oklusi, vektor, durasi = proses_ekstraksi_citra(f_uji, is_mirror=False)
            if face_crop is None:
                st.error("Wajah gagal terdeteksi.")
            else:
                c1, c2 = st.columns([1, 1.4])
                with c1:
                    st.image(img_pil, caption=f"Detektor: {det_name} ({durasi['Deteksi']} ms)", width=240)
                    st.write(f"**Status Oklusi:** {status_oklusi}")
                    st.json(detail_oklusi)
                with c2:
                    daftar_siswa = db.ambil_semua_siswa()
                    if daftar_siswa:
                        tau_okl = st.session_state["thresh_oklusi"]
                        ambang = {
                            "InsightFace": tau_okl if is_oklusi else st.session_state["thresh_insight"],
                            "ArcFace": tau_okl if is_oklusi else st.session_state["thresh_arcface"],
                            "Facenet512": tau_okl if is_oklusi else st.session_state["thresh_facenet"],
                        }
                        kandidat, lolos, hasil_komp, konsensus, _ = evaluasi_konsensus(
                            daftar_siswa, vektor, ambang, primary_anchor=st.session_state["primary_anchor"]
                        )
                        st.write(f"**Kandidat:** {kandidat['nama_siswa'] if kandidat else '-'} | **Hasil:** {'Dikenali' if lolos else 'Ditolak'} ({konsensus})")
                        st.dataframe(pd.DataFrame.from_dict(hasil_komp, orient="index"), use_container_width=True)
                    else:
                        st.info("Belum ada siswa terdaftar di database.")

# ============================================================
# 6. MODUL PENGATURAN SISTEM
# Fungsi: Mengatur model Primary Anchor serta nilai ambang batas Cosine Distance
# normal (InsightFace, ArcFace, FaceNet-512) dan ambang oklusi adaptif pada
# sesi Streamlit aktif, beserta tombol reset ke nilai rekomendasi default.
# ============================================================
elif menu == "Pengaturan Sistem":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Konfigurasi Sistem</div>
            <h1 class="page-title">Pengaturan Ambang Batas (Cosine 0.0 - 1.0) & Primary Anchor</h1>
            <div class="page-desc">Seluruh model memakai skala Cosine Distance yang seragam (0.00 - 1.00).</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.session_state["primary_anchor"] = st.selectbox(
        "Model Penentu Utama (Primary Anchor Consensus Lock):",
        ["InsightFace", "ArcFace", "Facenet512"],
        index=["InsightFace", "ArcFace", "Facenet512"].index(st.session_state["primary_anchor"]),
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.session_state["thresh_insight"] = st.slider("τ* InsightFace", 0.0, 1.0, float(st.session_state["thresh_insight"]), 0.01)
    with c2:
        st.session_state["thresh_arcface"] = st.slider("τ* ArcFace", 0.0, 1.0, float(st.session_state["thresh_arcface"]), 0.01)
    with c3:
        st.session_state["thresh_facenet"] = st.slider("τ* FaceNet-512", 0.0, 1.0, float(st.session_state["thresh_facenet"]), 0.01)
    with c4:
        st.session_state["thresh_oklusi"] = st.slider("τ_oklusi (Adaptif)", 0.0, 1.0, float(st.session_state["thresh_oklusi"]), 0.01)

    if st.button("Reset Nilai Default", type="secondary"):
        st.session_state["primary_anchor"] = "InsightFace"
        st.session_state["thresh_insight"] = 0.50
        st.session_state["thresh_arcface"] = 0.50
        st.session_state["thresh_facenet"] = 0.45
        st.session_state["thresh_oklusi"] = 0.55
        st.success("Ambang batas dikembalikan ke nilai awal.")
        time.sleep(0.5)
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)