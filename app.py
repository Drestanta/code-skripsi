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
from core.evaluator import (
    daftar_sampel_uji_lfw,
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

db.init_db()


@st.cache_resource
def muat_model_insightface():
    return inisialisasi_insightface()


app_insight = muat_model_insightface()

# State Default Sesuai Standar Cosine 512-D (Skripsi)
st.session_state.setdefault("primary_anchor", "InsightFace")
st.session_state.setdefault("thresh_insight", 0.50)
st.session_state.setdefault("thresh_arcface", 0.50)
st.session_state.setdefault("thresh_facenet", 0.45)
st.session_state.setdefault("thresh_oklusi", 0.55)
st.session_state.setdefault("menu", "Presensi Siswa")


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
    if emb_ins is None:
        emb_ins = emb_arc
        t_ins = t_arc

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


def jalankan_uji_dataset_csv():
    dataset_siswa = db.ambil_siswa_dataset_uji()
    daftar_referensi = [siswa for siswa in dataset_siswa if siswa["terdaftar"]]
    batch_id = uuid.uuid4().hex
    hasil_pengujian = []

    for siswa in dataset_siswa:
        with open(siswa["foto_file"], "rb") as foto:
            face_crop, _, _, is_oklusi, status_oklusi, _, vektor, _ = proses_ekstraksi_citra(foto)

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

        hasil_pengujian.append(
            {
                "nisn_target": siswa["nisn"],
                "nama_target": siswa["nama_siswa"],
                "nisn_teridentifikasi": kandidat["nisn"] if kandidat else None,
                "nama_teridentifikasi": kandidat["nama_siswa"] if kandidat else None,
                "hasil": hasil,
                "status_oklusi": status_oklusi,
                "model_digunakan": model_penentu,
                "skor_jarak": detail_model.get(model_penentu, {}).get("jarak"),
                "status_konsensus": konsensus,
                "detail_model": detail_model,
            }
        )

    db.simpan_log_pengujian_csv(batch_id, hasil_pengujian)
    return batch_id, hasil_pengujian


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
        "Pengujian Kondisi & LFW",
        "Pengaturan Sistem",
    ]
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
                        sukses, pesan = db.catat_presensi(
                            id_siswa=lolos["id_siswa"],
                            nama_siswa=lolos["nama_siswa"],
                            model=anchor,
                            skor_jarak=hasil_komp[anchor]["jarak"],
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
        kelas = st.selectbox("Tingkat Kelas:", ["X RPL", "XI RPL", "XII RPL", "X TKJ", "XI TKJ", "XII TKJ", "XI BD", "XII BD"])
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
                    st.success(pesan) if sukses else st.error(pesan)

# ============================================================
# 3. MODUL DATA SISWA & LOG KEHADIRAN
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

            if st.button("Uji Semua Foto CSV", type="primary"):
                with st.spinner("Mengekstrak wajah dan mencocokkan foto CSV dengan database..."):
                    batch_id, hasil_pengujian = jalankan_uji_dataset_csv()
                st.session_state["ringkasan_uji_dataset_csv"] = {
                    "batch_id": batch_id,
                    "dikenali": sum(h["hasil"] == "Dikenali" for h in hasil_pengujian),
                    "salah_identitas": sum(h["hasil"] == "Salah Identitas" for h in hasil_pengujian),
                    "ditolak": sum(h["hasil"] == "Ditolak" for h in hasil_pengujian),
                    "belum_terdaftar": sum(h["hasil"] == "NISN Belum Terdaftar" for h in hasil_pengujian),
                    "wajah_tidak_terdeteksi": sum(h["hasil"] == "Wajah Tidak Terdeteksi" for h in hasil_pengujian),
                }
                st.rerun()

            ringkasan = st.session_state.get("ringkasan_uji_dataset_csv")
            if ringkasan:
                st.success(
                    f"Batch {ringkasan['batch_id']}: {ringkasan['dikenali']} dikenali benar, "
                    f"{ringkasan['salah_identitas']} salah identitas, {ringkasan['ditolak']} ditolak, "
                    f"{ringkasan['belum_terdaftar']} belum terdaftar, "
                    f"{ringkasan['wajah_tidak_terdeteksi']} wajah tidak terdeteksi."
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
        "Riwayat Pemindaian Langsung",
    ])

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

    with tab_smk:
        smk_dir = st.text_input("Direktori Dataset Siswa SMK:", value="data/smk_dataset")
        if st.button("Jalankan Evaluasi Dataset Siswa SMK", type="primary"):
            with st.spinner("Mengevaluasi 30 siswa SMK (EER, kondisi/oklusi, waktu CPU, McNemar, Skor S)..."):
                res_smk = jalankan_evaluasi_smk(smk_dir, app_insight, output_json_path=eval_smk_path)
            if "rekomendasi_optimal" in res_smk:
                st.success(f"Rekomendasi Model Optimal: {res_smk['rekomendasi_optimal']}")
            else:
                st.warning(res_smk.get("status", "Gagal memuat data SMK."))

        if os.path.exists(eval_smk_path):
            with open(eval_smk_path, "r", encoding="utf-8") as fs:
                hasil_smk = json.load(fs)
            st.success(f"Rekomendasi Model Optimal (w=0,7): **{hasil_smk.get('rekomendasi_optimal', '-')}**")
            if "agregat" in hasil_smk:
                st.subheader("Hasil Agregat Subset Uji Akhir (180 Citra)")
                st.dataframe(pd.DataFrame(hasil_smk["agregat"]), use_container_width=True, hide_index=True)
            if "per_kondisi" in hasil_smk:
                st.subheader("Analisis per Kondisi Visual, Oklusi, & Kacamata")
                st.dataframe(pd.DataFrame(hasil_smk["per_kondisi"]), use_container_width=True, hide_index=True)
            if "mcnemar" in hasil_smk:
                st.subheader("Uji Statistik McNemar (Koreksi Bonferroni α' = 0,0167)")
                st.dataframe(pd.DataFrame(hasil_smk["mcnemar"]), use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada hasil evaluasi SMK (`data/hasil_evaluasi.json`).")

    with tab_live:
        df_komp = db.ambil_log_komparasi_df()
        st.dataframe(df_komp, use_container_width=True, hide_index=True) if len(df_komp) > 0 else st.info("Belum ada riwayat pemindaian.")

# ============================================================
# 5. MODUL PENGUJIAN KONDISI & DATASET BASELINE LFW
# ============================================================
elif menu == "Pengujian Kondisi & LFW":
    st.markdown("""
        <div class="page-header-box">
            <div class="page-category">Pengujian Diagnostik</div>
            <h1 class="page-title">Pengujian Satuan: Dataset Baseline LFW & Oklusi</h1>
            <div class="page-desc">Menguji citra dari dataset LFW (100 terlatih vs 50 tak terlatih) atau inspeksi deteksi oklusi pada foto uji siswa.</div>
        </div>
    """, unsafe_allow_html=True)

    tab_lfw_uji, tab_okl = st.tabs(["Uji Satuan Dataset Baseline LFW", "Inspeksi Kondisi & Oklusi Siswa"])
    with tab_lfw_uji:
        sampel_lfw = daftar_sampel_uji_lfw("data/lfw_200")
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
                    if not os.path.exists("data/models_lfw/svm_lfw_InsightFace.pkl"):
                        st.warning("Latih SVM dulu di Modul 4 (`2. Latih SVM & Uji LFW`).")
                    else:
                        out = uji_satu_citra_lfw(item["path"], app_insight)
                        if "hasil" in out:
                            st.write(f"**Detektor:** {out['detektor']} ({out['t_deteksi_ms']} ms)")
                            st.dataframe(pd.DataFrame.from_dict(out["hasil"], orient="index").reset_index().rename(columns={"index": "Model"}), use_container_width=True, hide_index=True)
                        else:
                            st.error(out.get("status", "Gagal deteksi."))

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