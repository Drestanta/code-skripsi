import json
import os
import time
import numpy as np
import pandas as pd
import streamlit as st

import database.db_manager as db
from core.consensus_engine import evaluasi_konsensus
from core.embedding_extractor import (
    ekstrak_deepface_model,
    ekstrak_insightface,
    inisialisasi_insightface,
)
from core.evaluator import jalankan_evaluasi_lfw
from core.occlusion_detector import deteksi_oklusi_anatomis
from core.preprocessor import (
    deteksi_dan_selaraskan_wajah,
    perbaiki_iluminasi_adaptif,
    perbaiki_orientasi_dan_resize,
)

st.set_page_config(
    page_title="Sistem Presensi Biometrik Wajah - SMK PGRI Sukoharjo",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Muat CSS eksternal jika tersedia
css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "css", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f_css:
        st.markdown(f"<style>{f_css.read()}</style>", unsafe_allow_html=True)

db.init_db()


@st.cache_resource
def get_insightface_app():
    return inisialisasi_insightface()


app_insight = get_insightface_app()

# State default sesuai hasil kalibrasi / pengaturan
st.session_state.setdefault("primary_anchor", "InsightFace")
st.session_state.setdefault("thresh_insight", 0.50)
st.session_state.setdefault("thresh_arcface", 0.50)
st.session_state.setdefault("thresh_facenet", 0.45)
st.session_state.setdefault("thresh_oklusi", 0.55)
st.session_state.setdefault("menu", "Pemindaian Presensi Langsung")


def _proses_ekstraksi_lengkap(uploaded_file, is_mirror=False):
    img_bgr, img_pil = perbaiki_orientasi_dan_resize(uploaded_file, is_mirror=is_mirror)
    img_norm = perbaiki_iluminasi_adaptif(img_bgr)
    face_crop, bbox, det_name, t_det, valid = deteksi_dan_selaraskan_wajah(img_norm, app_insight)
    if not valid or face_crop is None:
        return None, img_pil, "Gagal Deteksi", False, "Gagal", {}, {}, {}

    is_oklusi, status_oklusi, detail_oklusi = deteksi_oklusi_anatomis(face_crop)

    emb_ins, t_ins = ekstrak_insightface(app_insight, face_crop, img_norm)
    emb_arc, t_arc = ekstrak_deepface_model(face_crop, "ArcFace")
    emb_fn, t_fn = ekstrak_deepface_model(face_crop, "Facenet512")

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


# ============================================================
# SIDEBAR NAVIGASI 6 MODUL (SESUAI TABEL 3.2 BAB III)
# ============================================================
with st.sidebar:
    st.subheader("SMK PGRI Sukoharjo")
    st.caption("Evaluasi & Purwarupa Presensi Wajah")

    daftar_menu = [
        "Pemindaian Presensi Langsung",
        "Pendaftaran Siswa (One-Shot)",
        "Data Siswa & Log Kehadiran",
        "Evaluasi & Rekomendasi Model",
        "Pengujian Kondisi & Oklusi",
        "Pengaturan Ambang Batas",
    ]
    for m in daftar_menu:
        is_active = st.session_state["menu"] == m
        if st.button(m, key=f"nav_{m}", use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state["menu"] = m
            st.rerun()

    st.divider()
    st.caption(f"Primary Anchor: **{st.session_state['primary_anchor']}**")
    st.caption(f"Ambang Normal (I/A/F): {st.session_state['thresh_insight']:.2f} / {st.session_state['thresh_arcface']:.2f} / {st.session_state['thresh_facenet']:.2f}")
    st.caption(f"Ambang Oklusi: {st.session_state['thresh_oklusi']:.2f}")

menu = st.session_state["menu"]

# ============================================================
# MODUL 1: PEMINDAIAN PRESENSI LANGSUNG (DIRECT CAMERA CAPTURE ONLY)
# ============================================================
if menu == "Pemindaian Presensi Langsung":
    st.title("Pemindaian Presensi Langsung")
    st.caption("Menggunakan akuisisi kamera langsung (direct camera capture) tanpa opsi unggah berkas foto.")

    col_cam, col_res = st.columns([1.1, 1], gap="large")
    with col_cam:
        foto_cam = st.camera_input("Arahkan wajah ke kamera untuk presensi:")

    with col_res:
        if foto_cam is not None:
            daftar_siswa = db.ambil_semua_siswa()
            if not daftar_siswa:
                st.warning("Basis data siswa masih kosong. Silakan daftarkan siswa terlebih dahulu pada Modul 2.")
            else:
                with st.spinner("Mengekstrak fitur 512-D & menjalankan Single Identity Consensus Lock..."):
                    face_crop, _, det_name, is_oklusi, status_oklusi, detail_oklusi, vektor, durasi = _proses_ekstraksi_lengkap(
                        foto_cam, is_mirror=True
                    )
                if face_crop is None:
                    st.error("Wajah tidak terdeteksi. Pastikan pencahayaan cukup dan posisi wajah menghadap kamera.")
                else:
                    tau_aktif = st.session_state["thresh_oklusi"]
                    ambang = {
                        "InsightFace": tau_aktif if is_oklusi else st.session_state["thresh_insight"],
                        "ArcFace": tau_aktif if is_oklusi else st.session_state["thresh_arcface"],
                        "Facenet512": tau_aktif if is_oklusi else st.session_state["thresh_facenet"],
                    }

                    anchor = st.session_state["primary_anchor"]
                    kandidat, lolos, hasil_komp, konsensus, t_match = evaluasi_konsensus(
                        daftar_siswa, vektor, ambang, primary_anchor=anchor
                    )

                    tgl_str = time.strftime("%Y-%m-%d")
                    jam_str = time.strftime("%H:%M:%S")

                    if lolos is not None:
                        skor_anchor = hasil_komp[anchor]["jarak"]
                        sukses, pesan = db.catat_presensi(
                            id_siswa=lolos["id_siswa"],
                            nama_siswa=lolos["nama_siswa"],
                            model=anchor,
                            skor_jarak=skor_anchor,
                            status_oklusi=status_oklusi,
                            status_konsensus=konsensus,
                        )
                        if sukses:
                            st.success(f"**Hadir Terverifikasi:** {lolos['nama_siswa']} ({lolos['kelas']}) | Status: {status_oklusi} | Konsensus: {konsensus}")
                        else:
                            st.info(pesan)
                    else:
                        st.error("Wajah Tidak Dikenali (ditolak oleh ambang batas open-set).")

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

                    st.caption(f"Detektor: {det_name} ({durasi['Deteksi']} ms) | Rasio kulit bawah: {detail_oklusi['rasio_kulit_bawah']} | ΔCr bibir: {detail_oklusi['delta_cr']}")
                    df_det = pd.DataFrame([
                        {
                            "Model": m,
                            "Jarak Kosinus": round(hasil_komp[m]["jarak"], 4),
                            "Ambang (τ)": round(hasil_komp[m]["threshold"], 2),
                            "Status": hasil_komp[m]["status"],
                            "Ekstraksi (ms)": durasi[m],
                        }
                        for m in ["InsightFace", "ArcFace", "Facenet512"] if m in hasil_komp
                    ])
                    st.dataframe(df_det, use_container_width=True, hide_index=True)

# ============================================================
# MODUL 2: PENDAFTARAN SISWA BARU (ONE-SHOT ENROLLMENT)
# ============================================================
elif menu == "Pendaftaran Siswa (One-Shot)":
    st.title("Pendaftaran Siswa Baru (One-Shot)")
    col1, col2 = st.columns([1.1, 1], gap="large")
    with col1:
        nisn = st.text_input("Kode Subjek / NISN:", placeholder="Contoh: Siswa-01 atau 0071234567")
        nama = st.text_input("Nama Lengkap Siswa:")
        kelas = st.selectbox("Kelas:", ["X RPL", "XI RPL", "XII RPL", "X TKJ", "XI TKJ", "XII TKJ", "XI BD", "XII BD"])
        berkacamata = st.checkbox("Siswa mengenakan kacamata sehari-hari")
        metode = st.radio("Sumber Foto Referensi:", ["Kamera Langsung", "Unggah Foto Referensi"], horizontal=True)
        foto_daftar = st.camera_input("Ambil foto frontal normal:") if metode == "Kamera Langsung" else st.file_uploader("Pilih foto frontal (.jpg/.png):", type=["jpg", "jpeg", "png"])
        simpan_btn = st.button("Simpan ke Basis Data", type="primary")

    with col2:
        st.info("Pastikan foto pendaftaran menghadap lurus ke depan (frontal), pencahayaan cukup, serta tanpa masker dan tanpa penutup tangan.")
        if simpan_btn:
            if not nisn or not nama or foto_daftar is None:
                st.warning("Lengkapi Kode/NISN, Nama, dan Foto wajah terlebih dahulu.")
            else:
                face_crop, img_pil, det_name, _, _, _, vektor, _ = _proses_ekstraksi_lengkap(
                    foto_daftar, is_mirror=(metode == "Kamera Langsung")
                )
                if face_crop is None:
                    st.error("Wajah gagal dideteksi pada foto pendaftaran.")
                else:
                    st.image(img_pil, caption=f"Referensi: {nama}", width=220)
                    sukses, pesan = db.simpan_siswa_multi_model(
                        nisn=nisn,
                        nama_siswa=nama,
                        kelas=kelas,
                        vektor_dict=vektor,
                        berkacamata=1 if berkacamata else 0,
                        foto_bytes=foto_daftar.getvalue(),
                    )
                    if sukses:
                        st.success(pesan)
                    else:
                        st.error(pesan)

# ============================================================
# MODUL 3: DATA SISWA & LOG KEHADIRAN
# ============================================================
elif menu == "Data Siswa & Log Kehadiran":
    st.title("Data Siswa Terdaftar & Log Kehadiran")
    tab_log, tab_siswa = st.tabs(["Log Kehadiran Harian", "Daftar Siswa Terdaftar"])

    with tab_log:
        df_log = db.ambil_log_presensi_df()
        if len(df_log) > 0:
            st.dataframe(df_log, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Log Presensi (.CSV)",
                df_log.to_csv(index=False).encode("utf-8"),
                file_name=f"Presensi_SMK_{time.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.info("Belum ada catatan presensi harian.")

    with tab_siswa:
        daftar_siswa = db.ambil_semua_siswa()
        if daftar_siswa:
            df_s = pd.DataFrame([
                {
                    "ID": s["id_siswa"],
                    "Kode/NISN": s["nisn"],
                    "Nama": s["nama_siswa"],
                    "Kelas": s["kelas"],
                    "Kacamata": "Ya" if s["berkacamata"] == 1 else "Tidak",
                }
                for s in daftar_siswa
            ])
            st.dataframe(df_s, use_container_width=True, hide_index=True)
            pilih = st.selectbox("Pilih siswa:", [f"{s['id_siswa']} - {s['nama_siswa']}" for s in daftar_siswa])
            id_hapus = int(pilih.split(" - ")[0])
            if st.button("Hapus Siswa Terpilih", type="secondary"):
                db.hapus_siswa(id_hapus)
                st.success("Data siswa berhasil dihapus.")
                st.rerun()
        else:
            st.info("Belum ada siswa terdaftar.")

# ============================================================
# MODUL 4: EVALUASI & REKOMENDASI MODEL (DATA RIIL, TANPA DUMMY)
# ============================================================
elif menu == "Evaluasi & Rekomendasi Model":
    st.title("Evaluasi Dua Jalur & Rekomendasi Model Optimal")
    st.caption("Menampilkan hasil empiris aktual dari berkas evaluasi (data/hasil_evaluasi.json) serta jalur LFW SVM.")

    eval_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hasil_evaluasi.json")

    tab_lfw, tab_smk, tab_live_scan = st.tabs([
        "Jalur 1: Dataset Sekunder LFW (SVM)",
        "Jalur 2: Dataset Siswa SMK & Rekomendasi",
        "Riwayat Pemindaian Aplikasi",
    ])

    with tab_lfw:
        lfw_dir = st.text_input("Direktori Dataset LFW terpartisi:", value="data/lfw_200")
        if st.button("Jalankan Evaluasi LFW (SVM)", type="primary"):
            with st.spinner("Mengekstrak fitur LFW, melatih SVM, dan menguji 50 subjek tak terlatih..."):
                res_lfw = jalankan_evaluasi_lfw(lfw_dir, app_insight)
            if "model" in res_lfw:
                st.success(f"Model Terbaik pada Baseline LFW: **{res_lfw['model_terbaik_lfw']}**")
                df_lfw = pd.DataFrame.from_dict(res_lfw["model"], orient="index").reset_index().rename(columns={"index": "Model"})
                st.dataframe(df_lfw, use_container_width=True, hide_index=True)
            else:
                st.warning(res_lfw.get("status", "Gagal memuat data LFW."))

    with tab_smk:
        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f_eval:
                hasil_smk = json.load(f_eval)
            st.success(f"Rekomendasi Model Optimal (w=0,7): **{hasil_smk.get('rekomendasi_optimal', '-')}**")
            if "agregat" in hasil_smk:
                st.subheader("Perbandingan Agregat Subset Uji Akhir (180 Citra)")
                st.dataframe(pd.DataFrame(hasil_smk["agregat"]), use_container_width=True, hide_index=True)
            if "per_kondisi" in hasil_smk:
                st.subheader("Analisis per Variasi Visual, Oklusi, dan Kacamata")
                st.dataframe(pd.DataFrame(hasil_smk["per_kondisi"]), use_container_width=True, hide_index=True)
            if "mcnemar" in hasil_smk:
                st.subheader("Uji Signifikansi Statistik McNemar (Koreksi Bonferroni α' = 0,0167)")
                st.dataframe(pd.DataFrame(hasil_smk["mcnemar"]), use_container_width=True, hide_index=True)
        else:
            st.info("Berkas `data/hasil_evaluasi.json` belum tersedia. Jalankan skrip evaluasi dataset siswa SMK Anda terlebih dahulu untuk menampilkan metrik riil di sini.")

    with tab_live_scan:
        df_komp = db.ambil_log_komparasi_df()
        if len(df_komp) > 0:
            st.dataframe(df_komp, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada riwayat pemindaian langsung.")

# ============================================================
# MODUL 5: PENGUJIAN KONDISI & OKLUSI (INSPEKSI DIAGNOSTIK)
# ============================================================
elif menu == "Pengujian Kondisi & Oklusi":
    st.title("Inspeksi Diagnostik Prapemrosesan & Oklusi")
    st.caption("Uji satu citra untuk melihat hasil deteksi wajah, nilai YCrCb oklusi masker/tangan, dan skor jarak ketiga model.")

    file_uji = st.file_uploader("Unggah citra uji (.jpg/.png):", type=["jpg", "jpeg", "png"])
    if file_uji is not None:
        face_crop, img_pil, det_name, is_oklusi, status_oklusi, detail_oklusi, vektor, durasi = _proses_ekstraksi_lengkap(
            file_uji, is_mirror=False
        )
        if face_crop is None:
            st.error("Wajah gagal terdeteksi.")
        else:
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.image(img_pil, caption=f"Detektor: {det_name} ({durasi['Deteksi']} ms)", width=260)
                st.write(f"**Status Oklusi:** {status_oklusi}")
                st.json(detail_oklusi)
            with c2:
                daftar_siswa = db.ambil_semua_siswa()
                if daftar_siswa:
                    tau_aktif = st.session_state["thresh_oklusi"]
                    ambang = {
                        "InsightFace": tau_aktif if is_oklusi else st.session_state["thresh_insight"],
                        "ArcFace": tau_aktif if is_oklusi else st.session_state["thresh_arcface"],
                        "Facenet512": tau_aktif if is_oklusi else st.session_state["thresh_facenet"],
                    }
                    kandidat, lolos, hasil_komp, konsensus, _ = evaluasi_konsensus(
                        daftar_siswa, vektor, ambang, primary_anchor=st.session_state["primary_anchor"]
                    )
                    st.write(f"**Kandidat Terdekat:** {kandidat['nama_siswa'] if kandidat else '-'} | **Hasil:** {'Dikenali' if lolos else 'Ditolak'} ({konsensus})")
                    st.dataframe(pd.DataFrame.from_dict(hasil_komp, orient="index"), use_container_width=True)
                else:
                    st.info("Daftarkan minimal 1 siswa di Modul 2 untuk melihat skor pencocokan.")

# ============================================================
# MODUL 6: PENGATURAN AMBANG BATAS
# ============================================================
elif menu == "Pengaturan Ambang Batas":
    st.title("Pengaturan Ambang Batas & Primary Anchor")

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

    if st.button("Reset Nilai Default"):
        st.session_state["primary_anchor"] = "InsightFace"
        st.session_state["thresh_insight"] = 0.50
        st.session_state["thresh_arcface"] = 0.50
        st.session_state["thresh_facenet"] = 0.45
        st.session_state["thresh_oklusi"] = 0.55
        st.success("Ambang batas dikembalikan ke nilai awal.")