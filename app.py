import json
import os
import time
import uuid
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


def _jalankan_uji_dataset_csv():
    dataset_siswa = db.ambil_siswa_dataset_uji()
    daftar_referensi = [siswa for siswa in dataset_siswa if siswa["terdaftar"]]
    batch_id = uuid.uuid4().hex
    hasil_pengujian = []

    for siswa in dataset_siswa:
        with open(siswa["foto_file"], "rb") as foto:
            face_crop, _, _, is_oklusi, status_oklusi, _, vektor, _ = _proses_ekstraksi_lengkap(foto)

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
        if model_penentu not in vektor or vektor[model_penentu] is None:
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
            dataset_siswa = db.ambil_siswa_dataset_uji()
            daftar_siswa = [siswa for siswa in dataset_siswa if siswa["terdaftar"]]
            if not daftar_siswa:
                st.warning("Belum ada siswa pada CSV uji yang memiliki embedding wajah di basis data.")
            else:
                belum_terdaftar = len(dataset_siswa) - len(daftar_siswa)
                if belum_terdaftar:
                    st.warning(
                        f"{belum_terdaftar} dari {len(dataset_siswa)} NISN pada CSV belum memiliki embedding wajah; "
                        "siswa tersebut belum dapat dikenali."
                    )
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
    tab_log, tab_log_uji, tab_siswa = st.tabs([
        "Log Kehadiran Harian",
        "Log Pengujian Dataset",
        "Daftar Siswa CSV Uji",
    ])

    ringkasan_uji = st.session_state.get("ringkasan_uji_dataset_csv")
    if ringkasan_uji:
        st.success(
            f"Pengujian {ringkasan_uji['batch_id']}: {ringkasan_uji['dikenali']} dikenali benar, "
            f"{ringkasan_uji['salah_identitas']} salah identitas, "
            f"{ringkasan_uji['ditolak']} ditolak, "
            f"{ringkasan_uji['wajah_tidak_terdeteksi']} wajah tidak terdeteksi."
        )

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

    with tab_log_uji:
        df_log_uji = db.ambil_log_pengujian_csv_df()
        if len(df_log_uji) > 0:
            st.dataframe(df_log_uji, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Hasil Pengujian CSV (.CSV)",
                df_log_uji.to_csv(index=False).encode("utf-8"),
                file_name=f"Hasil_Uji_Siswa_{time.strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )
        else:
            st.info("Belum ada hasil pengujian dataset CSV.")

    with tab_siswa:
        dataset_siswa = db.ambil_siswa_dataset_uji()
        if dataset_siswa:
            df_s = pd.DataFrame([
                {
                    "NISN": s["nisn"],
                    "Nama": s["nama_siswa"],
                    "Kelas": s["kelas"],
                    "Status Wajah": "Embedding tersedia" if s["terdaftar"] else "Belum didaftarkan",
                }
                for s in dataset_siswa
            ])
            st.dataframe(df_s, use_container_width=True, hide_index=True)
            siswa_terdaftar = {s["nisn"]: s for s in dataset_siswa if s["terdaftar"]}
            st.caption(
                f"{len(siswa_terdaftar)} dari {len(dataset_siswa)} siswa pada CSV memiliki embedding wajah di basis data."
            )
            if st.button("Uji Semua Foto CSV dan Simpan Hasil", type="primary"):
                with st.spinner("Mengekstrak wajah dan menjalankan konsensus untuk seluruh foto CSV..."):
                    batch_id, hasil_pengujian = _jalankan_uji_dataset_csv()
                st.session_state["ringkasan_uji_dataset_csv"] = {
                    "batch_id": batch_id,
                    "dikenali": sum(h["hasil"] == "Dikenali" for h in hasil_pengujian),
                    "salah_identitas": sum(h["hasil"] == "Salah Identitas" for h in hasil_pengujian),
                    "ditolak": sum(h["hasil"] == "Ditolak" for h in hasil_pengujian),
                    "wajah_tidak_terdeteksi": sum(h["hasil"] == "Wajah Tidak Terdeteksi" for h in hasil_pengujian),
                }
                st.rerun()
            if siswa_terdaftar:
                nisn_hapus = st.selectbox("Pilih NISN untuk menghapus:", list(siswa_terdaftar))
                if st.button("Hapus Siswa Terpilih", type="secondary"):
                    db.hapus_siswa(siswa_terdaftar[nisn_hapus]["id_siswa"])
                    st.success("Data siswa berhasil dihapus dari basis data.")
                    st.rerun()
        else:
            st.info("CSV uji belum berisi data siswa.")

# ============================================================
# MODUL 4: EVALUASI & REKOMENDASI MODEL (DATA RIIL, TANPA DUMMY)
# ============================================================
elif menu == "Evaluasi & Rekomendasi Model":
    st.title("Evaluasi Dua Jalur & Rekomendasi Model Optimal")
    st.caption("Menjalankan dan menampilkan hasil empiris aktual Jalur 1 (LFW SVM) dan Jalur 2 (Siswa SMK).")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    eval_lfw_path = os.path.join(base_dir, "data", "hasil_evaluasi_lfw.json")
    eval_smk_path = os.path.join(base_dir, "data", "hasil_evaluasi.json")

    tab_lfw, tab_smk, tab_live_scan = st.tabs([
        "Jalur 1: Dataset Baseline LFW (SVM)",
        "Jalur 2: Dataset Siswa SMK & Rekomendasi",
        "Riwayat Pemindaian Aplikasi",
    ])

    with tab_lfw:
        lfw_dir = st.text_input("Direktori Dataset LFW (200 Subjek):", value="data/lfw_200")
        c_lfw1, c_lfw2 = st.columns(2)
        with c_lfw1:
            if st.button("1. Unduh & Siapkan Dataset LFW (200 Subjek)", type="secondary"):
                with st.spinner("Mengunduh LFW via scikit-learn dan membagi 100/50/50..."):
                    manifest = siapkan_dataset_lfw(target_dir=lfw_dir)
                st.success("Dataset LFW 200 subjek siap digunakan.")
                st.json(manifest)
        with c_lfw2:
            if st.button("2. Jalankan Evaluasi LFW (SVM)", type="primary"):
                with st.spinner("Mengekstrak fitur LFW, melatih SVM, kalibrasi EER, dan menguji 50 subjek tak terlatih..."):
                    res_lfw = jalankan_evaluasi_lfw(lfw_dir, app_insight, output_json_path=eval_lfw_path)
                if "model" in res_lfw:
                    st.success(f"Evaluasi LFW selesai! Model Terbaik LFW: **{res_lfw['model_terbaik_lfw']}**")
                else:
                    st.warning(res_lfw.get("status", "Gagal memuat data LFW."))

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
                st.success(f"Evaluasi SMK selesai! Rekomendasi Model Optimal: **{res_smk['rekomendasi_optimal']}**")
            else:
                st.warning(res_smk.get("status", "Gagal memuat data SMK."))

        if os.path.exists(eval_smk_path):
            with open(eval_smk_path, "r", encoding="utf-8") as f_eval:
                hasil_smk = json.load(f_eval)
            st.success(f"Rekomendasi Model Optimal (w=0,7): **{hasil_smk.get('rekomendasi_optimal', '-')}**")
            if "skor_komposit" in hasil_smk:
                st.write("Analisis Sensitivitas Skor Komposit ($S$):", hasil_smk["skor_komposit"])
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
            st.info("Taruh foto referensi & uji 30 siswa di `data/smk_dataset/`, lalu klik tombol di atas untuk menghasilkan angka riil BAB IV.")

    with tab_live_scan:
        df_komp = db.ambil_log_komparasi_df()
        if len(df_komp) > 0:
            st.dataframe(df_komp, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada riwayat pemindaian langsung.")

# ============================================================
# MODUL 5: PENGUJIAN KONDISI, OKLUSI, & DATASET BASELINE LFW
# ============================================================
elif menu == "Pengujian Kondisi & Oklusi":
    st.title("Pengujian Sistem: Kondisi Siswa & Dataset Baseline LFW")
    st.caption("Pilih pengujian interaktif pada dataset baseline LFW (SVM terlatih vs tak terlatih) atau inspeksi kondisi/oklusi citra siswa.")

    tab_uji_lfw, tab_uji_oklusi = st.tabs([
        "Uji Interaktif Dataset Baseline LFW (200 Subjek)",
        "Inspeksi Kondisi Visual & Oklusi (Siswa SMK)",
    ])

    with tab_uji_lfw:
        lfw_dir = "data/lfw_200"
        manifest_path = os.path.join(lfw_dir, "manifest_lfw.json")
        if not os.path.exists(manifest_path):
            st.warning("Dataset baseline LFW belum tersedia di `data/lfw_200`.")
            if st.button("Unduh & Siapkan Dataset Baseline LFW Sekarang", type="primary"):
                with st.spinner("Mengunduh & mempartisi LFW 200 subjek..."):
                    manifest = siapkan_dataset_lfw(target_dir=lfw_dir)
                st.success("Dataset LFW berhasil disiapkan.")
                st.json(manifest)
                st.rerun()
        else:
            sampel_lfw = daftar_sampel_uji_lfw(lfw_dir)
            if not sampel_lfw:
                st.warning("Sampel uji LFW tidak ditemukan.")
            else:
                opsi_label = [f"[{s['kelompok']}] {s['subjek']} - {os.path.basename(s['path'])}" for s in sampel_lfw]
                idx_pilih = st.selectbox("Pilih Citra Uji dari Dataset Baseline LFW:", range(len(sampel_lfw)), format_func=lambda i: opsi_label[i])
                item_pilih = sampel_lfw[idx_pilih]

                c_lfw_img, c_lfw_res = st.columns([1, 1.6])
                with c_lfw_img:
                    st.image(item_pilih["path"], caption=f"Ground Truth: {item_pilih['label_asli']}", width=220)
                with c_lfw_res:
                    if st.button("Uji Citra LFW dengan Model SVM Terlatih", type="primary"):
                        if not os.path.exists("data/models_lfw/svm_lfw_InsightFace.pkl"):
                            st.warning("Model SVM belum dilatih. Silakan klik '2. Jalankan Evaluasi LFW (SVM)' pada Modul 4 terlebih dahulu.")
                        else:
                            with st.spinner("Mengekstrak fitur 512-D & menguji dengan SVM + EER..."):
                                out_uji = uji_satu_citra_lfw(item_pilih["path"], app_insight)
                            if "hasil" in out_uji:
                                st.write(f"**Detektor:** {out_uji['detektor']} ({out_uji['t_deteksi_ms']} ms)")
                                df_out = pd.DataFrame.from_dict(out_uji["hasil"], orient="index").reset_index().rename(columns={"index": "Model"})
                                st.dataframe(df_out, use_container_width=True, hide_index=True)
                            else:
                                st.error(out_uji.get("status", "Gagal memproses citra."))

    with tab_uji_oklusi:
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