import json
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PHK Sumbar", page_icon="📊", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] { background: #14202b; }
[data-testid="stSidebar"] * { color: #e6edf3; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 10px 14px; border-radius: 8px; width: 100%; cursor: pointer; }
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #0f6b6b; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #1d3140; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked):hover { background: #0f6b6b; }
.block-container { padding-top: 2.5rem; }

/* Sembunyikan tombol - dan + saja */
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat():
    model_rf = joblib.load("model_rf.joblib")
    model_dt = joblib.load("model_dt.joblib")
    with open("kolom_fitur.json", encoding="utf-8") as f:
        kolom = json.load(f)
    with open("pemetaan_kelas.json", encoding="utf-8") as f:
        kelas = {int(k): v for k, v in json.load(f).items()}
    return model_rf, model_dt, kolom, kelas 


model_rf, model_dt, kolom, kelas = muat()
daftar_kota = [c.replace("kota_", "", 1) for c in kolom if c.startswith("kota_")]
daftar_sektor = [c.replace("sektor_usaha_", "", 1) for c in kolom if c.startswith("sektor_usaha_")]
nama_bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
              "Agustus", "September", "Oktober", "November", "Desember"]

# ---- Sidebar ----
st.sidebar.markdown("## PHK Sumbar")
st.sidebar.caption("Klasifikasi penyebab PHK · Disnakertrans Sumatera Barat")
st.sidebar.write("")
halaman = st.sidebar.radio("Menu", ["Beranda", "Klasifikasi", "Visualisasi Data", "Perbandingan Model"],
                           label_visibility="collapsed")

# --- Halaman Beranda ----
def halaman_beranda():
    st.title("Selamat Datang di Aplikasi Klasifikasi penyebab PHK di Sumatera Barat")
    st.write("Aplikasi ini digunakan untuk memperkirakan penyebab Pemutusan Hubungan Kerja (PHK) berdasarkan data pekerja " 
             "menggunakan algoritma Decision Tree dan Random Forest. Model dilatih pada 1.433 data PHK " 
             "Disnakertrans Sumatera Barat periode Januari 2024 - Oktober 2026.")
    st.subheader("Empat Kelas Penyebab PHK")
    keterangan = [
        ("Kondisi Perusahaan", "PHK karena kondisi perusahaan, misalnya Efisiensi, perusahaan tutup, perubahan status, atau penggabungan."),
        ("Pelanggaran Pekerja", "PHK karena pelanggaran pekerja, misalnya pekerja melakukan pelanggaran atau kesalahan berat."),
        ("Pengunduran Diri", "PHK karena pengunduran diri pekerja."),
        ("Pensiun", "PHK karena pekerja mamasuki usia pensiun.")
    ]
    for kolom_kelas, (nama, isi) in zip(st.columns(4), keterangan):
        with kolom_kelas.container(border=True):
            st.markdown(f"**{nama}**")
            st.caption(isi)

    st.subheader("Menu Aplikasi")
    st.markdown(
        "- **Klasifikasi**: Masukkan data pekerja untuk memprediksi penyebab PHK menggunakan model Decision Tree dan Random Forest.\n"
        "- **Visualisasi data**: Lihat distribusi kelas penyebab PHK berdasarkan sektor usaha, kota/kabupaten, dan bulan.\n"
        "- **Perbandingan model**: Bandingkan performa model Decision Tree dan Random Forest berdasarkan metrik evaluasi dan confusion matrix."
    )
    st.info("Hasil prediksi bersifat perkiraan dan tidak dapat dijadikan keputusan hukum. Gunakan aplikasi ini sebagai bahan referensi.")

# ---- Halaman 1: Klasifikasi ----
def halaman_klasifikasi():
    st.title("Klasifikasi penyebab PHK")
    st.caption("Decision Tree - Random Forest, data Disnakertrans Sumatera Barat. Hasil berupa perkiraan, "
               "bukan keputusan hukum.")

    with st.form("form_phk"):
        c1, c2 = st.columns(2)
        usia = c1.number_input("Usia pekerja (tahun)", min_value=17, max_value=70, value=None, step=1, placeholder="Masukkan usia pekerja (17-70)")
        jk = c2.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"], index=None, placeholder="Pilih jenis kelamin.")
        kota = c1.selectbox("Kota/Kabupaten", daftar_kota, index=None, placeholder="Pilih kota/kabupaten.")
        bulan = c2.selectbox("Bulan PHK", range(1, 13), format_func=lambda b: nama_bulan[b - 1], index=None, placeholder="Pilih bulan PHK.")
        sektor = st.selectbox("Sektor usaha", daftar_sektor, index=None, placeholder="Pilih sektor usaha.")
        jumlah = st.number_input("Jumlah pekerja di-PHK perusahaan tersebut pada bulan itu",
                                 min_value=1, max_value=1000, value=None, step=1, placeholder="Masukkan jumlah pekerja di-PHK (minimal 1)")
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        # Validasi: pastikan tidak ada input yang kosong (None)
        if None in [usia, jk, kota, bulan, sektor, jumlah]:
            st.warning("⚠️ Mohon lengkapi semua data terlebih dahulu sebelum melakukan prediksi!")
            return
        baris = pd.DataFrame([[0] * len(kolom)], columns=kolom)
        baris["usia"] = usia
        baris["jenis_kelamin"] = 1 if jk == "Laki-laki" else 0   # encoding notebook: P=0, L=1
        baris["bulan"] = bulan
        baris["jumlah_phk"] = jumlah
        baris[f"kota_{kota}"] = 1
        baris[f"sektor_usaha_{sektor}"] = 1

        # Hitung probabilitas kedua model
        proba_dt = model_dt.predict_proba(baris)[0]
        urut_dt = [kelas[int(i)] for i in model_dt.classes_]
        hasil_dt = pd.Series(proba_dt, index=urut_dt).sort_values(ascending=False)

        proba_rf = model_rf.predict_proba(baris)[0]
        urut_rf = [kelas[int(i)] for i in model_rf.classes_]
        hasil_rf = pd.Series(proba_rf, index=urut_rf).sort_values(ascending=False)

        # Ringkasan kesepakatan kedua model
        if hasil_dt.index[0] == hasil_rf.index[0]:
            st.success(f"Kedua model sepakat memprediksi: {hasil_dt.index[0]} ({hasil_dt.iloc[0]:.0%}).")
        else:
            st.warning(f"Kedua prediksi berbeda: Decision Tree → {hasil_dt.index[0]} ({hasil_dt.iloc[0]:.0%}), "
                       f"Random Forest → {hasil_rf.index[0]} ({hasil_rf.iloc[0]:.0%}).")

        # Tampilkan hasil berdampingan dalam 2 kolom
        def grafik_prob(df_hasil, warna="#0f6b6b"):
            df_plot = df_hasil.reset_index()
            df_plot.columns = ["Kelas", "Probabilitas"]
            return (
                alt.Chart(df_plot).mark_bar(color=warna)
                .encode(
                    x=alt.X(
                        "Kelas:N",
                        sort=URUT_KELAS,
                        title=None,
                        axis=alt.Axis(labelAngle=0, labelLimit=0, labelFontSize=11,
                                      labelOverlap=False, labelExpr="split(datum.label, ' ')")
                    ),
                    y=alt.Y(
                        "Probabilitas:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%"),
                        title="Probabilitas"
                    ),
                    tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".1%")]
                )
                .properties(width="container", height=230)
            )

        def tabel_prob(df_hasil):
            df_tab = df_hasil.reset_index()
            df_tab.columns = ["Kelas", "Probabilitas"]
            df_tab["Probabilitas"] = df_tab["Probabilitas"].map(lambda p: f"{p:.1%}")
            return df_tab

        col_dt, col_rf = st.columns(2)
        with col_dt.container(border=True):
            st.subheader("Decision Tree")
            st.write(f"Prediksi: **{hasil_dt.index[0]}** ({hasil_dt.iloc[0]:.0%})")
            st.altair_chart(grafik_prob(hasil_dt, warna="#7f8c9a"))
            st.dataframe(tabel_prob(hasil_dt), hide_index=True, use_container_width=True)

        with col_rf.container(border=True):
            st.subheader("Random Forest")
            st.write(f"Prediksi: **{hasil_rf.index[0]}** ({hasil_rf.iloc[0]:.0%})")
            st.altair_chart(grafik_prob(hasil_rf, warna="#0f6b6b"))
            st.dataframe(tabel_prob(hasil_rf), hide_index=True, use_container_width=True)

        st.info("Model dilatih pada 1.433 data dengan Macro F1 sekitar 0,40-0,43 pada evaluasi "
                    "silang per perusahaan, jadi gunakan sebagai referensi, bukan kepastian.")


# ---- Halaman 2: Visualisasi data ----
URUT_KELAS = ["Kondisi Perusahaan", "Pelanggaran Pekerja", "Pengunduran Diri", "Pensiun"]
WARNA_KELAS = {"Kondisi Perusahaan": "#0f6b6b", "Pelanggaran Pekerja": "#d98e04",
               "Pengunduran Diri": "#4c78a8", "Pensiun": "#b5483a"}

# Jumlah baris per kategori dan kelas (1.433 baris, hasil pra-pemrosesan).
# Urutan nilai: Kondisi Perusahaan, Pelanggaran Pekerja, Pengunduran Diri, Pensiun.
DATA_SEKTOR = {
    "Manufaktur dan Industri": [499, 3, 4, 30],
    "Perkebunan dan Pertanian": [170, 80, 78, 53],
    "Jasa dan Lainnya": [196, 84, 8, 4],
    "Perdagangan dan Ritel": [47, 12, 25, 0],
    "Perbankan dan Keuangan": [29, 34, 0, 0],
    "Hotel, Restoran, Pariwisata": [23, 10, 0, 0],
    "Kesehatan dan Pendidikan": [10, 16, 1, 0],
    "Sektor kecil lainnya": [5, 9, 3, 0],   # konstruksi, pertambangan, transportasi
}
DATA_KOTA = {
    "Kab. Padang Pariaman": [472, 5, 5, 14],
    "Kota Padang": [303, 152, 33, 20],
    "Kab. Solok Selatan": [161, 78, 77, 53],
    "Kab. Pesisir Selatan": [34, 8, 3, 0],
    "Kota Payakumbuh": [7, 2, 0, 0],
    "Kabupaten lainnya": [2, 3, 1, 0],      # Agam, Dharmasraya, Sijunjung
}
DATA_BULAN = {
    1: [75, 31, 4, 5], 2: [98, 16, 1, 4], 3: [17, 13, 4, 7], 4: [396, 13, 17, 5],
    5: [27, 11, 32, 2], 6: [49, 32, 5, 4], 7: [70, 39, 33, 38], 8: [50, 19, 8, 8],
    9: [52, 13, 4, 1], 10: [41, 28, 4, 4], 11: [77, 19, 3, 2], 12: [27, 14, 4, 7],
}
SINGKAT_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def skala_warna():
    return alt.Color("Kelas:N", sort=URUT_KELAS, legend=alt.Legend(orient="bottom", title=None),
                     scale=alt.Scale(domain=URUT_KELAS, range=[WARNA_KELAS[k] for k in URUT_KELAS]))


def grafik_tumpuk(data, kelas_dipilih):
    df = pd.DataFrame(data, index=URUT_KELAS).T[kelas_dipilih]
    df.index.name = "Kategori"
    urut = df.sum(axis=1).sort_values(ascending=False).index.tolist()
    panjang = df.reset_index().melt(id_vars="Kategori", var_name="Kelas", value_name="Jumlah")
    return (alt.Chart(panjang).mark_bar()
            .encode(y=alt.Y("Kategori:N", sort=urut, title=None),
                    x=alt.X("Jumlah:Q", title="Jumlah baris data"),
                    color=skala_warna(),
                    tooltip=["Kategori", "Kelas", "Jumlah"])
            .properties(width="container", height=max(160, 34 * len(urut))))


def halaman_visualisasi():
    st.title("Visualisasi Data")
    st.caption("Data akhir 1.433 baris setelah pembersihan (Disnakertrans Sumatera Barat, "
               "Januari 2024 - Oktober 2026).")

    dipilih = st.multiselect("Kelas penyebab PHK yang ditampilkan", URUT_KELAS, default=URUT_KELAS,
                             help="Filter berlaku untuk grafik per sektor, per kota/kabupaten, dan per bulan.")
    if not dipilih:
        st.warning("Pilih minimal satu kelas.")
        return
    dipilih = [k for k in URUT_KELAS if k in dipilih]

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("Distribusi kelas penyebab PHK")
        dist = pd.DataFrame({"Kelas": URUT_KELAS, "Jumlah": [979, 248, 119, 87]})
        st.altair_chart(
            alt.Chart(dist).mark_bar()
            .encode(y=alt.Y("Kelas:N", sort=URUT_KELAS, title=None),
                    x=alt.X("Jumlah:Q", title="Jumlah baris data"),
                    color=skala_warna().legend(None),
                    tooltip=["Kelas", "Jumlah"])
            .properties(width="container", height=200))
        st.caption("Kondisi Perusahaan 68,3%, Pelanggaran Pekerja 17,3%, Pengunduran Diri 8,3%, "
                   "Pensiun 6,1%. Dua perusahaan dominan menyumbang sekitar 47% data.")
    with c2.container(border=True):
        st.subheader("Penyebab PHK per sektor usaha")
        st.altair_chart(grafik_tumpuk(DATA_SEKTOR, dipilih))
        st.caption("Manufaktur hampir seluruhnya Kondisi Perusahaan, sedangkan Perkebunan paling "
                   "beragam. Konstruksi, pertambangan, dan transportasi digabung karena datanya sangat sedikit.")

    c3, c4 = st.columns(2)
    with c3.container(border=True):
        st.subheader("Penyebab PHK per kota/kabupaten")
        st.altair_chart(grafik_tumpuk(DATA_KOTA, dipilih))
        st.caption("Agam, Dharmasraya, dan Sijunjung digabung sebagai kabupaten lainnya "
                   "karena datanya sangat sedikit.")
    with c4.container(border=True):
        st.subheader("Penyebab PHK per bulan")
        bulan = pd.DataFrame(DATA_BULAN, index=URUT_KELAS).T[dipilih]
        bulan.index = [SINGKAT_BULAN[b - 1] for b in bulan.index]
        bulan.index.name = "Bulan"
        panjang = bulan.reset_index().melt(id_vars="Bulan", var_name="Kelas", value_name="Jumlah")
        st.altair_chart(
            alt.Chart(panjang).mark_line(point=True)
            .encode(x=alt.X("Bulan:N", sort=SINGKAT_BULAN, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Jumlah:Q", title="Jumlah baris data"),
                    color=skala_warna(),
                    tooltip=["Bulan", "Kelas", "Jumlah"])
            .properties(width="container", height=240))
        st.caption("Gabungan seluruh tahun (Jan 2024 - Okt 2026), sehingga bulan November dan Desember "
                   "hanya berisi dua tahun. Lonjakan April terutama berasal dari satu peristiwa PHK massal.")

    with st.container(border=True):
        st.subheader("Ringkasan usia dan jumlah PHK per kelas")
        ringkas = pd.DataFrame({
            "Kelas": URUT_KELAS,
            "Data": [979, 248, 119, 87],
            "Usia (median)": [42, 35, 30, 55],
            "Usia (rata-rata)": [40.9, 35.3, 32.7, 54.1],
            "Jumlah PHK (median)": [30, 2, 10, 12],
            "Jumlah PHK (rata-rata)": [152.3, 6.9, 13.8, 21.3],
        })
        st.dataframe(ringkas[ringkas["Kelas"].isin(dipilih)], hide_index=True)
        st.caption("Pensiun berusia paling tua, Pengunduran Diri paling muda, dan Kondisi "
                   "Perusahaan memiliki jumlah PHK per bulan paling besar (PHK massal).")


# ---- Halaman 3: Perbandingan model ----
def tabel_confusion(nilai):
    nama = ["Kondisi", "Pelanggaran", "Pengunduran", "Pensiun"]
    df = pd.DataFrame(nilai, index=nama, columns=nama)
    df.index.name = "Sebenarnya"
    try:
        return df.style.background_gradient(cmap="Blues", vmin=0, vmax=1).format("{:.2f}")
    except Exception:
        return df

def daftar_penting(model):
    df = pd.DataFrame({"Fitur": kolom, "Nilai": model.feature_importances_})

    # Kelompokka kembali kolom one-hot ke nama atribut asli
    def nama_asli(fitur):
        if fitur.startswith("kota_"):
            return "Kota/Kabupaten"
        elif fitur.startswith("sektor_usaha_"):
            return "Sektor Usaha"
        elif fitur == "jumlah_phk":
            return "Jumlah PHK perusahaan"
        elif fitur == "usia":
            return "Usia pekerja"
        elif fitur == "jenis_kelamin":
            return "Jenis kelamin"
        elif fitur == "bulan":
            return "Bulan PHK"
        return fitur

    df["Atribut"] = df["Fitur"].apply(nama_asli)
    ringkas = (
        df.groupby("Atribut", as_index=False)["Nilai"].sum()
        .sort_values("Nilai", ascending=False)
        .reset_index(drop=True)  
    )
    teks = "\n".join([f"- **{row['Atribut']}**: {row['Nilai']:.3f}" for _, row in ringkas.iterrows()])
    st.markdown(teks)

def halaman_perbandingan():
    st.title("Perbandingan Model")
    st.caption("Decision Tree dan Random Forest diuji dengan nested cross-validation "
               "per perusahaan (5 lipatan, diulang 5 kali).")

    st.success("**Model terbaik berdasarkan Macro F1:** Random Forest (0,428 dibanding 0,402). "
               "Pada data penuh selisihnya belum konsisten; tanpa dua perusahaan dominan "
               "Random Forest unggul di kelima pengulangan (0,400 dibanding 0,325).")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("Hasil evaluasi")
        hasil = pd.DataFrame({
            "Model": ["Baseline", "Decision Tree", "Random Forest"],
            "Accuracy": ["68,3%", "62,2%", "62,0%"],
            "Macro F1": ["0,203", "0,402 (±0,096)", "0,428 (±0,097)"],
            "Macro F1 tanpa 2 dominan": ["0,178", "0,325 (±0,022)", "0,400 (±0,016)"],
        })
        st.dataframe(hasil, hide_index=True)
        p = model_rf.get_params()
        st.caption("Parameter Random Forest final (hasil GridSearchCV): "
                   f"n_estimators={p.get('n_estimators')}, max_depth={p.get('max_depth')}, "
                   f"min_samples_leaf={p.get('min_samples_leaf')}, "
                   f"class_weight={p.get('class_weight')}")
    with c2.container(border=True):
        st.subheader("Perbandingan metrik")
        metrik = pd.DataFrame({"Decision Tree": [0.62, 0.42, 0.42, 0.42],
                               "Random Forest": [0.62, 0.49, 0.44, 0.45]},
                              index=["Accuracy", "Macro precision", "Macro recall", "Macro F1"])
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        metrik.plot.bar(ax=ax, color=["#7f8c9a", "#0f6b6b"], width=0.7, rot=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Skor")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        for kontainer in ax.containers:
            ax.bar_label(kontainer, fmt="%.2f", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Gabungan prediksi dari lima pengulangan pembagian data.")

    c3, c4 = st.columns(2)
    with c3.container(border=True):
        st.subheader("Confusion matrix · Decision Tree")
        st.caption("Baris = kelas sebenarnya (proporsi per baris), kolom = hasil prediksi.")
        st.dataframe(tabel_confusion([[0.76, 0.16, 0.05, 0.04], [0.43, 0.41, 0.14, 0.02],
                                      [0.52, 0.26, 0.20, 0.03], [0.48, 0.18, 0.05, 0.29]]))
    with c4.container(border=True):
        st.subheader("Confusion matrix · Random Forest")
        st.caption("Baris = kelas sebenarnya (proporsi per baris), kolom = hasil prediksi.")
        st.dataframe(tabel_confusion([[0.73, 0.20, 0.06, 0.01], [0.35, 0.47, 0.17, 0.00],
                                      [0.42, 0.26, 0.31, 0.01], [0.50, 0.11, 0.13, 0.27]]))

    st.subheader("Fitur paling berpengaruh")
    st.caption("Tingkat kepentingan 6 atribut utama pada model final (nilai hasil one-hot encoding telah digabungkan per atribut).")
    c5, c6 = st.columns(2)
    with c5.container(border=True):
        st.subheader("Decision Tree")
        daftar_penting(model_dt)
    with c6.container(border=True):
        st.subheader("Random Forest")
        daftar_penting(model_rf)
 

if halaman == "Beranda":
    halaman_beranda()
elif halaman == "Klasifikasi":
    halaman_klasifikasi()
elif halaman == "Visualisasi Data":
    halaman_visualisasi()
else:
    halaman_perbandingan()