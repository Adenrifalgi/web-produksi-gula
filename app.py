"""
Aplikasi Web Prediksi Produksi Gula Merah Kelapa
UMKM Desa Pangumbahan - Model Random Forest Regressor
Skripsi: Muhamad Alif Apriza (20220040074) - Teknik Informatika, Universitas Nusa Putra

Cara menjalankan:
    streamlit run app.py
"""

import io
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Produksi Gula Merah Kelapa",
    page_icon="🌴",
    layout="wide",
)

BULAN_MAP_ID = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "Mei": 5, "Jun": 6,
    "Jul": 7, "Agu": 8, "Sep": 9, "Okt": 10, "Nov": 11, "Des": 12,
}
BULAN_EN = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
BULAN_MAP_EN = {b: i + 1 for i, b in enumerate(BULAN_EN)}
BULAN_NUM_TO_ID = {v: k for k, v in BULAN_MAP_ID.items()}

FITUR_X = [
    "Volume Nira (Kintal)", "Pohon Aktif", "Tenaga Kerja", "Hari Produksi",
    "Curah_Hujan", "Suhu_Udara", "Musim", "Produksi_Bulan_Lalu",
    "Nira_Bulan_Lalu", "Rerata_Produksi_3Bulan", "Rerata_Nira_3Bulan",
    "Rasio_Termal_Nira", "Indeks_Iklim_Nira",
]
TARGET_Y = "Produksi Gula (Kg)"


# ==============================================================================
# FUNGSI PEMROSESAN DATA (identik dengan notebook Alif_apriza.ipynb)
# ==============================================================================
@st.cache_data
def load_dan_gabungkan(file_excel_bytes, file_nasa_bytes):
    # --- Baca data produksi ---
    df_excel = pd.read_excel(io.BytesIO(file_excel_bytes), sheet_name=0)
    df_excel["Bulan_Num"] = df_excel["Bulan"].map(BULAN_MAP_ID)

    # --- Baca & transformasi data NASA POWER ---
    teks = file_nasa_bytes.decode("utf-8", errors="ignore")
    baris_list = teks.splitlines()
    baris_header = 0
    for indeks, baris in enumerate(baris_list):
        if "YEAR" in baris and ("JAN" in baris or "PARAMETER" in baris or "MO" in baris):
            baris_header = indeks
            break

    df_nasa_raw = pd.read_csv(io.StringIO(teks), skiprows=baris_header)
    df_nasa_raw.columns = df_nasa_raw.columns.str.strip()

    df_melted = pd.melt(
        df_nasa_raw, id_vars=["PARAMETER", "YEAR"], value_vars=BULAN_EN,
        var_name="Bulan_Str", value_name="Nilai",
    )
    df_melted["Bulan_Num"] = df_melted["Bulan_Str"].map(BULAN_MAP_EN)

    df_nasa_clean = df_melted.pivot(
        index=["YEAR", "Bulan_Num"], columns="PARAMETER", values="Nilai"
    ).reset_index()
    df_nasa_clean.rename(columns={
        "YEAR": "Tahun", "PRECTOTCORR_SUM": "Curah_Hujan", "T2M": "Suhu_Udara",
    }, inplace=True)
    df_nasa_clean = df_nasa_clean.sort_values(by=["Tahun", "Bulan_Num"]).reset_index(drop=True)

    # --- Gabungkan ---
    df_gabungan = pd.merge(
        df_excel, df_nasa_clean[["Tahun", "Bulan_Num", "Curah_Hujan", "Suhu_Udara"]],
        on=["Tahun", "Bulan_Num"], how="left",
    )
    df_gabungan["Musim"] = df_gabungan["Curah_Hujan"].apply(lambda x: 1 if x > 150 else 0)

    kolom_urut = [
        "Tahun", "Bulan", "Bulan_Num", "Volume Nira (Kintal)", "Pohon Aktif",
        "Tenaga Kerja", "Hari Produksi", "Curah_Hujan", "Suhu_Udara", "Musim",
        "Produksi Gula (Kg)",
    ]
    return df_gabungan[kolom_urut]


@st.cache_data
def rekayasa_fitur(df_gabungan):
    df = df_gabungan.copy()
    df["Produksi_Bulan_Lalu"] = df["Produksi Gula (Kg)"].shift(1)
    df["Nira_Bulan_Lalu"] = df["Volume Nira (Kintal)"].shift(1)
    df["Rerata_Produksi_3Bulan"] = df["Produksi Gula (Kg)"].rolling(window=3).mean().shift(1)
    df["Rerata_Nira_3Bulan"] = df["Volume Nira (Kintal)"].rolling(window=3).mean().shift(1)
    df["Rasio_Termal_Nira"] = df["Volume Nira (Kintal)"] / df["Suhu_Udara"]
    df["Indeks_Iklim_Nira"] = (df["Volume Nira (Kintal)"] * df["Suhu_Udara"]) / (df["Curah_Hujan"] + 10)
    return df.dropna().reset_index(drop=True)


@st.cache_resource
def latih_model(df_siap):
    X = df_siap[FITUR_X]
    y = df_siap[TARGET_Y]

    indeks_split = int(len(df_siap) * 0.8)
    X_train, X_test = X.iloc[:indeks_split], X.iloc[indeks_split:]
    y_train, y_test = y.iloc[:indeks_split], y.iloc[indeks_split:]

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FITUR_X, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FITUR_X, index=X_test.index)

    rf_model = RandomForestRegressor(
        n_estimators=1, max_depth=12, max_features=0.85, min_samples_split=2,
        warm_start=True, oob_score=True, bootstrap=True, random_state=42,
    )

    jumlah_pohon = list(range(10, 201, 5))
    oob_errors = []
    for n in jumlah_pohon:
        rf_model.set_params(n_estimators=n)
        rf_model.fit(X_train_scaled, y_train)
        oob_errors.append(1 - rf_model.oob_score_)

    best_rf_model = rf_model
    y_pred_test = best_rf_model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mape = mean_absolute_percentage_error(y_test, y_pred_test) * 100

    return {
        "model": best_rf_model, "scaler": scaler,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "X_test_scaled": X_test_scaled, "y_pred_test": y_pred_test,
        "jumlah_pohon": jumlah_pohon, "oob_errors": oob_errors,
        "mae": mae, "rmse": rmse, "mape": mape, "indeks_split": indeks_split,
    }


# ==============================================================================
# SIDEBAR — SUMBER DATA
# ==============================================================================
st.sidebar.title("🌴 Menu Aplikasi")
halaman = st.sidebar.radio(
    "Pilih Halaman",
    ["Beranda", "Eksplorasi Data", "Pelatihan & Evaluasi Model", "Prediksi Produksi"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Sumber Data")
mode_data = st.sidebar.radio("Gunakan data:", ["Data bawaan (default)", "Unggah file sendiri"])

DEFAULT_EXCEL = "Dataset.xlsx"
DEFAULT_NASA = "POWER_Point_Monthly_20060101_20251231_007d32S_106d51E_LST.csv"

file_excel_bytes, file_nasa_bytes = None, None
if mode_data == "Data bawaan (default)":
    try:
        with open(DEFAULT_EXCEL, "rb") as f:
            file_excel_bytes = f.read()
        with open(DEFAULT_NASA, "rb") as f:
            file_nasa_bytes = f.read()
    except FileNotFoundError:
        st.sidebar.error("File data bawaan tidak ditemukan di folder aplikasi.")
else:
    up_excel = st.sidebar.file_uploader("Upload Excel Produksi (.xlsx)", type=["xlsx", "xls"])
    up_nasa = st.sidebar.file_uploader("Upload CSV Cuaca NASA POWER (.csv)", type=["csv"])
    if up_excel is not None and up_nasa is not None:
        file_excel_bytes = up_excel.read()
        file_nasa_bytes = up_nasa.read()

if file_excel_bytes is None or file_nasa_bytes is None:
    st.warning("⚠️ Silakan sediakan file Excel produksi dan CSV cuaca NASA terlebih dahulu di sidebar.")
    st.stop()

# --- Proses data ---
df_gabungan = load_dan_gabungkan(file_excel_bytes, file_nasa_bytes)
df_siap = rekayasa_fitur(df_gabungan)
hasil = latih_model(df_siap)


# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
if halaman == "Beranda":
    st.title("🌴 Prediksi Produksi Gula Merah Kelapa UMKM")
    st.caption("Studi Kasus: UMKM Desa Pangumbahan — Model Random Forest Regressor")

    st.markdown(
        """
        Aplikasi ini merupakan implementasi model **Random Forest Regressor** untuk
        memprediksi produksi gula merah kelapa pada UMKM, dengan mempertimbangkan
        faktor volume nira, jumlah pohon aktif, tenaga kerja, hari produksi, serta
        data cuaca (curah hujan & suhu udara) dari **NASA POWER**.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Data Bulanan", f"{len(df_gabungan)} bulan")
    col2.metric("Data Siap Latih", f"{len(df_siap)} bulan")
    col3.metric("MAE Model", f"{hasil['mae']:.2f} Kg")
    col4.metric("MAPE Model", f"{hasil['mape']:.2f}%")

    st.markdown("---")
    st.subheader("Tentang Skripsi")
    st.markdown(
        """
        - **Judul:** Implementasi Model Random Forest untuk Prediksi Produksi Gula
          Merah Kelapa pada UMKM (Studi Kasus di Desa Pangumbahan)
        - **Penyusun:** Muhamad Alif Apriza — NIM 20220040074
        - **Program Studi:** Teknik Informatika, Universitas Nusa Putra
        """
    )


# ==============================================================================
# HALAMAN 2: EKSPLORASI DATA
# ==============================================================================
elif halaman == "Eksplorasi Data":
    st.title("📊 Eksplorasi Data")

    st.subheader("Data Gabungan (Produksi + Cuaca)")
    st.dataframe(df_gabungan, use_container_width=True)

    st.subheader("Data Siap Latih (Setelah Feature Engineering)")
    st.dataframe(df_siap, use_container_width=True)

    st.markdown("---")
    st.subheader("Distribusi Produksi Berdasarkan Musim")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    df_siap["Label_Musim"] = df_siap["Musim"].map({
        0: "Musim Panas / Kemarau\n(Apr - Sep)", 1: "Musim Hujan\n(Okt - Mar)",
    })
    sns.boxplot(x="Label_Musim", y="Produksi Gula (Kg)", data=df_siap,
                palette=["#ff7f0e", "#1f77b4"], width=0.45, ax=ax)
    ax.set_title("Distribusi Hasil Panen Gula: Musim Panas vs Musim Hujan", fontweight="bold")
    ax.set_xlabel("Kondisi Iklim Musiman")
    ax.set_ylabel("Produksi Gula Merah (Kg)")
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    st.pyplot(fig)


# ==============================================================================
# HALAMAN 3: PELATIHAN & EVALUASI MODEL
# ==============================================================================
elif halaman == "Pelatihan & Evaluasi Model":
    st.title("🧠 Pelatihan & Evaluasi Model Random Forest")

    st.subheader("Kurva Evaluasi Pelatihan (Out-of-Bag Error)")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(hasil["jumlah_pohon"], hasil["oob_errors"], marker="o",
            color="#1f77b4", linewidth=2, markersize=5, label="OOB Error")
    min_idx = int(np.argmin(hasil["oob_errors"]))
    ax.scatter(hasil["jumlah_pohon"][min_idx], hasil["oob_errors"][min_idx],
               color="#d62728", s=100, zorder=5,
               label=f"Error Terendah ({hasil['oob_errors'][min_idx]:.4f} @ {hasil['jumlah_pohon'][min_idx]} pohon)")
    ax.set_title("Kurva Evaluasi Pelatihan Model (Out-of-Bag Error)", fontweight="bold")
    ax.set_xlabel("Jumlah Pohon (n_estimators)")
    ax.set_ylabel("OOB Error (1 - OOB Score)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right")
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Metrik Evaluasi Model")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{hasil['mae']:.2f} Kg")
    c2.metric("RMSE", f"{hasil['rmse']:.2f} Kg")
    c3.metric("MAPE", f"{hasil['mape']:.2f}%")

    st.markdown("---")
    st.subheader("Produksi Aktual vs Prediksi (Data Uji)")
    periode_label = df_siap["Tahun"].astype(str) + "-" + df_siap["Bulan"]
    label_test = periode_label.iloc[hasil["indeks_split"]:]

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(label_test, hasil["y_test"].values, marker="o", color="#1f77b4",
            label="Produksi Aktual (Realita)", linewidth=2.5)
    ax.plot(label_test, hasil["y_pred_test"], marker="s", color="#d62728",
            linestyle="--", label="Hasil Prediksi Random Forest", linewidth=2.5)
    ax.set_title("Grafik Produksi Aktual vs Prediksi", fontweight="bold")
    ax.set_xlabel("Periode Waktu (Tahun-Bulan)")
    ax.set_ylabel("Volume Produksi (Kg)")
    plt.setp(ax.get_xticklabels(), rotation=60)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Analisis Pengaruh Variabel (Feature Importance)")
    importances = hasil["model"].feature_importances_
    df_imp = pd.DataFrame({"Fitur": FITUR_X, "Kontribusi": importances}).sort_values(
        by="Kontribusi", ascending=True
    )
    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(df_imp["Fitur"], df_imp["Kontribusi"] * 100, color="#2ca02c",
                   edgecolor="black", height=0.65)
    for bar in bars:
        lebar = bar.get_width()
        ax.text(lebar + 0.3, bar.get_y() + bar.get_height() / 2, f"{lebar:.2f}%",
                va="center", ha="left", fontweight="bold")
    ax.set_title("Pengaruh Variabel terhadap Hasil Panen", fontweight="bold")
    ax.set_xlabel("Tingkat Kontribusi / Pengaruh (%)")
    ax.set_xlim(0, max(df_imp["Kontribusi"] * 100) + 12)
    ax.grid(True, linestyle=":", alpha=0.6, axis="x")
    st.pyplot(fig)

    st.markdown("---")
    if st.button("💾 Simpan Model & Scaler (.pkl)"):
        joblib.dump(hasil["model"], "model_rf_gula.pkl")
        joblib.dump(hasil["scaler"], "scaler_gula.pkl")
        st.success("Model berhasil disimpan: model_rf_gula.pkl & scaler_gula.pkl")


# ==============================================================================
# HALAMAN 4: PREDIKSI PRODUKSI (INPUT MANUAL / SIMULASI)
# ==============================================================================
elif halaman == "Prediksi Produksi":
    st.title("🔮 Prediksi Produksi Gula Bulan Berikutnya")
    st.markdown(
        "Masukkan kondisi produksi & cuaca untuk bulan yang ingin diprediksi. "
        "Fitur tren bulan-bulan sebelumnya otomatis diambil dari data historis terakhir, "
        "namun dapat diubah secara manual."
    )

    data_terakhir = df_siap.iloc[-1]

    with st.form("form_prediksi"):
        st.subheader("Kondisi Produksi Bulan Ini")
        col1, col2 = st.columns(2)
        with col1:
            volume_nira = st.number_input(
                "Volume Nira (Kintal)", min_value=0.0,
                value=float(df_siap["Volume Nira (Kintal)"].mean()), step=1.0,
            )
            pohon_aktif = st.number_input(
                "Pohon Aktif", min_value=0,
                value=int(df_siap["Pohon Aktif"].mean()), step=1,
            )
            tenaga_kerja = st.number_input(
                "Tenaga Kerja", min_value=0,
                value=int(df_siap["Tenaga Kerja"].mean()), step=1,
            )
            hari_produksi = st.number_input(
                "Hari Produksi", min_value=0, max_value=31,
                value=int(df_siap["Hari Produksi"].mean()), step=1,
            )
        with col2:
            curah_hujan = st.number_input(
                "Curah Hujan (mm/bulan)", min_value=0.0,
                value=float(df_siap["Curah_Hujan"].mean()), step=1.0,
            )
            suhu_udara = st.number_input(
                "Suhu Udara (°C)", min_value=0.0,
                value=float(df_siap["Suhu_Udara"].mean()), step=0.1,
            )
            musim = 1 if curah_hujan > 150 else 0
            st.info(f"Musim otomatis: **{'Musim Hujan' if musim == 1 else 'Musim Panas / Kemarau'}** "
                    f"(berdasarkan curah hujan > 150 mm)")

        st.markdown("---")
        st.subheader("Fitur Tren (Bulan-Bulan Sebelumnya)")
        st.caption("Nilai bawaan diambil dari data historis terakhir. Ubah bila perlu.")
        col3, col4 = st.columns(2)
        with col3:
            produksi_bulan_lalu = st.number_input(
                "Produksi Bulan Lalu (Kg)", value=float(data_terakhir["Produksi Gula (Kg)"])
            )
            nira_bulan_lalu = st.number_input(
                "Nira Bulan Lalu (Kintal)", value=float(data_terakhir["Volume Nira (Kintal)"])
            )
        with col4:
            rerata_produksi_3bulan = st.number_input(
                "Rerata Produksi 3 Bulan (Kg)", value=float(data_terakhir["Rerata_Produksi_3Bulan"])
            )
            rerata_nira_3bulan = st.number_input(
                "Rerata Nira 3 Bulan (Kintal)", value=float(data_terakhir["Rerata_Nira_3Bulan"])
            )

        submit = st.form_submit_button("🔍 Prediksi Produksi")

    if submit:
        rasio_termal_nira = volume_nira / suhu_udara
        indeks_iklim_nira = (volume_nira * suhu_udara) / (curah_hujan + 10)

        data_input = pd.DataFrame([{
            "Volume Nira (Kintal)": volume_nira,
            "Pohon Aktif": pohon_aktif,
            "Tenaga Kerja": tenaga_kerja,
            "Hari Produksi": hari_produksi,
            "Curah_Hujan": curah_hujan,
            "Suhu_Udara": suhu_udara,
            "Musim": musim,
            "Produksi_Bulan_Lalu": produksi_bulan_lalu,
            "Nira_Bulan_Lalu": nira_bulan_lalu,
            "Rerata_Produksi_3Bulan": rerata_produksi_3bulan,
            "Rerata_Nira_3Bulan": rerata_nira_3bulan,
            "Rasio_Termal_Nira": rasio_termal_nira,
            "Indeks_Iklim_Nira": indeks_iklim_nira,
        }])[FITUR_X]

        data_input_scaled = pd.DataFrame(
            hasil["scaler"].transform(data_input), columns=FITUR_X
        )
        prediksi = hasil["model"].predict(data_input_scaled)[0]

        st.markdown("---")
        st.success(f"### Prediksi Produksi Gula Merah: **{prediksi:,.2f} Kg**")

        with st.expander("Lihat rincian fitur turunan yang digunakan"):
            df_rincian = data_input.T.reset_index()
            df_rincian.columns = ["Fitur", "Nilai"]
            st.dataframe(df_rincian, use_container_width=True, hide_index=True)
