import streamlit as st
import pandas as pd
import numpy as np

# 1. KONFIGURASI HALAMAN
st.set_page_config(
    page_title="Dashboard Evaluasi Prioritas OMC",
    layout="wide"
)

# 2. CSS ADAPTIF UNTUK LIGHT MODE & DARK MODE
st.markdown("""
<style>
div[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.25);
    padding: 14px 16px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricValue"] {
    color: var(--text-color) !important;
}
</style>
""", unsafe_allow_html=True)

# 3. FUNGSI MUAT DATA & HITUNG SKOR OMC
@st.cache_data
def load_and_score_data():
    # Sesuaikan path file dengan folder proyekmu
    df = pd.read_csv("Data_Master_Provinsi_1996_2025.csv")

    # Contoh filter tanggal/bulan evaluasi terbaru (sesuaikan jika pakai input tanggal)
    if "Tanggal" in df.columns:
        df["Tanggal"] = pd.to_datetime(df["Tanggal"])
        target_date = df["Tanggal"].max()
        df_eval = df[df["Tanggal"] == target_date].copy()
        tgl_str = target_date.strftime("%d %B %Y")
    else:
        df_eval = df.copy()
        tgl_str = "06 December 2026"

    # Pastikan kolom SPI_3 dan Nino34 tersedia (fallback jika nama kolom berbeda)
    if "SPI_3" not in df_eval.columns:
        df_eval["SPI_3"] = df_eval.get("SPI3", 0.0)
    if "Nino34" not in df_eval.columns:
        df_eval["Nino34"] = df_eval.get("ENSO", -0.35)

    # --- NORMALISASI KOMPONEN ATMOSFER (0 - 100) ---
    # RH 850 hPa: ideal >= 70% hingga 100%
    skor_rh = np.clip((df_eval["RH850"] - 50) / (95 - 50) * 100, 0, 100)
    # Lifted Index (LI): semakin negatif semakin labil (ideal <= -2 sampai -6)
    skor_li = np.clip((-df_eval["LI"]) / 6.0 * 100, 0, 100)
    # Tutupan Awan (%):
    awan_col = "Tutupan_Awan" if "Tutupan_Awan" in df_eval.columns else None
    skor_awan = np.clip(df_eval[awan_col], 0, 100) if awan_col else 75.0

    skor_atmosfer = (0.45 * skor_rh) + (0.35 * skor_li) + (0.20 * skor_awan)

    # --- NORMALISASI KOMPONEN KEBUTUHAN KEKERINGAN (HTH & SPI) ---
    # HTH: skala sensitif 0 - 14 hari agar HTH 1-5 hari langsung menaikkan skor
    skor_hth = np.clip((df_eval["HTH"] / 14.0) * 100, 0, 100)
    # SPI-3: semakin negatif semakin butuh hujan (-2.0 = 100, 0.0 = 40, +2.0 = 0)
    skor_spi = np.clip(((-df_eval["SPI_3"] + 1.0) / 3.0) * 100, 0, 100)

    skor_kebutuhan = (0.55 * skor_hth) + (0.45 * skor_spi)

    # --- GABUNGAN SKOR AKHIR (55% Kesiapan Atmosfer + 45% Kebutuhan Hujan) ---
    df_eval["Skor_OMC"] = (0.55 * skor_atmosfer + 0.45 * skor_kebutuhan).round(1)

    # Kategori Rekomendasi
    def tentukan_rekomendasi(skor):
        if skor >= 70:
            return "EKSEKUSI (Prioritas 1)"
        elif skor >= 60:
            return "LANJUT (Prioritas 2)"
        elif skor >= 45:
            return "MONITORING (Prioritas 3)"
        else:
            return "TUNDA (Prioritas 4)"

    df_eval["Rekomendasi"] = df_eval["Skor_OMC"].apply(tentukan_rekomendasi)

    # Label Status ENSO
    def label_enso(val):
        if val >= 0.5:
            return f"{val:+.2f} (El Niño)"
        elif val <= -0.5:
            return f"{val:+.2f} (La Niña)"
        else:
            return f"{val:+.2f} (Netral)"

    df_eval["Status_ENSO"] = df_eval["Nino34"].apply(label_enso)

    # Urutkan dari skor tertinggi
    df_eval = df_eval.sort_values(by="Skor_OMC", ascending=False).reset_index(drop=True)
    return df_eval, tgl_str

df_ranking, target_tanggal = load_and_score_data()

# 4. SIDEBAR FILTER KAWASAN
st.sidebar.header("Filter Evaluasi OMC")
daftar_kawasan = ["Semua Kawasan"]
if "Kawasan" in df_ranking.columns:
    daftar_kawasan += sorted(df_ranking["Kawasan"].dropna().unique().tolist())

kawasan_pilih = st.sidebar.selectbox("Pilih Kawasan:", daftar_kawasan)

if kawasan_pilih != "Semua Kawasan" and "Kawasan" in df_ranking.columns:
    df_view = df_ranking[df_ranking["Kawasan"] == kawasan_pilih].copy()
else:
    df_view = df_ranking.copy()

# 5. HEADER & KARTU METRIK UTAMA
enso_global = df_view["Status_ENSO"].iloc[0] if not df_view.empty else "-0.35 (Netral)"
st.caption(
    f"Sumber Data: NOAA GFS & CHIRPS (38 Provinsi) | Target Evaluasi: **{target_tanggal}** | "
    f"Kawasan: **{kawasan_pilih}** | Indeks ENSO (Niño 3.4): **{enso_global}**"
)

top_prov = df_view.iloc[0]
rata_skor = df_view["Skor_OMC"].mean()
rata_rh = df_view["RH850"].mean()
min_li = df_view["LI"].min()
rata_spi = df_view["SPI_3"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric(
        label=f"Skor OMC ({kawasan_pilih})",
        value=f"{rata_skor:.1f}/100",
        delta=top_prov["Rekomendasi"].split(" ")[0]
    )
with col2:
    st.metric(
        label="RH 850 hPa Rata-rata",
        value=f"{rata_rh:.0f}%",
        delta="Target ≥ 70%"
    )
with col3:
    st.metric(
        label="Lifted Index Min",
        value=f"{min_li:.1f} °C",
        delta="Konvektif < -2°C"
    )
with col4:
    st.metric(
        label="Skor SPI-3 Rata-rata",
        value=f"{rata_spi:+.2f}",
        delta="Defisit jika < 0"
    )
with col5:
    st.metric(
        label="Prioritas #1 Kawasan",
        value=str(top_prov["Provinsi"]),
        delta=f"Skor {top_prov['Skor_OMC']:.1f}/100"
    )

# 6. BANNER REKOMENDASI OPERASI
st.warning(
    f"**Rekomendasi Operasi ({top_prov['Provinsi']} — {target_tanggal}):** "
    f"**{top_prov['Rekomendasi']}** | RH 850 hPa {top_prov['RH850']:.1f}%, "
    f"LI {top_prov['LI']:.1f}°C, HTH {int(top_prov['HTH'])} hari, SPI-3 {top_prov['SPI_3']:+.2f}."
)

st.divider()

# 7. TABEL PERINGKAT PRIORITAS (TERMASUK SPI & ENSO)
st.subheader("🏆 Peringkat Prioritas & Rekomendasi Start-Off (38 Prov)")

kolom_tampil = [
    "Provinsi",
    "Skor_OMC",
    "Rekomendasi",
    "RH850",
    "LI",
    "HTH",
    "SPI_3",
    "Status_ENSO"
]

st.dataframe(
    df_view[kolom_tampil],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Provinsi": st.column_config.TextColumn("Provinsi"),
        "Skor_OMC": st.column_config.NumberColumn("Skor", format="%.1f"),
        "Rekomendasi": st.column_config.TextColumn("Rekomendasi"),
        "RH850": st.column_config.NumberColumn("RH850 (%)", format="%.1f"),
        "LI": st.column_config.NumberColumn("LI (°C)", format="%.1f"),
        "HTH": st.column_config.NumberColumn("HTH (Hari)", format="%d"),
        "SPI_3": st.column_config.NumberColumn("Skor SPI-3", format="%+.2f"),
        "Status_ENSO": st.column_config.TextColumn("ENSO (Niño 3.4)")
    }
)
