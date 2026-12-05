import os
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA VISUAL ADAPTIF (LIGHT & DARK MODE)
# ==============================================================================
st.set_page_config(
    page_title="DSS Prioritas & Start-Off OMC Harian (GFS)",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.35);
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] > div,
    div[data-testid="stMetricValue"] > div {
        color: var(--text-color) !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. METADATA 38 PROVINSI & KOORDINAT REPRESENTATIF
# ==============================================================================
PROVINSI_META = [
    ("Aceh", "Sumatera", 4.6951, 96.7494),
    ("Sumatera Utara", "Sumatera", 2.1154, 99.5451),
    ("Sumatera Barat", "Sumatera", -0.7399, 100.8000),
    ("Riau", "Sumatera", 0.2933, 101.7068),
    ("Jambi", "Sumatera", -1.6101, 103.6131),
    ("Sumatera Selatan", "Sumatera", -3.3194, 103.9144),
    ("Bengkulu", "Sumatera", -3.5778, 102.3464),
    ("Lampung", "Sumatera", -4.5586, 105.4068),
    ("Kepulauan Bangka Belitung", "Sumatera", -2.7411, 106.4406),
    ("Kepulauan Riau", "Sumatera", 3.9457, 108.1429),
    ("DKI Jakarta", "Jawa", -6.2088, 106.8456),
    ("Jawa Barat", "Jawa", -6.9175, 107.6191),
    ("Jawa Tengah", "Jawa", -7.1510, 110.1403),
    ("DI Yogyakarta", "Jawa", -7.7956, 110.3695),
    ("Jawa Timur", "Jawa", -7.5361, 112.2384),
    ("Banten", "Jawa", -6.4058, 106.0640),
    ("Bali", "Bali & Nusa Tenggara", -8.4095, 115.1889),
    ("Nusa Tenggara Barat", "Bali & Nusa Tenggara", -8.6529, 117.3616),
    ("Nusa Tenggara Timur", "Bali & Nusa Tenggara", -8.6574, 121.0794),
    ("Kalimantan Barat", "Kalimantan", -0.2788, 111.4753),
    ("Kalimantan Tengah", "Kalimantan", -1.6815, 113.3824),
    ("Kalimantan Selatan", "Kalimantan", -3.0926, 115.2838),
    ("Kalimantan Timur", "Kalimantan", 0.5387, 116.4194),
    ("Kalimantan Utara", "Kalimantan", 3.0731, 116.0414),
    ("Sulawesi Utara", "Sulawesi", 0.6247, 123.9750),
    ("Sulawesi Tengah", "Sulawesi", -1.4300, 121.4456),
    ("Sulawesi Selatan", "Sulawesi", -3.6688, 119.9741),
    ("Sulawesi Tenggara", "Sulawesi", -4.1449, 122.1746),
    ("Gorontalo", "Sulawesi", 0.6999, 122.4467),
    ("Sulawesi Barat", "Sulawesi", -2.8441, 119.2321),
    ("Maluku", "Maluku & Papua", -3.2385, 130.1453),
    ("Maluku Utara", "Maluku & Papua", 1.5709, 127.8088),
    ("Papua Barat", "Maluku & Papua", -1.3361, 133.1747),
    ("Papua Barat Daya", "Maluku & Papua", -0.8762, 131.2558),
    ("Papua", "Maluku & Papua", -2.5337, 140.7181),
    ("Papua Tengah", "Maluku & Papua", -3.3667, 135.5000),
    ("Papua Pegunungan", "Maluku & Papua", -4.0833, 138.9500),
    ("Papua Selatan", "Maluku & Papua", -8.4932, 140.4018),
]

NAMA_PROV_GEOJSON_MAP = {
    "Jakarta Raya": "DKI Jakarta",
    "Yogyakarta": "DI Yogyakarta",
    "Bangka Belitung": "Kepulauan Bangka Belitung",
    "Irian Jaya Barat": "Papua Barat",
}

@st.cache_data
def load_geojson():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    kandidat_path = [
        os.path.join(base_dir, "data", "Indonesia_Provinsi_Clean.geojson"),
        os.path.join(base_dir, "Indonesia_Provinsi_Clean.geojson"),
        "data/Indonesia_Provinsi_Clean.geojson",
        "Indonesia_Provinsi_Clean.geojson",
    ]
    geojson_path = next((p for p in kandidat_path if os.path.exists(p)), None)
    if geojson_path is None:
        st.error(f"File Indonesia_Provinsi_Clean.geojson tidak ditemukan. Isi folder: {os.listdir(base_dir)}")
        st.stop()

    gdf = gpd.read_file(geojson_path)
    col_nama = [c for c in gdf.columns if c.lower() in ["provinsi", "name_1", "wadmpr", "propinsi"]][0]
    gdf["Provinsi"] = gdf[col_nama].replace(NAMA_PROV_GEOJSON_MAP)
    return gdf

# ==============================================================================
# 3. PENGAMBILAN INDEKS ENSO (NOAA ONI / NINO 3.4) OTOMATIS
# ==============================================================================
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_enso_noaa():
    try:
        url = "https://psl.noaa.gov/data/correlation/oni.data"
        req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Indonesia/2.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            lines = resp.read().decode("utf-8").splitlines()

        latest_val = 0.0
        latest_period = "Terkini"
        bulan_nama = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]

        for line in lines:
            parts = line.strip().split()
            if len(parts) == 13 and parts[0].isdigit():
                yr = int(parts[0])
                if 2020 <= yr <= 2030:
                    for m_idx in range(12):
                        v = float(parts[m_idx + 1])
                        if v > -90.0:
                            latest_val = v
                            latest_period = f"{bulan_nama[m_idx]} {yr}"

        if latest_val >= 0.5:
            fase = "El Niño (Kering)"
        elif latest_val <= -0.5:
            fase = "La Niña (Basah)"
        else:
            fase = "Netral"
        return round(latest_val, 2), fase, latest_period
    except Exception:
        return 0.0, "Netral", "Terkini"

# ==============================================================================
# 4. PENGAMBILAN DATA OTOMATIS OPEN-METEO GFS (2 BATCH: 19 + 19 PROVINSI)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_gfs_all_provinces():
    hourly_vars = ",".join([
        "precipitation",
        "showers",
        "cloud_cover",
        "lifted_index",
        "relative_humidity_850hPa",
        "relative_humidity_700hPa",
        "wind_speed_850hPa",
        "relative_humidity_2m"
    ])

    raw_list = []
    for start_i in range(0, len(PROVINSI_META), 19):
        chunk = PROVINSI_META[start_i:start_i + 19]
        lats = ",".join(str(p[2]) for p in chunk)
        lons = ",".join(str(p[3]) for p in chunk)
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            f"&hourly={hourly_vars}"
            f"&past_days=30&forecast_days=7"
            f"&timezone=Asia%2FJakarta"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Indonesia/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            part = json.loads(resp.read().decode("utf-8"))
            raw_list.extend(part if isinstance(part, list) else [part])
        if start_i == 0:
            time.sleep(1.0)

    wib_now = datetime.now(timezone(timedelta(hours=7))).date()
    all_daily = []

    for idx, item in enumerate(raw_list):
        prov, pulau, lat, lon = PROVINSI_META[idx]
        h = item["hourly"]
        df_h = pd.DataFrame({
            "time": pd.to_datetime(h["time"]),
            "precip": h["precipitation"],
            "showers": h["showers"],
            "cloud": h["cloud_cover"],
            "li": h["lifted_index"],
            "rh850": h["relative_humidity_850hPa"],
            "rh700": h["relative_humidity_700hPa"],
            "wind850": h["wind_speed_850hPa"],
            "rh2m": h["relative_humidity_2m"],
        })
        df_h["Tanggal"] = df_h["time"].dt.date

        daily = df_h.groupby("Tanggal", as_index=False).agg(
            CH_Harian_mm=("precip", "sum"),
            Showers_mm=("showers", "sum"),
            Tutupan_Awan_Pct=("cloud", "mean"),
            Lifted_Index_C=("li", "min"),
            RH_850_Pct=("rh850", "mean"),
            RH_700_Pct=("rh700", "mean"),
            Angin_850_kmj=("wind850", "mean"),
            RH_2m_Pct=("rh2m", "mean"),
        ).sort_values("Tanggal").reset_index(drop=True)

        cdd_list = []
        streak = 0
        for ch in daily["CH_Harian_mm"]:
            streak = streak + 1 if ch < 1.0 else 0
            cdd_list.append(streak)
        daily["CDD_Berjalan_Hari"] = cdd_list

        # Indeks SPI-1 (Akumulasi 30 hari berjalan terstandarisasi)
        roll_30 = daily["CH_Harian_mm"].rolling(30, min_periods=7).sum()
        cbrt_30 = np.cbrt(roll_30.clip(lower=0))
        mean_r = cbrt_30.mean()
        std_r = cbrt_30.std() if cbrt_30.std() > 1e-3 else 1.0
        daily["SPI_1"] = np.round(((cbrt_30 - mean_r) / std_r).clip(-3.0, 3.0), 2)

        daily["Provinsi"] = prov
        daily["Pulau"] = pulau
        daily["Jenis"] = np.where(daily["Tanggal"] < wib_now, "Historis 30 Hari", "Prakiraan 7 Hari")
        all_daily.append(daily)

    return pd.concat(all_daily, ignore_index=True), wib_now

# ==============================================================================
# 5. PERHITUNGAN SKOR KELAYAKAN & PRIORITAS OMC HARIAN (DROUGHT-FIRST + ENSO)
# ==============================================================================
def batas(x):
    return np.clip(x, 0.0, 1.0)

def hitung_skor_omc(df, oni_val, w_kering, w_awan, w_li, w_rh_lapisan, w_angin):
    d = df.copy()

    # 1. Sub-skor Kekeringan + SPI-1 + ENSO (skala 0-100, default porsi 40 poin)
    p_hth = 18.0 * batas(d["CDD_Berjalan_Hari"] / 21.0)
    p_spi = 15.0 * batas((-d["SPI_1"]) / 2.0)
    p_enso = 7.0 * batas((oni_val + 0.5) / 2.0)
    sub_kekeringan = ((p_hth + p_spi + p_enso) / 40.0) * 100.0

    # 2. Sub-skor Awan, Showers & Hujan ala DSS v1 (skala 0-100, default porsi 15 poin)
    p_gfs = (
        6.0 * np.minimum(d["Tutupan_Awan_Pct"] / 100.0, 1.0) +
        6.0 * np.minimum(d["Showers_mm"] / 10.0, 1.0) +
        3.0 * np.minimum(d["CH_Harian_mm"] / 20.0, 1.0)
    )
    sub_awan = (p_gfs / 15.0) * 100.0

    # 3. Sub-skor Lifted Index (skala 0-100, default porsi 12 poin)
    sub_li = batas((2.0 - d["Lifted_Index_C"]) / 6.0) * 100.0

    # 4. Sub-skor RH 850 & RH 700 terpisah ala DSS v1 (skala 0-100, default porsi 24 poin)
    p_rh850 = 12.0 * batas((d["RH_850_Pct"] - 40.0) / 45.0)
    p_rh700 = 12.0 * batas((d["RH_700_Pct"] - 35.0) / 45.0)
    sub_rh = ((p_rh850 + p_rh700) / 24.0) * 100.0

    # 5. Sub-skor Angin 850 hPa Kurva Trapesium ala DSS v1 (skala 0-100, default porsi 9 poin)
    v = d["Angin_850_kmj"]
    angin_norm = np.select(
        [
            (v <= 5.0) | (v >= 50.0),
            (v > 5.0) & (v < 10.0),
            (v >= 10.0) & (v <= 25.0),
            (v > 25.0) & (v < 50.0)
        ],
        [
            0.0,
            (v - 5.0) / 5.0,
            1.0,
            (50.0 - v) / 25.0
        ],
        default=0.0
    )
    sub_angin = angin_norm * 100.0

    # Gabungan tertimbang sesuai slider sidebar (default: 40, 15, 12, 24, 9 -> total 100)
    total_w = max(w_kering + w_awan + w_li + w_rh_lapisan + w_angin, 1e-6)
    skor = (
        w_kering * sub_kekeringan +
        w_awan * sub_awan +
        w_li * sub_li +
        w_rh_lapisan * sub_rh +
        w_angin * sub_angin
    ) / total_w

    d["Skor_OMC"] = np.round(skor, 1)
    d["Sub_Kekeringan"] = np.round(sub_kekeringan, 1)
    d["Sub_Awan"] = np.round(sub_awan, 1)
    d["Sub_Labilitas"] = np.round(sub_li, 1)
    d["Sub_RH_Lapisan"] = np.round(sub_rh, 1)
    d["Sub_Angin"] = np.round(sub_angin, 1)

    d["Status_Operasi"] = np.select(
        [d["Skor_OMC"] >= 75, d["Skor_OMC"] >= 60, d["Skor_OMC"] >= 45],
        ["START (Prioritas 1)", "LANJUT (Prioritas 2)", "MONITORING (Prioritas 3)"],
        default="OFF / Non-Prioritas"
    )
    return d

# ==============================================================================
# 6. SIDEBAR KONTROL & FILTER
# ==============================================================================
with st.sidebar:
    st.title("🌦️ DSS Operasional OMC")
    st.caption("Integrasi Kebutuhan Kekeringan (HTH, SPI, ENSO) & Prakiraan Atmosfer Harian NOAA GFS")

    if st.button("🔄 Perbarui Data GFS & ENSO", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Menarik data atmosfer 38 provinsi & indeks ENSO NOAA..."):
        try:
            df_raw, wib_today = fetch_gfs_all_provinces()
            oni_val, enso_fase, enso_period = fetch_enso_noaa()
        except Exception as e:
            st.error(f"Gagal mengambil data Open-Meteo GFS: {e}")
            st.info("Tunggu 1 menit lalu muat ulang halaman jika terkena batas kecepatan API gratis.")
            st.stop()

    st.subheader("1. Filter Wilayah & Tanggal")
    pulau_opts = ["Seluruh Indonesia", "Sumatera", "Jawa", "Bali & Nusa Tenggara", "Kalimantan", "Sulawesi", "Maluku & Papua"]
    sel_pulau = st.selectbox("Kawasan / Pulau:", pulau_opts, index=0)

    df_area = df_raw if sel_pulau == "Seluruh Indonesia" else df_raw[df_raw["Pulau"] == sel_pulau]
    prov_list = sorted(df_area["Provinsi"].unique())
    sel_prov = st.selectbox("Provinsi Fokus Grafik Harian:", prov_list, index=0)

    tgl_prakiraan = sorted(df_raw[df_raw["Tanggal"] >= wib_today]["Tanggal"].unique())
    sel_tgl = st.selectbox(
        "Tanggal Target Operasi (H s.d. H+6):",
        tgl_prakiraan,
        format_func=lambda x: f"{x.strftime('%d %b %Y')} ({'Hari Ini' if x == wib_today else f'H+{(x - wib_today).days}'})"
    )

    st.subheader("2. Layer & Tampilan Peta")
    map_var = st.selectbox(
        "Parameter Warna Peta:",
        [
            "Skor_OMC",
            "SPI_1",
            "CDD_Berjalan_Hari",
            "RH_850_Pct",
            "RH_700_Pct",
            "Lifted_Index_C",
            "Tutupan_Awan_Pct",
            "CH_Harian_mm"
        ],
        format_func=lambda k: {
            "Skor_OMC": "Skor Kelayakan & Prioritas OMC (0–100)",
            "SPI_1": "Indeks Kekeringan SPI-1 (30-Harian)",
            "CDD_Berjalan_Hari": "Hari Tanpa Hujan / HTH (Hari)",
            "RH_850_Pct": "Kelembapan Udara 850 hPa (%)",
            "RH_700_Pct": "Kelembapan Udara 700 hPa (%)",
            "Lifted_Index_C": "Ketidakstabilan Lifted Index (°C)",
            "Tutupan_Awan_Pct": "Tutupan Awan Target (%)",
            "CH_Harian_mm": "Prakiraan Curah Hujan Harian (mm)"
        }[k]
    )

    show_map_labels = st.checkbox("Tampilkan Label Nama Wilayah di Peta", value=(sel_pulau != "Seluruh Indonesia"))
    if show_map_labels:
        show_map_values = st.checkbox("Sertakan Nilai Angka pada Label Peta", value=True)
    else:
        show_map_values = False
    highlight_focus = st.checkbox("Sorot Batas Provinsi Fokus di Peta", value=True)

    st.subheader("3. Uji Sensitivitas Bobot (%)")
    w_kering = st.slider("Kebutuhan Kekeringan (HTH, SPI, ENSO)", 0, 70, 45, 5)
    w_awan = st.slider("Tutupan Awan & Showers", 0, 50, 20, 5)
    w_li = st.slider("Labilitas Atmosfer (Lifted Index)", 0, 50, 15, 5)
    w_rh = st.slider("Kelembapan 850 & 700 hPa", 0, 50, 12, 5)
    w_angin = st.slider("Stabilitas Angin 850 hPa", 0, 30, 8, 5)

df_scored = hitung_skor_omc(df_raw, oni_val, w_kering, w_awan, w_li, w_rh, w_angin)
df_hari_ini = df_scored[df_scored["Tanggal"] == sel_tgl].copy()
if sel_pulau != "Seluruh Indonesia":
    df_hari_ini = df_hari_ini[df_hari_ini["Pulau"] == sel_pulau]

df_hari_ini = df_hari_ini.sort_values(["Skor_OMC", "CDD_Berjalan_Hari"], ascending=[False, False]).reset_index(drop=True)
df_hari_ini["Peringkat"] = df_hari_ini.index + 1

# ==============================================================================
# 7. HEADER & RINGKASAN EKSEKUTIF (TERMASUK SKOR SPI & ENSO)
# ==============================================================================
st.title("🛰️ Sistem Pendukung Keputusan (DSS) Prioritas & Start-Off OMC Harian")
st.caption(
    f"Sumber Data Otomatis: Model Numerik NOAA GFS & Indeks ONI NOAA (38 Provinsi) | "
    f"Target Evaluasi: **{sel_tgl.strftime('%d %B %Y')}** | Kawasan: **{sel_pulau}**"
)

row_fokus = df_scored[(df_scored["Provinsi"] == sel_prov) & (df_scored["Tanggal"] == sel_tgl)].iloc[0]
top_prov = df_hari_ini.iloc[0]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(f"Skor OMC ({sel_prov})", f"{row_fokus['Skor_OMC']}/100", row_fokus["Status_Operasi"])
c2.metric("Indeks SPI-1 & HTH", f"SPI {row_fokus['SPI_1']:+.2f}", f"HTH {int(row_fokus['CDD_Berjalan_Hari'])} Hari")
c3.metric(f"Indeks ENSO ({enso_period})", f"ONI {oni_val:+.2f}°C", enso_fase)
c4.metric("RH 850 / 700 hPa", f"{row_fokus['RH_850_Pct']:.0f}% / {row_fokus['RH_700_Pct']:.0f}%", "Target ≥ 70%")
c5.metric("Lifted Index / Awan", f"{row_fokus['Lifted_Index_C']:.1f}°C", f"Awan {row_fokus['Tutupan_Awan_Pct']:.0f}%")
c6.metric("Prioritas #1 Kawasan", top_prov["Provinsi"], f"Skor {top_prov['Skor_OMC']}/100")

if row_fokus["Skor_OMC"] >= 75:
    st.success(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Defisit kekeringan tinggi (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}, ENSO {enso_fase}) "
        f"bertemu dengan atmosfer konvektif lembap (RH 850 hPa {row_fokus['RH_850_Pct']:.0f}%, LI {row_fokus['Lifted_Index_C']:.1f}°C)."
    )
elif row_fokus["Skor_OMC"] >= 60:
    st.info(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Potensi awan konvektif cukup memadai (Tutupan awan {row_fokus['Tutupan_Awan_Pct']:.0f}%, SPI-1 {row_fokus['SPI_1']:+.2f}). "
        f"Siapkan armada penyemaian sambil memantau citra satelit/radar cuaca terkini."
    )
elif row_fokus["Skor_OMC"] >= 45:
    st.warning(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Kesiapan atmosfer atau urgensi kekeringan masih moderat (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}). "
        f"Disarankan pemantauan perkembangan awan lokal sebelum sortie penerbangan."
    )
else:
    st.error(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Wilayah dalam kondisi basah/normal (SPI-1 {row_fokus['SPI_1']:+.2f}, HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari) atau tidak tersedia awan target."
    )

st.divider()

# ==============================================================================
# 8. PETA SEBARAN SPASIAL & TABEL PERINGKAT HARIAN
# ==============================================================================
col_map, col_rank = st.columns([1.45, 1.05])

with col_map:
    st.subheader(f"🗺️ Peta Spasial {sel_pulau} — {sel_tgl.strftime('%d %b %Y')}")
    gdf = load_geojson()
    gdf_plot = gdf.merge(df_hari_ini, on="Provinsi", how="inner")

    fig_map, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    fig_map.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    gdf.plot(ax=ax, color="#1c2128", edgecolor="#30363d", linewidth=0.5)

    cmap_dict = {
        "Skor_OMC": ("YlOrRd", 20, 90, "Skor Kelayakan OMC (0–100)"),
        "SPI_1": ("RdYlBu", -2.5, 2.5, "Indeks SPI-1 (Merah = Kering, Biru = Basah)"),
        "CDD_Berjalan_Hari": ("OrRd", 0, 20, "Hari Tanpa Hujan / HTH (Hari)"),
        "RH_850_Pct": ("YlGnBu", 45, 95, "RH 850 hPa (%)"),
        "RH_700_Pct": ("YlGnBu", 35, 95, "RH 700 hPa (%)"),
        "Lifted_Index_C": ("RdYlBu_r", -6, 4, "Lifted Index (°C)"),
        "Tutupan_Awan_Pct": ("Blues", 10, 100, "Tutupan Awan (%)"),
        "CH_Harian_mm": ("PuBuGn", 0, 30, "Curah Hujan Harian (mm)"),
    }
    cmap_name, vmin, vmax, cbar_label = cmap_dict[map_var]

    gdf_plot.plot(
        column=map_var,
        ax=ax,
        cmap=cmap_name,
        vmin=vmin,
        vmax=vmax,
        edgecolor="#ffffff",
        linewidth=0.7,
        legend=True,
        legend_kwds={"label": cbar_label, "orientation": "horizontal", "shrink": 0.65, "pad": 0.03}
    )

    if highlight_focus:
        gdf_focus = gdf_plot[gdf_plot["Provinsi"] == sel_prov]
        if not gdf_focus.empty:
            gdf_focus.boundary.plot(ax=ax, color="#00f5d4", linewidth=2.3, zorder=5)

    if show_map_labels:
        font_sz = 5.5 if sel_pulau == "Seluruh Indonesia" else 6.8
        for _, r in gdf_plot.iterrows():
            pt = r["geometry"].representative_point()
            if show_map_values:
                val_txt = f"{r[map_var]:.2f}" if map_var == "SPI_1" else (f"{r[map_var]:.1f}" if map_var in ["Lifted_Index_C", "CH_Harian_mm", "Skor_OMC"] else f"{r[map_var]:.0f}")
                label_str = f"{r['Provinsi']}\n({val_txt})"
            else:
                label_str = f"{r['Provinsi']}"

            ax.text(
                pt.x, pt.y, label_str,
                fontsize=font_sz, fontweight="bold", color="white", ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#0d1117", alpha=0.68, edgecolor="none")
            )

    prov_di_poligon = set(gdf_plot["Provinsi"])
    dob_belum_ada = df_hari_ini[~df_hari_ini["Provinsi"].isin(prov_di_poligon)]
    if not dob_belum_ada.empty:
        meta_df = pd.DataFrame(PROVINSI_META, columns=["Provinsi", "Pulau", "lat", "lon"])
        dob_pts = dob_belum_ada.merge(meta_df, on="Provinsi")
        ax.scatter(
            dob_pts["lon"], dob_pts["lat"],
            c=dob_pts[map_var], cmap=cmap_name, vmin=vmin, vmax=vmax,
            s=95, edgecolors="white", linewidths=1.2, zorder=7
        )
        if show_map_labels:
            for _, r in dob_pts.iterrows():
                val_txt = f"{r[map_var]:.2f}" if map_var == "SPI_1" else (f"{r[map_var]:.1f}" if map_var in ["Lifted_Index_C", "CH_Harian_mm", "Skor_OMC"] else f"{r[map_var]:.0f}")
                lbl = f"{r['Provinsi']}\n({val_txt})" if show_map_values else r["Provinsi"]
                ax.text(
                    r["lon"], r["lat"] + 0.35, lbl,
                    fontsize=5.8, fontweight="bold", color="#ffd166", ha="center", va="bottom", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#0d1117", alpha=0.75, edgecolor="none")
                )

    minx, miny, maxx, maxy = gdf_plot.total_bounds
    pad_x = max((maxx - minx) * 0.12, 1.0)
    pad_y = max((maxy - miny) * 0.15, 1.0)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_axis_off()

    cbar = fig_map.axes[-1]
    cbar.xaxis.label.set_color("white")
    cbar.tick_params(colors="white", labelsize=8)

    st.pyplot(fig_map, use_container_width=True)
    plt.close(fig_map)

with col_rank:
    st.subheader("🏆 Peringkat Prioritas & Rekomendasi Start-Off (38 Prov)")
    tampil_cols = ["Peringkat", "Provinsi", "Skor_OMC", "Status_Operasi", "CDD_Berjalan_Hari", "SPI_1", "RH_850_Pct", "Lifted_Index_C"]
    df_disp = df_hari_ini[tampil_cols].rename(columns={
        "Peringkat": "#",
        "Skor_OMC": "Skor",
        "Status_Operasi": "Rekomendasi",
        "CDD_Berjalan_Hari": "HTH (Hr)",
        "SPI_1": "SPI-1",
        "RH_850_Pct": "RH850 (%)",
        "Lifted_Index_C": "LI (°C)"
    })
    df_disp["RH850 (%)"] = df_disp["RH850 (%)"].round(1)
    st.dataframe(df_disp, use_container_width=True, hide_index=True, height=340)

    csv_dl = df_hari_ini.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Unduh Laporan Operasi OMC ({sel_tgl.strftime('%d-%m-%Y')}).CSV",
        data=csv_dl,
        file_name=f"Rekomendasi_OMC_{sel_pulau.replace(' ', '_')}_{sel_tgl}.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

# ==============================================================================
# 9. GRAFIK PRAKIRAAN HARIAN 7 HARI KE DEPAN & PROFIL SUB-SKOR PROVINSI FOKUS
# ==============================================================================
st.subheader(f"📈 Dinamika Atmosfer & Profil Kelayakan OMC — {sel_prov}")

df_prov_7d = df_scored[(df_scored["Provinsi"] == sel_prov) & (df_scored["Tanggal"] >= wib_today)].copy()
df_prov_7d["Tgl_Str"] = pd.to_datetime(df_prov_7d["Tanggal"]).dt.strftime("%d %b")

g1, g2, g3 = st.columns([1.15, 1.15, 0.9])

with g1:
    fig_skor = make_subplots(specs=[[{"secondary_y": True}]])
    fig_skor.add_trace(
        go.Bar(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["CH_Harian_mm"],
            name="Prakiraan Hujan (mm)", marker_color="rgba(56, 189, 248, 0.45)"
        ),
        secondary_y=True
    )
    fig_skor.add_trace(
        go.Scatter(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["Skor_OMC"],
            name="Skor Kelayakan OMC", mode="lines+markers+text",
            text=df_prov_7d["Skor_OMC"], textposition="top center",
            line=dict(color="#f97316", width=3), marker=dict(size=8)
        ),
        secondary_y=False
    )
    fig_skor.add_hline(y=75, line_dash="dash", line_color="#22c55e", annotation_text="START (75)")
    fig_skor.add_hline(y=60, line_dash="dot", line_color="#eab308", annotation_text="LANJUT (60)")
    fig_skor.update_layout(
        title=dict(text="Tren Skor OMC vs Hujan (7 Hari)", y=0.96, x=0, xanchor="left"),
        template="plotly_dark",
        height=400,
        margin=dict(l=15, r=15, t=80, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig_skor.update_yaxes(title_text="Skor (0–100)", range=[0, 108], secondary_y=False)
    fig_skor.update_yaxes(title_text="Hujan (mm)", secondary_y=True)
    st.plotly_chart(fig_skor, use_container_width=True)

with g2:
    fig_atm = make_subplots(specs=[[{"secondary_y": True}]])
    fig_atm.add_trace(
        go.Scatter(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["RH_850_Pct"],
            name="RH 850 hPa (%)", mode="lines+markers", line=dict(color="#38bdf8", width=2.5)
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["RH_700_Pct"],
            name="RH 700 hPa (%)", mode="lines+markers", line=dict(color="#818cf8", width=2.5)
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["Tutupan_Awan_Pct"],
            name="Awan (%)", mode="lines+markers", line=dict(color="#94a3b8", dash="dot")
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_prov_7d["Tgl_Str"], y=df_prov_7d["Lifted_Index_C"],
            name="Lifted Index (°C)", mode="lines+markers", line=dict(color="#f43f5e", width=2.5)
        ),
        secondary_y=True
    )
    fig_atm.update_layout(
        title=dict(text="Kelembapan Lapisan & Lifted Index", y=0.96, x=0, xanchor="left"),
        template="plotly_dark",
        height=400,
        margin=dict(l=15, r=15, t=80, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig_atm.update_yaxes(title_text="RH / Awan (%)", range=[0, 105], secondary_y=False)
    fig_atm.update_yaxes(title_text="Lifted Index (°C)", secondary_y=True)
    st.plotly_chart(fig_atm, use_container_width=True)

with g3:
    kategori_radar = ["Kekeringan & ENSO", "Tutupan Awan", "Labilitas (LI)", "RH 850/700", "Angin 850"]
    nilai_radar = [
        row_fokus["Sub_Kekeringan"],
        row_fokus["Sub_Awan"],
        row_fokus["Sub_Labilitas"],
        row_fokus["Sub_RH_Lapisan"],
        row_fokus["Sub_Angin"]
    ]
    fig_radar = go.Figure(data=go.Scatterpolar(
        r=nilai_radar + [nilai_radar[0]],
        theta=kategori_radar + [kategori_radar[0]],
        fill="toself",
        fillcolor="rgba(249, 115, 22, 0.30)",
        line=dict(color="#f97316", width=2)
    ))
    fig_radar.update_layout(
        title=dict(text=f"Profil 5 Komponen ({sel_tgl.strftime('%d %b')})", y=0.96, x=0.5, xanchor="center"),
        template="plotly_dark",
        height=400,
        margin=dict(l=35, r=35, t=80, b=25),
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=8)))
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ==============================================================================
# 10. CATATAN METODOLOGI & VALIDASI AKADEMIK
# ==============================================================================
with st.expander("📘 Catatan Metodologi Ilmiah, Sumber Data & Kriteria Ambang Batas"):
    st.markdown(r"""
- **Integrasi Multi-Skala (Hulu ke Hilir):** Menggabungkan pemantauan kekeringan permukaan 30 hari terakhir (*Hari Tanpa Hujan / CDD*, *Indeks SPI-1* 30-harian terstandarisasi, dan indeks telekoneksi global **ONI / Niño 3.4 NOAA**) dengan parameter dinamika atmosfer vertikal 7 hari ke depan dari model cuaca numerik global **NOAA GFS (Open-Meteo API)** untuk **38 provinsi di Indonesia**.
- **Logika Prioritas Kekeringan (*Drought-First*):** Wilayah dengan defisit curah hujan ($\text{HTH} > 0$ dan $\text{SPI-1} < 0$) memperoleh prioritas utama, sedangkan wilayah yang sedang basah ($\text{HTH} = 0$ dan $\text{SPI-1} > +0{,}5$) otomatis diredam agar tidak mendahului wilayah kering.
- **Parameter Kesiapan Awan Target (*Seedability*):**
  - **RH 850 hPa & RH 700 hPa:** Merepresentasikan ketersediaan uap air pada lapisan dasar hingga tengah awan konvektif (~1,5–3 km).
  - **Lifted Index (LI):** Mengukur labilitas atmosfer; nilai negatif ($\text{LI} < -2^\circ\text{C}$) menandakan potensi pertumbuhan awan *Cumulus* target yang kuat.
  - **Angin 850 hPa:** Kecepatan angin $\le 25\text{ km/jam}$ menjaga agar bahan semai higroskopis (NaCl) tetap bertahan di dalam awan target.
- **Klasifikasi Keputusan Harian:** **START ($\ge 75$)** = Layak eksekusi penyemaian segera; **LANJUT ($60–74,9$)** = Siaga operasi / koordinasi armada; **MONITORING ($45–59,9$)** = Pantau pertumbuhan awan lokal; **OFF ($< 45$)** = Kondisi basah alami atau tidak tersedia awan target.
    """)
