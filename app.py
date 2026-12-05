import os
import re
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
    page_title="DSS Prioritas & Start-Off OMC Nasional (514 Kab/Kota)",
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
# 2. PEMETAAN PULAU & PEMUATAN GEOJSON KABUPATEN/KOTA (514 WILAYAH)
# ==============================================================================
NAMA_PROV_GEOJSON_MAP = {
    "Jakarta Raya": "DKI Jakarta",
    "Yogyakarta": "DI Yogyakarta",
    "Bangka Belitung": "Kepulauan Bangka Belitung",
    "Irian Jaya Barat": "Papua Barat",
}

PROVINSI_KE_PULAU = {
    "Aceh": "Sumatera", "Sumatera Utara": "Sumatera", "Sumatera Barat": "Sumatera",
    "Riau": "Sumatera", "Jambi": "Sumatera", "Sumatera Selatan": "Sumatera",
    "Bengkulu": "Sumatera", "Lampung": "Sumatera",
    "Kepulauan Bangka Belitung": "Sumatera", "Kepulauan Riau": "Sumatera",
    "DKI Jakarta": "Jawa", "Jawa Barat": "Jawa", "Jawa Tengah": "Jawa",
    "DI Yogyakarta": "Jawa", "Jawa Timur": "Jawa", "Banten": "Jawa",
    "Bali": "Bali & Nusa Tenggara", "Nusa Tenggara Barat": "Bali & Nusa Tenggara",
    "Nusa Tenggara Timur": "Bali & Nusa Tenggara",
    "Kalimantan Barat": "Kalimantan", "Kalimantan Tengah": "Kalimantan",
    "Kalimantan Selatan": "Kalimantan", "Kalimantan Timur": "Kalimantan",
    "Kalimantan Utara": "Kalimantan",
    "Sulawesi Utara": "Sulawesi", "Sulawesi Tengah": "Sulawesi",
    "Sulawesi Selatan": "Sulawesi", "Sulawesi Tenggara": "Sulawesi",
    "Gorontalo": "Sulawesi", "Sulawesi Barat": "Sulawesi",
    "Maluku": "Maluku & Papua", "Maluku Utara": "Maluku & Papua",
    "Papua Barat": "Maluku & Papua", "Papua Barat Daya": "Maluku & Papua",
    "Papua": "Maluku & Papua", "Papua Tengah": "Maluku & Papua",
    "Papua Pegunungan": "Maluku & Papua", "Papua Selatan": "Maluku & Papua",
}

@st.cache_data
def load_geojson_kabkota():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    kandidat_path = [
        os.path.join(base_dir, "data", "Indonesia_KabKota_Clean.geojson"),
        os.path.join(base_dir, "Indonesia_KabKota_Clean.geojson"),
        os.path.join(base_dir, "data", "Indonesia2.shp"),
        "data/Indonesia_KabKota_Clean.geojson",
    ]
    geojson_path = next((p for p in kandidat_path if os.path.exists(p)), None)
    if geojson_path is None:
        st.error(f"File 'Indonesia_KabKota_Clean.geojson' tidak ditemukan. Isi folder: {os.listdir(base_dir)}")
        st.stop()

    gdf = gpd.read_file(geojson_path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    kandidat_kab = [c for c in gdf.columns if c.lower() in ["kabkota", "wadmkk", "name_2", "kabupaten", "nm_dati2", "kota"]]
    kandidat_prov = [c for c in gdf.columns if c.lower() in ["provinsi", "wadmpr", "name_1", "propinsi", "nm_prov"]]

    gdf["KabKota"] = gdf[kandidat_kab[0]].astype(str).str.strip().apply(lambda s: re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s))
    gdf["Provinsi"] = (
        gdf[kandidat_prov[0]]
        .astype(str)
        .str.strip()
        .apply(lambda s: re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s))
        .replace(NAMA_PROV_GEOJSON_MAP)
    )
    gdf["Pulau"] = gdf["Provinsi"].map(PROVINSI_KE_PULAU).fillna("Maluku & Papua")

    gdf = gdf.dissolve(by=["Provinsi", "KabKota", "Pulau"], as_index=False)
    pts = gdf.geometry.representative_point()
    gdf["lat"] = pts.y.round(4)
    gdf["lon"] = pts.x.round(4)

    # Grid 0.50 derajat (~155 titik unik se-Indonesia -> cukup 2x request, bebas Error 429)
    gdf["grid_lat"] = (np.round(gdf["lat"] * 2.0) / 2.0).round(2)
    gdf["grid_lon"] = (np.round(gdf["lon"] * 2.0) / 2.0).round(2)
    return gdf

# ==============================================================================
# 4. PENGAMBILAN DATA GFS SELURUH INDONESIA VIA SMART GRID (CEPAT & HEMAT KUOTA)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_gfs_national_kabkota(meta_records_tuple, unique_grids_tuple):
    hourly_vars = ",".join([
        "precipitation", "showers", "cloud_cover", "lifted_index",
        "relative_humidity_850hPa", "relative_humidity_700hPa",
        "wind_speed_850hPa", "relative_humidity_2m"
    ])

    grids = list(unique_grids_tuple)
    raw_list = []

    # Tarik hanya grid unik 0.25° (~330 titik) dalam batch 50 titik per request
    for start_i in range(0, len(grids), 50):
        chunk = grids[start_i:start_i + 50]
        lats = ",".join(str(g[0]) for g in chunk)
        lons = ",".join(str(g[1]) for g in chunk)
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            f"&hourly={hourly_vars}&past_days=30&forecast_days=7&timezone=Asia%2FJakarta"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Nasional/2.0"})
        with urllib.request.urlopen(req, timeout=40) as resp:
            part = json.loads(resp.read().decode("utf-8"))
            raw_list.extend(part if isinstance(part, list) else [part])
        if start_i + 50 < len(grids):
            time.sleep(0.6)

    wib_now = datetime.now(timezone(timedelta(hours=7))).date()
    grid_daily_map = {}

    for idx, item in enumerate(raw_list):
        glat, glon = grids[idx]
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

        roll_30 = daily["CH_Harian_mm"].rolling(30, min_periods=7).sum()
        cbrt_30 = np.cbrt(roll_30.clip(lower=0))
        mean_r = cbrt_30.mean()
        std_r = cbrt_30.std() if cbrt_30.std() > 1e-3 else 1.0
        daily["SPI_1"] = np.round(((cbrt_30 - mean_r) / std_r).clip(-3.0, 3.0), 2)
        daily["Jenis"] = np.where(daily["Tanggal"] < wib_now, "Historis 30 Hari", "Prakiraan 7 Hari")
        grid_daily_map[(glat, glon)] = daily

    # Petakan hasil grid ke seluruh 514 Kabupaten/Kota
    all_kab_dfs = []
    for kab, prov, pulau, glat, glon in meta_records_tuple:
        d_copy = grid_daily_map[(glat, glon)].copy()
        d_copy["KabKota"] = kab
        d_copy["Provinsi"] = prov
        d_copy["Pulau"] = pulau
        all_kab_dfs.append(d_copy)

    return pd.concat(all_kab_dfs, ignore_index=True), wib_now@st.cache_data(ttl=21600, show_spinner=False)
def fetch_gfs_national_kabkota(meta_records_tuple, unique_grids_tuple):
    hourly_vars = ",".join([
        "precipitation", "showers", "cloud_cover", "lifted_index",
        "relative_humidity_850hPa", "relative_humidity_700hPa",
        "wind_speed_850hPa", "relative_humidity_2m"
    ])

    grids = list(unique_grids_tuple)
    raw_list = []

    # Cukup 2 batch (80 titik per batch) dengan past_days=14 agar bobot API sangat ringan
    for start_i in range(0, len(grids), 80):
        chunk = grids[start_i:start_i + 80]
        lats = ",".join(str(g[0]) for g in chunk)
        lons = ",".join(str(g[1]) for g in chunk)
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            f"&hourly={hourly_vars}&past_days=14&forecast_days=7&timezone=Asia%2FJakarta"
        )

        # Coba hingga 3 kali dengan jeda bertahap jika kena HTTP 429
        part = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Nasional/3.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    part = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as err:
                if "429" in str(err) and attempt < 2:
                    time.sleep(15 * (attempt + 1))
                else:
                    raise err

        raw_list.extend(part if isinstance(part, list) else [part])
        if start_i + 80 < len(grids):
            time.sleep(2.5)

    wib_now = datetime.now(timezone(timedelta(hours=7))).date()
    grid_daily_map = {}

    for idx, item in enumerate(raw_list):
        glat, glon = grids[idx]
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

        # Indeks SPI jangka pendek (akumulasi 14 hari berjalan terstandarisasi)
        roll_14 = daily["CH_Harian_mm"].rolling(14, min_periods=5).sum()
        cbrt_14 = np.cbrt(roll_14.clip(lower=0))
        mean_r = cbrt_14.mean()
        std_r = cbrt_14.std() if cbrt_14.std() > 1e-3 else 1.0
        daily["SPI_1"] = np.round(((cbrt_14 - mean_r) / std_r).clip(-3.0, 3.0), 2)
        daily["Jenis"] = np.where(daily["Tanggal"] < wib_now, "Historis 14 Hari", "Prakiraan 7 Hari")
        grid_daily_map[(glat, glon)] = daily

    all_kab_dfs = []
    for kab, prov, pulau, glat, glon in meta_records_tuple:
        d_copy = grid_daily_map[(glat, glon)].copy()
        d_copy["KabKota"] = kab
        d_copy["Provinsi"] = prov
        d_copy["Pulau"] = pulau
        all_kab_dfs.append(d_copy)

    return pd.concat(all_kab_dfs, ignore_index=True), wib_now

# ==============================================================================
# 5. PERHITUNGAN SKOR KELAYAKAN & PRIORITAS OMC HARIAN
# ==============================================================================
def batas(x):
    return np.clip(x, 0.0, 1.0)

def hitung_skor_omc(df, oni_val, w_kering, w_awan, w_li, w_rh_lapisan, w_angin):
    d = df.copy()

    # 1. Sub-skor Kekeringan + SPI-1 + ENSO (default 40 poin)
    p_hth = 18.0 * batas(d["CDD_Berjalan_Hari"] / 21.0)
    p_spi = 15.0 * batas((-d["SPI_1"]) / 2.0)
    p_enso = 7.0 * batas((oni_val + 0.5) / 2.0)
    sub_kekeringan = ((p_hth + p_spi + p_enso) / 40.0) * 100.0

    # 2. Sub-skor Awan, Showers & Hujan (default 15 poin)
    p_gfs = (
        6.0 * np.minimum(d["Tutupan_Awan_Pct"] / 100.0, 1.0) +
        6.0 * np.minimum(d["Showers_mm"] / 10.0, 1.0) +
        3.0 * np.minimum(d["CH_Harian_mm"] / 20.0, 1.0)
    )
    sub_awan = (p_gfs / 15.0) * 100.0

    # 3. Sub-skor Lifted Index (default 12 poin)
    sub_li = batas((2.0 - d["Lifted_Index_C"]) / 6.0) * 100.0

    # 4. Sub-skor RH 850 & RH 700 terpisah (default 24 poin)
    p_rh850 = 12.0 * batas((d["RH_850_Pct"] - 40.0) / 45.0)
    p_rh700 = 12.0 * batas((d["RH_700_Pct"] - 35.0) / 45.0)
    sub_rh = ((p_rh850 + p_rh700) / 24.0) * 100.0

    # 5. Sub-skor Angin 850 hPa Kurva Trapesium (default 9 poin)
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
# 6. SIDEBAR KONTROL & FILTER BERTINGKAT (INDONESIA -> PULAU -> PROV -> KAB)
# ==============================================================================
gdf_all_kab = load_geojson_kabkota()
meta_records_tuple = tuple(
    (r["KabKota"], r["Provinsi"], r["Pulau"], r["grid_lat"], r["grid_lon"])
    for _, r in gdf_all_kab.iterrows()
)
unique_grids_tuple = tuple(sorted(set((r["grid_lat"], r["grid_lon"]) for _, r in gdf_all_kab.iterrows())))

with st.sidebar:
    st.title("🌦️ DSS Operasional OMC")
    st.caption(f"Skala Nasional ({len(gdf_all_kab)} Kab/Kota) — NOAA GFS & Indeks ENSO")

    if st.button("🔄 Perbarui Data GFS & ENSO", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.spinner(f"Memuat data atmosfer {len(gdf_all_kab)} Kab/Kota seluruh Indonesia..."):
        try:
            df_raw, wib_today = fetch_gfs_national_kabkota(meta_records_tuple, unique_grids_tuple)
            oni_val, enso_fase, enso_period = fetch_enso_noaa()
        except Exception as e:
            st.error(f"Gagal mengambil data Open-Meteo GFS: {e}")
            st.info("Tunggu 1 menit lalu muat ulang halaman jika terkena batas kecepatan API gratis.")
            st.stop()

    st.subheader("1. Filter Cakupan Wilayah & Tanggal")
    pulau_opts = ["Seluruh Indonesia", "Sumatera", "Jawa", "Bali & Nusa Tenggara", "Kalimantan", "Sulawesi", "Maluku & Papua"]
    sel_pulau = st.selectbox("Cakupan Pulau / Nasional:", pulau_opts, index=0)

    df_step1 = df_raw if sel_pulau == "Seluruh Indonesia" else df_raw[df_raw["Pulau"] == sel_pulau]
    prov_opts = ["Semua Provinsi"] + sorted(df_step1["Provinsi"].unique())
    sel_prov = st.selectbox("Filter Provinsi (Opsional):", prov_opts, index=0)

    df_step2 = df_step1 if sel_prov == "Semua Provinsi" else df_step1[df_step1["Provinsi"] == sel_prov]
    kab_list = sorted(df_step2["KabKota"].unique())
    sel_kab = st.selectbox("Kabupaten/Kota Fokus Grafik Harian:", kab_list, index=0)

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

    # Default label otomatis mati saat melihat 1 Indonesia agar tidak penuh sesak, aktif saat zoom ke Provinsi
    show_map_labels = st.checkbox("Tampilkan Label Nama Kab/Kota di Peta", value=(sel_prov != "Semua Provinsi"))
    if show_map_labels:
        show_map_values = st.checkbox("Sertakan Nilai Angka pada Label Peta", value=True)
    else:
        show_map_values = False
    highlight_focus = st.checkbox("Sorot Batas Kab/Kota Fokus di Peta", value=True)

    st.subheader("3. Uji Sensitivitas Bobot (%)")
    w_kering = st.slider("Kebutuhan Kekeringan (HTH, SPI, ENSO)", 0, 70, 40, 5)
    w_awan = st.slider("Tutupan Awan, Showers & Hujan", 0, 50, 15, 5)
    w_li = st.slider("Labilitas Atmosfer (Lifted Index)", 0, 50, 12, 5)
    w_rh = st.slider("Kelembapan 850 & 700 hPa", 0, 50, 24, 5)
    w_angin = st.slider("Stabilitas Angin 850 hPa", 0, 30, 9, 5)

df_scored = hitung_skor_omc(df_raw, oni_val, w_kering, w_awan, w_li, w_rh, w_angin)
df_hari_ini = df_scored[df_scored["Tanggal"] == sel_tgl].copy()
if sel_pulau != "Seluruh Indonesia":
    df_hari_ini = df_hari_ini[df_hari_ini["Pulau"] == sel_pulau]
if sel_prov != "Semua Provinsi":
    df_hari_ini = df_hari_ini[df_hari_ini["Provinsi"] == sel_prov]

df_hari_ini = df_hari_ini.sort_values(["Skor_OMC", "CDD_Berjalan_Hari"], ascending=[False, False]).reset_index(drop=True)
df_hari_ini["Peringkat"] = df_hari_ini.index + 1

# ==============================================================================
# 7. HEADER & RINGKASAN EKSEKUTIF
# ==============================================================================
judul_cakupan = sel_prov if sel_prov != "Semua Provinsi" else sel_pulau
st.title("🛰️ DSS Prioritas & Start-Off OMC Harian — Skala Kabupaten/Kota")
st.caption(
    f"Sumber Data: NOAA GFS (0,25°) & Indeks ONI NOAA | Cakupan: **{judul_cakupan}** ({len(df_hari_ini)} Kab/Kota) | "
    f"Target Evaluasi: **{sel_tgl.strftime('%d %B %Y')}**"
)

row_fokus = df_scored[(df_scored["KabKota"] == sel_kab) & (df_scored["Tanggal"] == sel_tgl)].iloc[0]
top_kab = df_hari_ini.iloc[0]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(f"Skor OMC ({sel_kab})", f"{row_fokus['Skor_OMC']}/100", row_fokus["Status_Operasi"])
c2.metric("Indeks SPI-1 & HTH", f"SPI {row_fokus['SPI_1']:+.2f}", f"HTH {int(row_fokus['CDD_Berjalan_Hari'])} Hari")
c3.metric(f"Indeks ENSO ({enso_period})", f"ONI {oni_val:+.2f}°C", enso_fase)
c4.metric("RH 850 / 700 hPa", f"{row_fokus['RH_850_Pct']:.0f}% / {row_fokus['RH_700_Pct']:.0f}%", "Target ≥ 80%")
c5.metric("Lifted Index / Awan", f"{row_fokus['Lifted_Index_C']:.1f}°C", f"Awan {row_fokus['Tutupan_Awan_Pct']:.0f}%")
c6.metric("Prioritas #1 Cakupan", f"{top_kab['KabKota']}", f"{top_kab['Provinsi']} ({top_kab['Skor_OMC']})")

if row_fokus["Skor_OMC"] >= 75:
    st.success(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Defisit kekeringan tinggi (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}, ENSO {enso_fase}) "
        f"bertemu dengan atmosfer konvektif lembap (RH 850 hPa {row_fokus['RH_850_Pct']:.0f}%, LI {row_fokus['Lifted_Index_C']:.1f}°C)."
    )
elif row_fokus["Skor_OMC"] >= 60:
    st.info(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Potensi awan konvektif cukup memadai (Tutupan awan {row_fokus['Tutupan_Awan_Pct']:.0f}%, SPI-1 {row_fokus['SPI_1']:+.2f}). "
        f"Siapkan armada penyemaian sambil memantau citra satelit/radar cuaca terkini."
    )
elif row_fokus["Skor_OMC"] >= 45:
    st.warning(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Kesiapan atmosfer atau urgensi kekeringan masih moderat (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}). "
        f"Disarankan pemantauan perkembangan awan lokal sebelum sortie penerbangan."
    )
else:
    st.error(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Wilayah dalam kondisi basah/normal (SPI-1 {row_fokus['SPI_1']:+.2f}, HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari) atau tidak tersedia awan target."
    )

st.divider()

# ==============================================================================
# 8. PETA SEBARAN SPASIAL & TABEL PERINGKAT KABUPATEN/KOTA
# ==============================================================================
col_map, col_rank = st.columns([1.45, 1.05])

with col_map:
    st.subheader(f"🗺️ Peta Kab/Kota {judul_cakupan} — {sel_tgl.strftime('%d %b %Y')}")
    gdf_plot = gdf_all_kab.merge(df_hari_ini, on=["Provinsi", "KabKota", "Pulau"], how="inner")

    fig_map, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    fig_map.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Background peta seluruh Indonesia gelap saat zoom ke pulau/provinsi tertentu
    if sel_pulau != "Seluruh Indonesia" or sel_prov != "Semua Provinsi":
        gdf_all_kab.plot(ax=ax, color="#1c2128", edgecolor="#30363d", linewidth=0.25)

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

    edge_w = 0.25 if sel_prov == "Semua Provinsi" else 0.7
    gdf_plot.plot(
        column=map_var,
        ax=ax,
        cmap=cmap_name,
        vmin=vmin,
        vmax=vmax,
        edgecolor="#ffffff",
        linewidth=edge_w,
        legend=True,
        legend_kwds={"label": cbar_label, "orientation": "horizontal", "shrink": 0.65, "pad": 0.03}
    )

    if highlight_focus:
        gdf_focus = gdf_plot[gdf_plot["KabKota"] == sel_kab]
        if not gdf_focus.empty:
            gdf_focus.boundary.plot(ax=ax, color="#00f5d4", linewidth=2.3, zorder=5)

    if show_map_labels:
        font_sz = 6.2 if len(gdf_plot) <= 35 else 4.5
        for _, r in gdf_plot.iterrows():
            pt = r["geometry"].representative_point()
            nama_ringkas = r["KabKota"].replace("Kabupaten ", "Kab. ")
            if show_map_values:
                val_txt = (
                    f"{r[map_var]:.2f}" if map_var == "SPI_1"
                    else (f"{r[map_var]:.1f}" if map_var in ["Lifted_Index_C", "CH_Harian_mm", "Skor_OMC"] else f"{r[map_var]:.0f}")
                )
                label_str = f"{nama_ringkas}\n({val_txt})"
            else:
                label_str = nama_ringkas

            ax.text(
                pt.x, pt.y, label_str,
                fontsize=font_sz, fontweight="bold", color="white", ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#0d1117", alpha=0.68, edgecolor="none")
            )

    minx, miny, maxx, maxy = gdf_plot.total_bounds
    pad_x = max((maxx - minx) * 0.08, 0.25)
    pad_y = max((maxy - miny) * 0.10, 0.25)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_axis_off()

    cbar = fig_map.axes[-1]
    cbar.xaxis.label.set_color("white")
    cbar.tick_params(colors="white", labelsize=8)

    st.pyplot(fig_map, use_container_width=True)
    plt.close(fig_map)

with col_rank:
    st.subheader(f"🏆 Peringkat Prioritas ({len(df_hari_ini)} Kab/Kota)")
    tampil_cols = ["Peringkat", "KabKota", "Provinsi", "Skor_OMC", "Status_Operasi", "CDD_Berjalan_Hari", "SPI_1"]
    df_disp = df_hari_ini[tampil_cols].rename(columns={
        "Peringkat": "#",
        "KabKota": "Kabupaten/Kota",
        "Skor_OMC": "Skor",
        "Status_Operasi": "Rekomendasi",
        "CDD_Berjalan_Hari": "HTH (Hr)",
        "SPI_1": "SPI-1"
    })
    st.dataframe(df_disp, use_container_width=True, hide_index=True, height=360)

    csv_dl = df_hari_ini.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Unduh Laporan OMC {judul_cakupan} ({sel_tgl.strftime('%d-%m-%Y')}).CSV",
        data=csv_dl,
        file_name=f"Rekomendasi_OMC_{judul_cakupan.replace(' ', '_')}_{sel_tgl}.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

# ==============================================================================
# 9. GRAFIK PRAKIRAAN HARIAN 7 HARI KE DEPAN & PROFIL SUB-SKOR KAB/KOTA FOKUS
# ==============================================================================
st.subheader(f"📈 Dinamika Atmosfer & Profil Kelayakan OMC — {sel_kab} ({row_fokus['Provinsi']})")

df_kab_7d = df_scored[(df_scored["KabKota"] == sel_kab) & (df_scored["Tanggal"] >= wib_today)].copy()
df_kab_7d["Tgl_Str"] = pd.to_datetime(df_kab_7d["Tanggal"]).dt.strftime("%d %b")

g1, g2, g3 = st.columns([1.15, 1.15, 0.9])

with g1:
    fig_skor = make_subplots(specs=[[{"secondary_y": True}]])
    fig_skor.add_trace(
        go.Bar(
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["CH_Harian_mm"],
            name="Prakiraan Hujan (mm)", marker_color="rgba(56, 189, 248, 0.45)"
        ),
        secondary_y=True
    )
    fig_skor.add_trace(
        go.Scatter(
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["Skor_OMC"],
            name="Skor Kelayakan OMC", mode="lines+markers+text",
            text=df_kab_7d["Skor_OMC"], textposition="top center",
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
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["RH_850_Pct"],
            name="RH 850 hPa (%)", mode="lines+markers", line=dict(color="#38bdf8", width=2.5)
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["RH_700_Pct"],
            name="RH 700 hPa (%)", mode="lines+markers", line=dict(color="#818cf8", width=2.5)
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["Tutupan_Awan_Pct"],
            name="Awan (%)", mode="lines+markers", line=dict(color="#94a3b8", dash="dot")
        ),
        secondary_y=False
    )
    fig_atm.add_trace(
        go.Scatter(
            x=df_kab_7d["Tgl_Str"], y=df_kab_7d["Lifted_Index_C"],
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
with st.expander("📘 Catatan Metodologi Ilmiah, Resolusi Spasial GFS & Kriteria Ambang Batas"):
    st.markdown(r"""
- **Pemetaan Nasional 514 Kabupaten/Kota (*Smart Grid Snapping*):** Koordinat representatif setiap Kabupaten/Kota dipetakan ke grid asli model cuaca numerik global **NOAA GFS ($0{,}25^\circ \times 0{,}25^\circ \approx 27{,}8\text{ km}$)** dan dipadukan dengan indeks telekoneksi **ONI / Niño 3.4 NOAA**. Teknik *grid deduplication* memungkinkan evaluasi seluruh 514 Kabupaten/Kota di Indonesia secara bersamaan maupun difilter per Pulau dan Provinsi.
- **Komposisi Skor Terintegrasi (Default 40% Kekeringan + 60% Atmosfer):**
  - **Kebutuhan Kekeringan & ENSO (40 poin):** HTH/CDD berjalan (maks 18 poin bila $\ge 21\text{ hari}$), SPI-1 30-harian (maks 15 poin bila $\le -2{,}0$), dan indeks ONI NOAA (maks 7 poin bila El Niño kuat $\ge +1{,}5^\circ\text{C}$).
  - **Awan, *Showers* & Hujan (15 poin):** Tutupan awan (maks 6 poin), *convective showers* (maks 6 poin), dan presipitasi harian (maks 3 poin).
  - **Labilitas Atmosfer / LI (12 poin):** Maksimum 12 poin bila $\text{LI} \le -4^\circ\text{C}$ (0 bila $\ge +2^\circ\text{C}$).
  - **Kelembapan 850 & 700 hPa (24 poin):** Masing-masing 12 poin untuk $\text{RH}_{850} \ge 85\%$ dan $\text{RH}_{700} \ge 80\%$.
  - **Stabilitas Angin 850 hPa (9 poin):** Kurva trapesium ideal pada kecepatan **$10–25\text{ km/jam}$** (0 bila $\le 5$ atau $\ge 50\text{ km/jam}$).
- **Klasifikasi Keputusan Harian:** **START ($\ge 75$)** = Layak eksekusi penyemaian segera; **LANJUT ($60–74,9$)** = Siaga operasi / koordinasi armada; **MONITORING ($45–59,9$)** = Pantau pertumbuhan awan lokal; **OFF ($< 45$)** = Kondisi basah alami atau tidak tersedia awan target.
    """)
