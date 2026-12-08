import os
import re
import json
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
    page_title="DSS Prioritas & Start-Off OMC Nasional (0.25° GFS)",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.28);
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    div[data-testid="stMetricLabel"] > div {
        font-size: 0.82rem !important;
        opacity: 0.85;
        color: var(--text-color) !important;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(56, 189, 248, 0.15);
        border: 1px solid rgba(56, 189, 248, 0.4);
        margin-bottom: 0.6rem;
    }
    .locked-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.3);
        border-radius: 10px;
        padding: 10px 12px;
        font-size: 0.82rem;
        line-height: 1.55;
    }
    .flow-step {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-left: 5px solid #38bdf8;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 6px;
    }
    .flow-arrow {
        text-align: center;
        font-size: 1.35rem;
        font-weight: 700;
        color: #38bdf8;
        margin: 2px 0 6px 0;
    }
    .flow-decision {
        background-color: rgba(249, 115, 22, 0.12);
        border: 1.5px solid #f97316;
        border-radius: 12px;
        padding: 14px 18px;
        text-align: center;
        margin-bottom: 8px;
    }
    .badge-card {
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 0.85rem;
        height: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. PEMETAAN PULAU & PEMUATAN GEOJSON KABUPATEN/KOTA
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
        st.error(f"File batas Kabupaten/Kota tidak ditemukan. Isi folder: {os.listdir(base_dir)}")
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

    # Perbaiki geometri invalid (self-intersection) sebelum dissolve agar bebas GEOSException
    gdf["geometry"] = gdf["geometry"].make_valid()
    gdf = gdf[~gdf["geometry"].is_empty & gdf["geometry"].notna()].copy()

    gdf = gdf.dissolve(by=["Provinsi", "KabKota", "Pulau"], as_index=False)
    gdf["geometry"] = gdf["geometry"].make_valid()

    try:
        gdf_temp = gdf[["Provinsi", "geometry"]].copy()
        gdf_temp["geometry"] = gdf_temp["geometry"].buffer(0)
        gdf_prov_border = gdf_temp.dissolve(by=["Provinsi"], as_index=False)[["Provinsi", "geometry"]]
    except Exception:
        gdf_prov_border = None

    return gdf, gdf_prov_border

# ==============================================================================
# 3. PENGAMBILAN INDEKS ENSO (NOAA ONI / NINO 3.4) OTOMATIS
# ==============================================================================
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_enso_noaa():
    try:
        url = "https://psl.noaa.gov/data/correlation/oni.data"
        req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-025/1.0"})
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
# 4. MEMUAT DATA NOAA GFS 0.25° (30 HARI HISTORIS + 7 HARI PRAKIRAAN)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_gfs_025_dataset(_gdf):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parquet_path = os.path.join(base_dir, "data", "gfs_025_latest.parquet")
    meta_path = os.path.join(base_dir, "data", "gfs_meta.json")
    wib_now = datetime.now(timezone(timedelta(hours=7))).date()

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        df["Tanggal"] = pd.to_datetime(df["Tanggal"]).dt.date
        meta = {
            "updated_wib": "Terbaru (Siklus 6-Jaman)",
            "resolusi": "0.25° x 0.25° (~27.8 km) Asli NOAA GFS",
        }
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta.update(json.load(f))
        return df, wib_now, meta

    pts = _gdf.geometry.representative_point()
    glats = np.round(pts.y, 0).round(1)
    glons = np.round(pts.x, 0).round(1)
    grids = sorted(set(zip(glats, glons)))

    hourly_vars = ",".join([
        "precipitation", "showers", "cloud_cover", "lifted_index",
        "relative_humidity_850hPa", "relative_humidity_700hPa",
        "wind_speed_850hPa", "relative_humidity_2m"
    ])
    lats_s = ",".join(str(g[0]) for g in grids)
    lons_s = ",".join(str(g[1]) for g in grids)
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lats_s}&longitude={lons_s}"
        f"&hourly={hourly_vars}&past_days=7&forecast_days=5&timezone=Asia%2FJakarta"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Fallback/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        part = json.loads(resp.read().decode("utf-8"))
        raw_list = part if isinstance(part, list) else [part]

    grid_daily_map = {}
    for idx, item in enumerate(raw_list):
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

        cdd_list, streak = [], 0
        for ch in daily["CH_Harian_mm"]:
            streak = streak + 1 if ch < 1.0 else 0
            cdd_list.append(streak)
        daily["CDD_Berjalan_Hari"] = cdd_list
        roll_p = daily["CH_Harian_mm"].rolling(7, min_periods=3).sum()
        cbrt_p = np.cbrt(roll_p.clip(lower=0))
        std_r = cbrt_p.std() if cbrt_p.std() > 1e-3 else 1.0
        daily["SPI_1"] = np.round(((cbrt_p - cbrt_p.mean()) / std_r).clip(-3.0, 3.0), 2)
        grid_daily_map[grids[idx]] = daily

    all_dfs = []
    for i, r in _gdf.iterrows():
        d_c = grid_daily_map[(glats.iloc[i], glons.iloc[i])].copy()
        d_c["KabKota"] = r["KabKota"]
        d_c["Provinsi"] = r["Provinsi"]
        d_c["Pulau"] = r["Pulau"]
        all_dfs.append(d_c)

    meta = {
        "updated_wib": datetime.now(timezone(timedelta(hours=7))).strftime("%d %b %Y, %H:%M WIB"),
        "resolusi": "Mode Fallback (Menunggu file gfs_025_latest.parquet dari GitHub Actions)"
    }
    return pd.concat(all_dfs, ignore_index=True), wib_now, meta

# ==============================================================================
# 5. PERHITUNGAN SKOR KELAYAKAN & PRIORITAS OMC HARIAN (BOBOT BAKU TERKUNCI)
# ==============================================================================
BOBOT_BAKU = {
    "kering": 40.0,      # HTH (18) + SPI-1 (15) + ENSO (7)
    "rh_lapisan": 24.0,  # RH 850 hPa (12) + RH 700 hPa (12)
    "awan": 15.0,        # Tutupan Awan (6) + Showers (6) + Curah Hujan (3)
    "li": 12.0,          # Lifted Index (12)
    "angin": 9.0,        # Angin 850 hPa (9)
}

def batas(x):
    return np.clip(x, 0.0, 1.0)

def hitung_skor_omc(df, oni_val):
    d = df.copy()

    # 1. Sub-skor Kekeringan + SPI-1 + ENSO (Bobot Baku: 40%)
    p_hth = 18.0 * batas(d["CDD_Berjalan_Hari"] / 21.0)
    p_spi = 15.0 * batas((-d["SPI_1"]) / 2.0)
    p_enso = 7.0 * batas((oni_val + 0.5) / 2.0)
    sub_kekeringan = ((p_hth + p_spi + p_enso) / 40.0) * 100.0

    # 2. Sub-skor Awan, Showers & Hujan (Bobot Baku: 15%)
    p_gfs = (
        6.0 * np.minimum(d["Tutupan_Awan_Pct"] / 100.0, 1.0) +
        6.0 * np.minimum(d["Showers_mm"] / 10.0, 1.0) +
        3.0 * np.minimum(d["CH_Harian_mm"] / 20.0, 1.0)
    )
    sub_awan = (p_gfs / 15.0) * 100.0

    # 3. Sub-skor Lifted Index (Bobot Baku: 12%)
    sub_li = batas((2.0 - d["Lifted_Index_C"]) / 6.0) * 100.0

    # 4. Sub-skor RH 850 & RH 700 terpisah (Bobot Baku: 24%)
    p_rh850 = 12.0 * batas((d["RH_850_Pct"] - 40.0) / 45.0)
    p_rh700 = 12.0 * batas((d["RH_700_Pct"] - 35.0) / 45.0)
    sub_rh = ((p_rh850 + p_rh700) / 24.0) * 100.0

    # 5. Sub-skor Angin 850 hPa Kurva Trapesium (Bobot Baku: 9%)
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

    skor = (
        BOBOT_BAKU["kering"] * sub_kekeringan +
        BOBOT_BAKU["awan"] * sub_awan +
        BOBOT_BAKU["li"] * sub_li +
        BOBOT_BAKU["rh_lapisan"] * sub_rh +
        BOBOT_BAKU["angin"] * sub_angin
    ) / 100.0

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
# 6. PEMUATAN DATA & SIDEBAR KONTROL DENGAN TOMBOL KONFIRMASI "OKE"
# ==============================================================================
gdf_all_kab, gdf_prov_border = load_geojson_kabkota()

try:
    df_raw, wib_today, gfs_meta = load_gfs_025_dataset(gdf_all_kab)
    oni_val, enso_fase, enso_period = fetch_enso_noaa()
except Exception as e:
    st.error(f"Gagal memuat dataset GFS: {e}")
    st.stop()

tgl_tersedia = sorted(df_raw[df_raw["Tanggal"] >= wib_today]["Tanggal"].unique())
if not tgl_tersedia:
    tgl_tersedia = sorted(df_raw["Tanggal"].unique())[-7:]

# Simpan parameter aktif di session_state agar hanya berubah saat tombol "Oke" diklik
if "active_params" not in st.session_state:
    default_kab = sorted(df_raw["KabKota"].unique())[0]
    st.session_state["active_params"] = {
        "pulau": "Seluruh Indonesia",
        "prov": "Semua Provinsi",
        "kab": default_kab,
        "tgl": tgl_tersedia[0],
        "map_var": "Skor_OMC",
        "show_labels": False,
        "show_values": True,
        "highlight_focus": True,
    }

with st.sidebar:
    st.title("🌦️ DSS Operasional OMC")
    st.caption(f"Skala Kabupaten/Kota ({len(gdf_all_kab)} Wilayah) • NOAA GFS & ENSO")

    if st.button("🔄 Muat Ulang Cache Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.subheader("1. Pilih Parameter Operasi")
    st.caption("Pilih wilayah, tanggal, dan layer peta, lalu klik **Oke** untuk memperbarui tampilan.")

    # Pilihan Wilayah (bertingkat di luar form agar dropdown Provinsi & Kab otomatis tersaring)
    pulau_opts = ["Seluruh Indonesia", "Sumatera", "Jawa", "Bali & Nusa Tenggara", "Kalimantan", "Sulawesi", "Maluku & Papua"]
    draft_pulau = st.selectbox("Cakupan Pulau / Nasional:", pulau_opts, index=pulau_opts.index(st.session_state["active_params"]["pulau"]))

    df_step1 = df_raw if draft_pulau == "Seluruh Indonesia" else df_raw[df_raw["Pulau"] == draft_pulau]
    prov_opts = ["Semua Provinsi"] + sorted(df_step1["Provinsi"].unique())
    idx_prov = prov_opts.index(st.session_state["active_params"]["prov"]) if st.session_state["active_params"]["prov"] in prov_opts else 0
    draft_prov = st.selectbox("Filter Provinsi (Opsional):", prov_opts, index=idx_prov)

    df_step2 = df_step1 if draft_prov == "Semua Provinsi" else df_step1[df_step1["Provinsi"] == draft_prov]
    kab_list = sorted(df_step2["KabKota"].unique())
    idx_kab = kab_list.index(st.session_state["active_params"]["kab"]) if st.session_state["active_params"]["kab"] in kab_list else 0
    draft_kab = st.selectbox("Kabupaten/Kota Fokus Grafik Harian:", kab_list, index=idx_kab)

    # Formulir parameter dengan tombol konfirmasi "Oke"
    with st.form(key="form_parameter_omc"):
        idx_tgl = tgl_tersedia.index(st.session_state["active_params"]["tgl"]) if st.session_state["active_params"]["tgl"] in tgl_tersedia else 0
        draft_tgl = st.selectbox(
            "Tanggal Target Operasi:",
            tgl_tersedia,
            index=idx_tgl,
            format_func=lambda x: f"{x.strftime('%d %b %Y')} ({'Hari Ini' if x == wib_today else f'H+{(x - wib_today).days}'})"
        )

        map_opts = [
            "Skor_OMC",
            "SPI_1",
            "CDD_Berjalan_Hari",
            "RH_850_Pct",
            "RH_700_Pct",
            "Lifted_Index_C",
            "Tutupan_Awan_Pct",
            "CH_Harian_mm"
        ]
        idx_map = map_opts.index(st.session_state["active_params"]["map_var"])
        draft_map_var = st.selectbox(
            "Parameter Warna Peta:",
            map_opts,
            index=idx_map,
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

        draft_show_labels = st.checkbox("Tampilkan Label Nama Kab/Kota di Peta", value=st.session_state["active_params"]["show_labels"])
        draft_show_values = st.checkbox("Sertakan Nilai Angka pada Label Peta", value=st.session_state["active_params"]["show_values"])
        draft_highlight = st.checkbox("Sorot Batas Kab/Kota Fokus di Peta", value=st.session_state["active_params"]["highlight_focus"])

        btn_oke = st.form_submit_button("✅ Oke", type="primary", use_container_width=True)
        if btn_oke:
            st.session_state["active_params"] = {
                "pulau": draft_pulau,
                "prov": draft_prov,
                "kab": draft_kab,
                "tgl": draft_tgl,
                "map_var": draft_map_var,
                "show_labels": draft_show_labels,
                "show_values": draft_show_values,
                "highlight_focus": draft_highlight,
            }

    st.subheader("2. Bobot Penilaian Baku (Terkunci)")
    st.markdown("""
    <div class="locked-box">
        🔒 <b>Komposisi Bobot Tetap (100%):</b><br/>
        • <b>40% Kekeringan & Iklim</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">HTH (18%) • SPI-1 (15%) • ENSO (7%)</span><br/>
        • <b>24% Kelembapan Lapisan</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">RH 850 hPa (12%) • RH 700 hPa (12%)</span><br/>
        • <b>15% Awan & Presipitasi</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">Awan (6%) • Showers (6%) • CH (3%)</span><br/>
        • <b>12% Labilitas Atmosfer (LI)</b><br/>
        • <b>9% Stabilitas Angin 850 hPa</b>
    </div>
    """, unsafe_allow_html=True)

# Ambil parameter yang sudah dikonfirmasi tombol "Oke"
params = st.session_state["active_params"]
sel_pulau = params["pulau"]
sel_prov = params["prov"]
sel_kab = params["kab"]
sel_tgl = params["tgl"]
map_var = params["map_var"]
show_map_labels = params["show_labels"]
show_map_values = params["show_values"] and show_map_labels
highlight_focus = params["highlight_focus"]

df_scored = hitung_skor_omc(df_raw, oni_val)
df_hari_ini = df_scored[df_scored["Tanggal"] == sel_tgl].copy()
if sel_pulau != "Seluruh Indonesia":
    df_hari_ini = df_hari_ini[df_hari_ini["Pulau"] == sel_pulau]
if sel_prov != "Semua Provinsi":
    df_hari_ini = df_hari_ini[df_hari_ini["Provinsi"] == sel_prov]

df_hari_ini = df_hari_ini.sort_values(["Skor_OMC", "CDD_Berjalan_Hari"], ascending=[False, False]).reset_index(drop=True)
df_hari_ini["Peringkat"] = df_hari_ini.index + 1

# ==============================================================================
# 7. HEADER UTAMA & MINI MENU NAVIGASI (4 TAB)
# ==============================================================================
judul_cakupan = sel_prov if sel_prov != "Semua Provinsi" else sel_pulau
st.title("🛰️ Sistem Pendukung Keputusan (DSS) Prioritas & Start-Off OMC Harian")
st.markdown(
    f"<div class='status-pill'>📡 Resolusi: <b>{gfs_meta['resolusi']}</b> &nbsp;|&nbsp; "
    f"🕒 Siklus Data GFS: <b>{gfs_meta['updated_wib']}</b> &nbsp;|&nbsp; "
    f"🗺️ Cakupan Aktif: <b>{judul_cakupan} ({len(df_hari_ini)} Kab/Kota)</b></div>",
    unsafe_allow_html=True
)

tab_dash, tab_rumus, tab_alur, tab_manual = st.tabs([
    "📊 Dashboard Operasional",
    "📐 Rumus & Pembobotan",
    "🔄 Alur & Diagram Alir",
    "📖 Manual & Ambang Batas"
])

# ==============================================================================
# TAB 1: DASHBOARD OPERASIONAL UTAMA
# ==============================================================================
with tab_dash:
    row_fokus_df = df_scored[(df_scored["KabKota"] == sel_kab) & (df_scored["Tanggal"] == sel_tgl)]
    if row_fokus_df.empty:
        row_fokus = df_hari_ini.iloc[0]
        sel_kab = row_fokus["KabKota"]
    else:
        row_fokus = row_fokus_df.iloc[0]

    top_kab = df_hari_ini.iloc[0]
    jml_start = int((df_hari_ini["Skor_OMC"] >= 75).sum())
    jml_lanjut = int(((df_hari_ini["Skor_OMC"] >= 60) & (df_hari_ini["Skor_OMC"] < 75)).sum())
    jml_mon = int(((df_hari_ini["Skor_OMC"] >= 45) & (df_hari_ini["Skor_OMC"] < 60)).sum())

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(f"Skor OMC ({sel_kab})", f"{row_fokus['Skor_OMC']}/100", row_fokus["Status_Operasi"])
    c2.metric("Indeks SPI-1 & HTH", f"SPI {row_fokus['SPI_1']:+.2f}", f"HTH {int(row_fokus['CDD_Berjalan_Hari'])} Hari")
    c3.metric(f"Indeks ENSO ({enso_period})", f"ONI {oni_val:+.2f}°C", enso_fase)
    c4.metric("RH 850 / 700 hPa", f"{row_fokus['RH_850_Pct']:.0f}% / {row_fokus['RH_700_Pct']:.0f}%", f"LI {row_fokus['Lifted_Index_C']:.1f}°C")
    c5.metric("Prioritas #1 Wilayah", f"{top_kab['KabKota']}", f"{top_kab['Provinsi']} ({top_kab['Skor_OMC']})")
    c6.metric("Status Operasi Cakupan", f"{jml_start} START", f"{jml_lanjut} Lanjut • {jml_mon} Mon")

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

    col_map, col_rank = st.columns([1.45, 1.05], gap="large")

    with col_map:
        st.subheader(f"🗺️ Peta Spasial {judul_cakupan} — {sel_tgl.strftime('%d %b %Y')}")
        gdf_plot = gdf_all_kab.merge(df_hari_ini, on=["Provinsi", "KabKota", "Pulau"], how="inner")

        fig_map, ax = plt.subplots(figsize=(10, 5.7), dpi=160)
        fig_map.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#0e1117")

        if sel_pulau != "Seluruh Indonesia" or sel_prov != "Semua Provinsi":
            gdf_all_kab.plot(ax=ax, color="#1a1f29", edgecolor="#2d333b", linewidth=0.2)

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
            linewidth=0.18 if sel_prov == "Semua Provinsi" else 0.65,
            legend=True,
            legend_kwds={"label": cbar_label, "orientation": "horizontal", "shrink": 0.62, "pad": 0.025}
        )

        if gdf_prov_border is not None:
            prov_di_plot = gdf_prov_border[gdf_prov_border["Provinsi"].isin(gdf_plot["Provinsi"].unique())]
            if not prov_di_plot.empty:
                prov_di_plot.boundary.plot(ax=ax, color="#e2e8f0", linewidth=0.65, alpha=0.75, zorder=4)

        if highlight_focus:
            gdf_focus = gdf_plot[gdf_plot["KabKota"] == sel_kab]
            if not gdf_focus.empty:
                gdf_focus.boundary.plot(ax=ax, color="#00f5d4", linewidth=2.4, zorder=6)

        if show_map_labels:
            font_sz = 6.2 if len(gdf_plot) <= 35 else 4.4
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
                    fontsize=font_sz, fontweight="bold", color="white", ha="center", va="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#0d1117", alpha=0.72, edgecolor="none")
                )

        minx, miny, maxx, maxy = gdf_plot.total_bounds
        pad_x = max((maxx - minx) * 0.06, 0.22)
        pad_y = max((maxy - miny) * 0.08, 0.22)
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
        st.dataframe(df_disp, use_container_width=True, hide_index=True, height=375)

        csv_dl = df_hari_ini.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Unduh Laporan OMC {judul_cakupan} ({sel_tgl.strftime('%d-%m-%Y')}).CSV",
            data=csv_dl,
            file_name=f"Rekomendasi_OMC_{judul_cakupan.replace(' ', '_')}_{sel_tgl}.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.divider()

    st.subheader(f"📈 Dinamika Atmosfer & Profil Kelayakan OMC — {sel_kab} ({row_fokus['Provinsi']})")

    df_kab_7d = df_scored[(df_scored["KabKota"] == sel_kab) & (df_scored["Tanggal"] >= wib_today)].copy()
    if df_kab_7d.empty:
        df_kab_7d = df_scored[df_scored["KabKota"] == sel_kab].tail(7).copy()
    df_kab_7d["Tgl_Str"] = pd.to_datetime(df_kab_7d["Tanggal"]).dt.strftime("%d %b")

    g1, g2, g3 = st.columns([1.15, 1.15, 0.9], gap="medium")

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
            title=dict(text="Tren Skor OMC vs Hujan", y=0.96, x=0, xanchor="left"),
            height=410,
            margin=dict(l=15, r=15, t=82, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        fig_skor.update_yaxes(title_text="Skor (0–100)", range=[0, 110], secondary_y=False)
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
            height=410,
            margin=dict(l=15, r=15, t=82, b=20),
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
            height=410,
            margin=dict(l=35, r=35, t=82, b=25),
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=8)))
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# ==============================================================================
# TAB 2: MINI MENU - RUMUS TIAP INDEKS & PEMBAGIAN BOBOT
# ==============================================================================
with tab_rumus:
    st.subheader("📐 Formulasi Matematis Indeks & Pembagian Bobot Penilaian OMC")
    st.markdown(
        "Sistem menggunakan metode **Weighted Linear Combination (WLC)** pada rentang skor **0–100**. "
        "Pembobotan dikunci secara baku menjadi **40% Aspek Kekeringan & Iklim** (menilai urgensi defisit air) "
        "dan **60% Aspek Kesiapan Atmosfer** (menilai ketersediaan bibit awan konvektif yang layak disemai)."
    )

    st.latex(r"\text{Skor OMC} = \left( 0{,}40 \cdot S_{\text{Kering}} \right) + \left( 0{,}24 \cdot S_{\text{RH}} \right) + \left( 0{,}15 \cdot S_{\text{Awan}} \right) + \left( 0{,}12 \cdot S_{\text{LI}} \right) + \left( 0{,}09 \cdot S_{\text{Angin}} \right)")

    st.markdown("#### 1. Rincian Rumus Agregasi Harian & Normalisasi Tiap Parameter")
    st.markdown("""
| Kelompok Komponen | Variabel & Indikator | Bobot | Cara Agregasi Harian (Dari Data Per Jam) | Rumus Kontribusi Poin (Skala 0–100) | Keterangan Batas Fisis |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **A. Kekeringan & Iklim**<br>*(Total: **40 Poin**)* | **Hari Tanpa Hujan (HTH / CDD)** | **18%** | Hitung berantai: bertambah `+1` jika hujan harian $< 1{,}0\text{ mm}$, reset ke `0` jika $\ge 1{,}0\text{ mm}$ | $P_{\text{HTH}} = 18 \times \text{clip}\left(\frac{\text{CDD}}{21},\, 0,\, 1\right)$ | Poin penuh (18) jika kering berturut-turut $\ge 21\text{ hari}$ |
| | **Indeks SPI-1 (30-Harian)** | **15%** | Akumulasi hujan 30 hari berjalan ($P_{30}$), ditransformasi $\sqrt[3]{P_{30}}$ lalu dihitung $Z$-score | $P_{\text{SPI}} = 15 \times \text{clip}\left(\frac{-\text{SPI}_1}{2{,}0},\, 0,\, 1\right)$ | Poin penuh (15) jika $\text{SPI}_1 \le -2{,}0$ (sangat kering WMO) |
| | **Indeks ENSO (ONI NOAA)** | **7%** | Nilai anomali suhu muka laut Pasifik (Niño 3.4) terkini dari NOAA PSL | $P_{\text{ENSO}} = 7 \times \text{clip}\left(\frac{\text{ONI} + 0{,}5}{2{,}0},\, 0,\, 1\right)$ | Poin penuh (7) saat El Niño kuat ($\text{ONI} \ge +1{,}5^\circ\text{C}$) |
| **B. Kelembapan Lapisan**<br>*(Total: **24 Poin**)* | **RH Lapisan 850 hPa** *(~1,5 km)* | **12%** | Rata-rata harian (`mean`) dari data per jam | $P_{\text{RH850}} = 12 \times \text{clip}\left(\frac{\text{RH}_{850} - 40}{45},\, 0,\, 1\right)$ | Poin penuh (12) jika $\text{RH}_{850} \ge 85\%$; nol jika $\le 40\%$ |
| | **RH Lapisan 700 hPa** *(~3,0 km)* | **12%** | Rata-rata harian (`mean`) dari data per jam | $P_{\text{RH700}} = 12 \times \text{clip}\left(\frac{\text{RH}_{700} - 35}{45},\, 0,\, 1\right)$ | Poin penuh (12) jika $\text{RH}_{700} \ge 80\%$; nol jika $\le 35\%$ |
| **C. Awan & Presipitasi**<br>*(Total: **15 Poin**)* | **Tutupan Awan Total** | **6%** | Rata-rata harian (`mean`) dari data per jam | $P_{\text{Awan}} = 6 \times \min\left(\frac{\text{Cloud}}{100},\, 1\right)$ | Poin penuh (6) jika tutupan awan mencapai $100\%$ |
| | **Hujan Konvektif (*Showers*)** | **6%** | Jumlah akumulasi 24 jam (`sum`) | $P_{\text{Showers}} = 6 \times \min\left(\frac{\text{Showers}}{10},\, 1\right)$ | Poin penuh (6) jika *showers* $\ge 10\text{ mm/hari}$ |
| | **Curah Hujan Harian (CH)** | **3%** | Jumlah akumulasi 24 jam (`sum`) | $P_{\text{CH}} = 3 \times \min\left(\frac{\text{CH}}{20},\, 1\right)$ | Poin penuh (3) jika curah hujan $\ge 20\text{ mm/hari}$ |
| **D. Labilitas Atmosfer**<br>*(Total: **12 Poin**)* | **Lifted Index (LI)** | **12%** | Nilai minimum harian (`min`) untuk menangkap puncak konveksi | $P_{\text{LI}} = 12 \times \text{clip}\left(\frac{2{,}0 - \text{LI}}{6{,}0},\, 0,\, 1\right)$ | Poin penuh (12) jika $\text{LI} \le -4{,}0^\circ\text{C}$; nol jika $\ge +2{,}0^\circ\text{C}$ |
| **E. Dinamika Angin**<br>*(Total: **9 Poin**)* | **Kecepatan Angin 850 hPa** | **9%** | Rata-rata harian (`mean`) kecepatan angin ($\text{km/jam}$) | **Kurva Trapesium:**<br>• $9$ poin jika $10 \le v \le 25\text{ km/jam}$<br>• $0$ poin jika $v \le 5$ atau $v \ge 50\text{ km/jam}$ | Angin sedang menjaga sebaran inti kondensasi tanpa membuyarkan sel awan |
    """)

    st.info(
        "**Catatan Notasi:** Fungsi $\\text{clip}(x, 0, 1)$ membatasi hasil perhitungan agar tidak kurang dari $0$ dan tidak melebihi $1$. "
        "Setiap sub-skor pada diagram radar ditampilkan dalam skala normalisasi $0\text{–}100\\%$ relatif terhadap bobot maksimal komponennya masing-masing."
    )

# ==============================================================================
# TAB 3: MINI MENU - ALUR KERJA & DIAGRAM ALIR SISTEM
# ==============================================================================
with tab_alur:
    st.subheader("🔄 Arsitektur & Diagram Alir Sistem DSS OMC")
    st.markdown("Alur pemrosesan data berjalan otomatis dari hulu (model cuaca global) hingga hilir (rekomendasi keputusan harian per kabupaten/kota):")

    col_f1, col_f2, col_f3 = st.columns([0.15, 0.7, 0.15])
    with col_f2:
        st.markdown("""
        <div class="flow-step">
            <b>TAHAP 1 — Akuisisi Data Spasial & Meteorologi Global</b><br/>
            • Poligon batas administratif <b>502 Kabupaten/Kota</b> (GeoJSON / Shapefile Level 2).<br/>
            • Model cuaca numerik <b>NOAA GFS 0,25° (~27,8 km)</b>: 30 hari historis + 7 hari prakiraan (8 variabel atmosfer).<br/>
            • Indeks telekoneksi iklim global <b>Oceanic Niño Index (ONI / Niño 3.4)</b> dari NOAA PSL.
        </div>
        <div class="flow-arrow">⬇</div>
        <div class="flow-step">
            <b>TAHAP 2 — Otomasi Pra-Pemrosesan (GitHub Actions Siklus 6-Jaman)</b><br/>
            • Berjalan terjadwal 4× sehari (01.30, 07.30, 13.30, dan 19.30 WIB) mengikuti rilis siklus GFS (00, 06, 12, 18 UTC).<br/>
            • Ekstraksi koordinat titik representatif tiap Kab/Kota (<i>point-in-polygon</i>) & <i>grid snapping</i> ke sel GFS 0,25°.<br/>
            • Agregasi per jam menjadi harian, perhitungan berantai <b>HTH (CDD)</b> & <b>SPI-1 (30-harian)</b> → disimpan ke <code>gfs_025_latest.parquet</code>.
        </div>
        <div class="flow-arrow">⬇</div>
        <div class="flow-step">
            <b>TAHAP 3 — Normalisasi & Pembobotan Terintegrasi (app.py)</b><br/>
            • Menghitung 5 sub-indeks terstandarisasi dan menggabungkannya dengan bobot baku:<br/>
              <b>40% Kekeringan & ENSO</b> + <b>24% Kelembapan 850/700 hPa</b> + <b>15% Awan/Presipitasi</b> + <b>12% Labilitas (LI)</b> + <b>9% Angin 850 hPa</b>.
        </div>
        <div class="flow-arrow">⬇</div>
        <div class="flow-decision">
            <b>TAHAP 4 — Klasifikasi Keputusan Operasional Harian (Skor Akhir 0–100)</b><br/>
            Evaluasi ambang batas kelayakan eksekusi penyemaian awan per Kabupaten/Kota
        </div>
        """, unsafe_allow_html=True)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.success("**🟢 Skor ≥ 75: START**\n\nPrioritas 1. Kering ekstrem & atmosfer sangat konvektif. Layak eksekusi penyemaian segera.")
    with d2:
        st.info("**🔵 Skor 60 – 74,9: LANJUT**\n\nPrioritas 2. Kondisi mendekati ideal. Siapkan armada pesawat & pantau radar cuaca.")
    with d3:
        st.warning("**🟡 Skor 45 – 59,9: MONITORING**\n\nPrioritas 3. Baru satu faktor dominan. Pantau pertumbuhan awan lokal sebelum sortie.")
    with d4:
        st.error("**🔴 Skor < 45: OFF**\n\nNon-Prioritas. Wilayah sudah basah alami atau langit cerah tanpa bibit awan.")

    st.markdown("<div class='flow-arrow'>⬇</div>", unsafe_allow_html=True)
    col_o1, col_o2, col_o3 = st.columns([0.15, 0.7, 0.15])
    with col_o2:
        st.markdown("""
        <div class="flow-step">
            <b>TAHAP 5 — Visualisasi Interaktif & Pelaporan Posko OMC</b><br/>
            • Peta choropleth spasial 502 Kab/Kota dengan garis batas Provinsi & sorotan wilayah fokus.<br/>
            • Tabel peringkat prioritas otomatis, grafik tren prakiraan 7 hari ke depan, diagram radar 5 komponen, dan ekspor laporan <code>.CSV</code>.
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# TAB 4: MINI MENU - MANUAL PENGGUNAAN & AMBANG BATAS KEPUTUSAN
# ==============================================================================
with tab_manual:
    st.subheader("📖 Manual Tata Cara Penggunaan & Kriteria Ambang Batas")

    col_m1, col_m2 = st.columns([1.05, 0.95], gap="large")

    with col_m1:
        st.markdown("#### 1. Tata Cara Penggunaan Dashboard")
        st.markdown("""
1. **Tentukan Cakupan Wilayah (Bilah Sisi Kiri):**
   * Pilih cakupan makro pada dropdown **Cakupan Pulau / Nasional** (misalnya *Seluruh Indonesia* atau *Jawa*).
   * Gunakan **Filter Provinsi** apabila ingin mempersempit analisis ke satu provinsi tertentu.
   * Pilih **Kabupaten/Kota Fokus Grafik Harian** untuk menampilkan analisis tren 7 hari ke depan dan diagram radar pada bagian bawah halaman.
2. **Atur Tanggal Operasi & Parameter Peta:**
   * Pilih **Tanggal Target Operasi** mulai dari hari ini hingga prakiraan **H+6**.
   * Pilih **Parameter Warna Peta** (default: *Skor Kelayakan & Prioritas OMC*, atau ganti ke *SPI-1*, *HTH*, *RH 850/700 hPa*, atau *Lifted Index* untuk melihat distribusi tiap variabel).
   * Atur tampilan label nama kabupaten/kota atau sorotan garis batas fokus jika diperlukan.
3. **Klik Tombol Konfirmasi `✅ Oke`:**
   * Tekan tombol **`✅ Oke`** di bagian bawah formulir parameter agar sistem memperbarui peta spasial, tabel peringkat, dan seluruh grafik sesuai pilihan terbaru.
4. **Evaluasi Hasil & Unduh Laporan:**
   * Amati 6 kartu ringkasan di bagian atas untuk melihat status rekomendasi cepat (`START`, `LANJUT`, `MONITORING`, atau `OFF`).
   * Gunakan grafik **Tren Skor OMC vs Hujan** untuk memilih hari dengan peluang keberhasilan tertinggi dalam 7 hari ke depan, lalu klik **Unduh Laporan (.CSV)** untuk arsip posko.
        """)

    with col_m2:
        st.markdown("#### 2. Kriteria Ambang Batas Keputusan Operasional")
        st.markdown("""
| Rentang Skor | Status Rekomendasi | Interpretasi Fisik & Tindakan Operasional Posko |
| :---: | :--- | :--- |
| **$\ge 75{,}0$** | **START (Prioritas 1)** | **Layak Eksekusi Segera:** Defisit kekeringan tinggi bertemu dengan atmosfer lembap dan labil. Segera jadwalkan *sortie* penerbangan penyemaian awan pada sel konvektif target. |
| **$60{,}0 \text{ – } 74{,}9$** | **LANJUT (Prioritas 2)** | **Siaga Operasi:** Potensi kekeringan dan bibit awan sudah memadai namun belum mencapai puncak optimal. Siapkan armada dan bahan semai (*NaCl*) sambil memantau citra satelit Himawari-9 dan radar cuaca. |
| **$45{,}0 \text{ – } 59{,}9$** | **MONITORING (Prioritas 3)** | **Pemantauan Lokal:** Zona transisi di mana baru satu aspek yang menonjol (misalnya wilayah sangat kering tetapi langit masih cerah/stabil). Tahan armada dan pantau perkembangan awan lokal. |
| **$< 45{,}0$** | **OFF / Non-Prioritas** | **Tidak Direkomendasikan:** Wilayah dalam kondisi basah/normal atau tidak tersedia awan target yang memenuhi syarat penyemaian. |
        """)

        st.markdown("#### 3. Catatan Validasi & Batasan Teknis")
        st.markdown("""
* **Ekstraksi Spasial $0{,}25^\circ$ ($\approx 27{,}8\text{ km}$):** Setiap kabupaten/kota dipetakan menggunakan titik representatif di dalam poligon daratan (`representative_point()`) ke sel grid NOAA GFS terdekat. Dua wilayah administratif berukuran kecil yang bertetangga dalam satu kotak grid $27{,}8 \times 27{,}8\text{ km}$ dapat memiliki nilai atmosfer yang identik.
* **Fungsi DSS:** Status yang dihasilkan merupakan **alat bantu perencanaan awal** berbasis model numerik global dan tetap wajib divalidasi dengan observasi radar cuaca Doppler serta keselamatan penerbangan sebelum pesawat lepas landas.
        """)
