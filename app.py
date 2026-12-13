import os
from pathlib import Path
import re
import json
import hashlib
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# 1. KONFIGURASI HALAMAN & GAYA VISUAL ADAPTIF (LIGHT & DARK MODE)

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
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.32);
        border-left: 4px solid #0284c7;
        padding: 12px 14px;
        border-radius: 10px;
        font-size: 0.84rem;
        line-height: 1.5;
        margin-bottom: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)


# 2. PEMETAAN PULAU & PEMUATAN GEOJSON KABUPATEN/KOTA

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

    # Perbaiki geometri invalid sebelum dissolve
    gdf["geometry"] = gdf["geometry"].make_valid()
    gdf = gdf[~gdf["geometry"].is_empty & gdf["geometry"].notna()].copy()

    gdf = gdf.dissolve(by=["Provinsi", "KabKota", "Pulau"], as_index=False)
    gdf["geometry"] = gdf["geometry"].make_valid()

    # Buat layer batas Provinsi
    try:
        gdf_temp = gdf[["Provinsi", "geometry"]].copy()
        gdf_temp["geometry"] = gdf_temp["geometry"].buffer(0)
        gdf_prov_border = gdf_temp.dissolve(by=["Provinsi"], as_index=False)[["Provinsi", "geometry"]]
    except Exception:
        gdf_prov_border = None

    return gdf, gdf_prov_border


# 3. PENGAMBILAN INDEKS ENSO (NOAA ONI / NINO 3.4) OTOMATIS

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


# 4. MEMUAT DATA NOAA GFS 0.25° (30 HARI HISTORIS + 7 HARI PRAKIRAAN)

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

    # Fallback ringan jika parquet belum tersedia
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


# 5. PERHITUNGAN SKOR KELAYAKAN & PRIORITAS OMC HARIAN
#    (OPSI A: BOBOT BAKU 50% KEKERINGAN + 50% ATMOSFER, HTH 14 HARI, PENALTI HUJAN & DROUGHT GATE)

def batas(x):
    return np.clip(x, 0.0, 1.0)


SPI_KATEGORI = [
    "Extreme Drought", "Severe Drought", "Moderate Drought", "Mild Drought",
    "Normal", "Mildly Wet", "Moderately Wet", "Severely Wet", "Extremely Wet"
]
SPI_WARNA = dict(zip(SPI_KATEGORI, [
    "#99000d", "#e34a33", "#fdae61", "#fee08b", "#b8d99a",
    "#d1e5f0", "#67a9cf", "#2166ac", "#08306b"
]))
SPI_WARNA["Data tidak tersedia"] = "#808080"
# Bobot SPI-1 maksimal 19 poin (bertingkat pada fase drought, 0 pada normal & wet)
SPI_SKOR = dict(zip(SPI_KATEGORI, [19.0, 14.25, 9.5, 4.75, 0.0, 0.0, 0.0, 0.0, 0.0]))
SPI_RENTANG = dict(zip(SPI_KATEGORI, [
    "SPI ≤ −2", "−2 < SPI ≤ −1.5", "−1.5 < SPI ≤ −1", "−1 < SPI < −0.5",
    "−0.5 ≤ SPI ≤ 0.5", "0.5 < SPI < 1", "1 ≤ SPI < 1.5", "1.5 ≤ SPI < 2", "SPI ≥ 2"
]))


def klasifikasi_spi(spi):
    x = pd.to_numeric(spi, errors="coerce").astype(float)
    valid = np.isfinite(x)
    kondisi = [
        valid & (x <= -2.0),
        valid & (x > -2.0) & (x <= -1.5),
        valid & (x > -1.5) & (x <= -1.0),
        valid & (x > -1.0) & (x < -0.5),
        valid & (x >= -0.5) & (x <= 0.5),
        valid & (x > 0.5) & (x < 1.0),
        valid & (x >= 1.0) & (x < 1.5),
        valid & (x >= 1.5) & (x < 2.0),
        valid & (x >= 2.0),
    ]
    return pd.Series(np.select(kondisi, SPI_KATEGORI, default="Data tidak tersedia"), index=x.index)


def hitung_skor_omc(df, oni_val, w_kering, w_awan, w_li, w_rh_lapisan, w_angin):
    d = df.copy()

    # 1. Sub-skor Kekeringan & Iklim (baku 50 poin: HTH 24 [maks 14 hari] + SPI 19 + ENSO 7)
    p_hth = 24.0 * batas(d["CDD_Berjalan_Hari"] / 14.0)
    d["Kategori_SPI"] = klasifikasi_spi(d["SPI_1"])
    d["Skor_SPI"] = d["Kategori_SPI"].map(SPI_SKOR)
    p_spi = d["Skor_SPI"]
    p_enso = 7.0 * batas((oni_val + 0.5) / 2.0)
    sub_kekeringan = ((p_hth + p_spi + p_enso) / 50.0) * 100.0

    # 2. Sub-skor Bibit Awan Konvektif (baku 14 poin: Awan 8 + Showers 6; tanpa poin CH lebat)
    p_gfs = (
        8.0 * np.minimum(d["Tutupan_Awan_Pct"] / 100.0, 1.0) +
        6.0 * np.minimum(d["Showers_mm"] / 10.0, 1.0)
    )
    sub_awan = (p_gfs / 14.0) * 100.0

    # 3. Sub-skor Labilitas Atmosfer / LI (baku 10 poin)
    sub_li = batas((2.0 - d["Lifted_Index_C"]) / 6.0) * 100.0

    # 4. Sub-skor RH 850 & RH 700 terpisah (baku 20 poin: 10 + 10)
    p_rh850 = 10.0 * batas((d["RH_850_Pct"] - 40.0) / 45.0)
    p_rh700 = 10.0 * batas((d["RH_700_Pct"] - 35.0) / 45.0)
    sub_rh = ((p_rh850 + p_rh700) / 20.0) * 100.0

    # 5. Sub-skor Angin 850 hPa Kurva Trapesium (baku 6 poin)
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
    skor_dasar = (
        w_kering * sub_kekeringan +
        w_awan * sub_awan +
        w_li * sub_li +
        w_rh_lapisan * sub_rh +
        w_angin * sub_angin
    ) / total_w

    # 6. Penalti Hujan Alami (Rainfall Suppression):
    #    Jika CH > 5 mm, skor dikurangi bertahap hingga -20 poin saat CH >= 20 mm
    penalti_hujan = 20.0 * batas((d["CH_Harian_mm"] - 5.0) / 15.0)
    skor = np.clip(skor_dasar - penalti_hujan, 0.0, 100.0)

    # 7. Drought Gate (Syarat Wajib Kekeringan):
    #    - Wilayah basah (SPI > +0.5 atau CH >= 10 mm) dikunci ke OFF (maks 35.0)
    #    - Wilayah normal tanpa defisit (SPI >= -0.5 dan HTH < 7 hari) dibatasi maks 44.9 (OFF)
    kondisi_basah = (d["SPI_1"] > 0.5) | (d["CH_Harian_mm"] >= 10.0)
    kondisi_tidak_kering = (d["SPI_1"] >= -0.5) & (d["CDD_Berjalan_Hari"] < 7)

    skor = np.where(kondisi_basah, np.minimum(skor, 35.0), skor)
    skor = np.where((~kondisi_basah) & kondisi_tidak_kering, np.minimum(skor, 44.9), skor)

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
    d.loc[d["Skor_OMC"].isna(), "Status_Operasi"] = "Data tidak lengkap"
    return d


# 5A. GENERATOR LAPORAN PDF

LAPORAN_STATUS = ["START (Prioritas 1)", "LANJUT (Prioritas 2)",
                  "MONITORING (Prioritas 3)", "OFF / Non-Prioritas", "Data tidak lengkap"]
LAPORAN_AMBANG = ["Skor >= 75", "60 <= skor < 75", "45 <= skor < 60", "Skor < 45", "Skor tidak tersedia"]
LAPORAN_TINDAK = ["Prioritas evaluasi kesiapan operasi", "Siaga dan koordinasi", "Pantau perkembangan awan", "Non-prioritas (wilayah basah/tidak kering)", "Lengkapi data sebelum penilaian"]


def format_laporan(value, digits=1):
    if pd.isna(value):
        return "-"
    if isinstance(value, (int, float, np.number)):
        return f"{value:.{digits}f}" if np.isfinite(value) else "-"
    return str(value)


def buat_laporan_pdf(df_hari, df_tren, gdf, row, tanggal, cakupan, meta, oni, fase,
                     periode, bobot, narasi, sertakan_peta=True):
    from io import BytesIO
    from xml.sax.saxutils import escape as xml_escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
                                   Spacer, Table, LongTable, TableStyle, Image,
                                   PageBreak, NextPageTemplate, KeepTogether)
    from PIL import Image as PILImage
    if df_hari.empty:
        raise ValueError("Tidak ada data pada cakupan dan tanggal terpilih.")
    navy = colors.HexColor("#153650")
    teal = colors.HexColor("#087C83")
    grey = colors.HexColor("#536578")
    pale = colors.HexColor("#EDF4F7")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="OMCTitle", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=navy, spaceAfter=10))
    styles.add(ParagraphStyle(name="OMCH", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=navy, spaceBefore=12, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle(name="OMCBody", fontName="Helvetica", fontSize=9.3, leading=13.4, spaceAfter=7, textColor=navy))
    styles.add(ParagraphStyle(name="OMCSmall", parent=styles["OMCBody"], fontSize=8, leading=11, textColor=grey))
    styles.add(ParagraphStyle(name="OMCCell", fontName="Helvetica", fontSize=7.4, leading=9.4, textColor=navy, splitLongWords=True))
    styles.add(ParagraphStyle(name="OMCHeadCell", parent=styles["OMCCell"], fontName="Helvetica-Bold", textColor=colors.white))

    def safe(s):
        return xml_escape(str(s)).replace("\n", "<br/>")

    def para(s, style="OMCBody"):
        return Paragraph(safe(s), styles[style])

    def heading(s):
        return para(s, "OMCH")

    def table(headers, rows, widths):
        body = [[para(h, "OMCHeadCell") for h in headers]]
        body += [[para(v, "OMCCell") for v in rr] for rr in rows]
        t = LongTable(body, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=True)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, 0), .7, teal),
            ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#CBD5E1")),
        ]))
        return t

    buf = BytesIO()
    dicetak = datetime.now(timezone(timedelta(hours=7))).strftime("%d-%m-%Y %H:%M WIB")

    def dekorasi(canvas, doc):
        w, h = doc.pagesize if not hasattr(doc, 'pageTemplate') else doc.pageTemplate.pagesize
        canvas.saveState()
        canvas.setFillColor(navy)
        canvas.rect(0, h - 13, w, 13, fill=1, stroke=0)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(36, h - 29, "DSS OPERASIONAL OMC  |  LAPORAN ANALISIS")
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.line(36, 35, w - 36, 35)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(grey)
        canvas.drawString(36, 23, f"Target {tanggal:%d-%m-%Y}  |  Dicetak {dicetak}")
        canvas.drawRightString(w - 36, 23, f"Halaman {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=46, bottomMargin=48,
                          title="Laporan Prospek Operasi Modifikasi Cuaca", author="DSS Operasional OMC")
    for nama, ukuran in [("portrait", A4), ("landscape", landscape(A4))]:
        w, h = ukuran
        doc.addPageTemplates(PageTemplate(id=nama, pagesize=ukuran,
            frames=[Frame(36, 48, w - 72, h - 94, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=dekorasi))
    W = A4[0] - 72
    LW = landscape(A4)[0] - 72
    story = []

    def halaman(nama="portrait"):
        story.extend([NextPageTemplate(nama), PageBreak()])

    def fit_image(raw, maxw, maxh):
        stream = BytesIO(raw)
        with PILImage.open(stream) as im:
            w, h = im.size
        stream.seek(0)
        scale = min(maxw / w, maxh / h)
        return Image(stream, width=w * scale, height=h * scale, hAlign="CENTER")

    def fig_bytes(fig):
        out = BytesIO()
        try:
            fig.savefig(out, format="png", dpi=155, bbox_inches="tight", facecolor="white")
            return out.getvalue()
        finally:
            plt.close(fig)

    def num(k, digits=1):
        return format_laporan(row.get(k), digits)

    counts = df_hari["Status_Operasi"].value_counts()
    story.append(para("Rekomendasi Prospek Pelaksanaan Operasi Modifikasi Cuaca (OMC)", "OMCTitle"))
    story.append(para("Laporan hasil pengolahan DSS | Dokumen analisis, bukan penerbitan resmi BMKG", "OMCSmall"))
    story.append(table(["Cakupan", "Tanggal target", "Wilayah fokus"], [[cakupan, tanggal.strftime("%d-%m-%Y"), f"{row['KabKota']}, {row['Provinsi']}"]], [W * .30, W * .22, W * .48]))
    story.append(Spacer(1, 8))
    story.append(para(f"Sumber dataset: {meta.get('resolusi', 'Tidak tersedia')}. Pembaruan: {meta.get('updated_wib', 'Tidak tersedia')}. Indeks ONI: {format_laporan(oni, 2)} °C ({fase}; {periode}).", "OMCSmall"))
    story.append(heading("I. Analisis cuaca dan rekomendasi prospek OMC"))
    story.append(para(f"Sebanyak {len(df_hari)} kabupaten/kota dianalisis berdasarkan skor gabungan seimbang kebutuhan kekeringan (50%) dan kondisi atmosfer (50%) dengan reduksi hujan alami serta syarat wajib defisit kekeringan. Distribusi status pada tanggal target disajikan berikut."))
    story.append(table(["Status DSS", "Jumlah", "Interpretasi"], [[k, str(int(counts.get(k, 0))), v] for k, v in zip(LAPORAN_STATUS, LAPORAN_TINDAK)], [W * .35, W * .13, W * .52]))
    story.append(Spacer(1, 8))
    for status, judul in zip(LAPORAN_STATUS[:3], ["Wilayah START", "Wilayah LANJUT", "Wilayah MONITORING"]):
        subset = df_hari[df_hari["Status_Operasi"] == status].head(5)
        nama = "; ".join(f"{r.KabKota} ({r.Provinsi}, {format_laporan(r.Skor_OMC)})" for r in subset.itertuples())
        story.append(para(f"{judul} (maksimal lima teratas): {nama or 'Tidak ada'}."))
    story.append(heading("II. Rekomendasi prospek untuk wilayah fokus"))
    story.append(para(f"{row['KabKota']}, {row['Provinsi']}: skor {num('Skor_OMC')}/100; status {row['Status_Operasi']}. SPI {num('SPI_1', 2)} ({row['Kategori_SPI']}), HTH {num('CDD_Berjalan_Hari', 0)} hari, curah hujan {num('CH_Harian_mm')} mm, tutupan awan {num('Tutupan_Awan_Pct')}%, RH 850/700 hPa {num('RH_850_Pct')}%/{num('RH_700_Pct')}%, LI {num('Lifted_Index_C')} °C, dan angin 850 hPa {num('Angin_850_kmj')} km/jam."))
    if narasi.get("cuaca") or narasi.get("kekeringan") or narasi.get("rekomendasi"):
        for k, label in [("kekeringan", "Analisis kekeringan"), ("cuaca", "Analisis dinamika atmosfer"), ("rekomendasi", "Catatan rekomendasi analis")]:
            if narasi.get(k, "").strip():
                story.append(heading(label))
                story.append(para(narasi[k].strip()))
    story.append(para("Status DSS merupakan hasil penyaringan berbasis bobot, bukan izin penyemaian. Verifikasi data, awan target, kondisi lapangan, dan keselamatan operasional tetap diperlukan. SPI pada mode fallback merupakan proksi tujuh harian; metode SPI pada data lokal mengikuti dataset yang digunakan.", "OMCSmall"))
    halaman("landscape")
    story.append(heading("Lampiran 1 - Data analisis dan peringkat kabupaten/kota"))
    story.append(para(f"Seluruh wilayah dalam cakupan {cakupan}, tanggal {tanggal:%d-%m-%Y}. Urutan sesuai tabel DSS.", "OMCSmall"))
    cols = ["Peringkat", "KabKota", "Provinsi", "Skor_OMC", "Status_Operasi", "SPI_1", "Kategori_SPI", "Skor_SPI", "CDD_Berjalan_Hari"]
    rows = [[format_laporan(r[c], 0 if c in ["Peringkat", "CDD_Berjalan_Hari"] else 2 if c == "SPI_1" else 1) for c in cols] for _, r in df_hari.iterrows()]
    story.append(table(["#", "Kabupaten/kota", "Provinsi", "Skor OMC", "Status", "SPI", "Kategori SPI", "Poin SPI", "HTH (hari)"], rows, [30, 130, 110, 60, 125, 55, 125, 60, LW - 695]))
    halaman("landscape")
    story.append(heading("Lampiran 1 (lanjutan) - Parameter meteorologi"))
    cols = ["Peringkat", "KabKota", "Provinsi", "CH_Harian_mm", "Showers_mm", "Tutupan_Awan_Pct", "RH_850_Pct", "RH_700_Pct", "Lifted_Index_C", "Angin_850_kmj"]
    rows = [[format_laporan(r[c], 0 if c == "Peringkat" else 1) for c in cols] for _, r in df_hari.iterrows()]
    story.append(table(["#", "Kabupaten/kota", "Provinsi", "CH (mm)", "Showers (mm)", "Awan (%)", "RH 850 (%)", "RH 700 (%)", "LI (°C)", "Angin 850 (km/jam)"], rows, [28, 125, 110, 64, 70, 70, 70, 70, 60, LW - 667]))
    halaman("portrait")
    story.append(heading("Lampiran 2 - Matriks logika keputusan dan pembobotan"))
    story.append(table(["Status", "Ambang skor", "Logika tindak lanjut", "Jumlah"], [[k, a, v, str(int(counts.get(k, 0)))] for k, a, v in zip(LAPORAN_STATUS, LAPORAN_AMBANG, LAPORAN_TINDAK)], [W * .30, W * .23, W * .36, W * .11]))
    story.append(Spacer(1, 10))
    story.append(heading("Bobot aktif pada saat laporan dibuat"))
    names = ["Kekeringan & ENSO (HTH 24, SPI 19, ONI 7)", "Bibit Awan (Awan 8, Showers 6)", "Lifted Index", "RH 850/700 hPa (10 + 10)", "Angin 850 hPa"]
    denom = max(sum(bobot), 1e-6)
    story.append(table(["Komponen", "Bobot input", "Bobot ternormalisasi (%)"], [[k, format_laporan(v, 1), format_laporan(100 * v / denom, 2)] for k, v in zip(names, bobot)], [W * .55, W * .19, W * .26]))
    story.append(heading("Klasifikasi SPI dan poin DSS"))
    story.append(table(["Kategori", "Threshold", "Poin SPI"], [[k, SPI_RENTANG[k].replace("≤", "<=").replace("≥", ">=").replace("−", "-"), format_laporan(SPI_SKOR[k], 2)] for k in SPI_KATEGORI[::-1]], [W * .4, W * .4, W * .2]))
    story.append(para("Poin SPI adalah pembobotan DSS, bukan bagian dari definisi SPI. Wilayah basah (SPI > 0.5 atau hujan >= 10 mm) dikunci ke status OFF.", "OMCSmall"))
    halaman("portrait")
    story.append(heading("Lampiran 3 - Peta spasial DSS"))
    if sertakan_peta:
        geom = gdf.merge(df_hari, on=["KabKota", "Provinsi", "Pulau"], how="inner")
        if geom.empty:
            story.append(para("Peta tidak tersedia: tidak ada pasangan data dan batas wilayah."))
        else:
            for i, (field, label, cmap, lo, hi) in enumerate([
                ("Skor_OMC", "Skor kelayakan OMC (0-100)", "YlOrRd", 35, 85),
                ("SPI_1", "Klasifikasi SPI", None, None, None),
                ("CH_Harian_mm", "Curah hujan (mm)", "PuBuGn", 0, None),
                ("RH_850_Pct", "Kelembapan 850 hPa (%)", "YlGnBu", 0, 100),
                ("RH_700_Pct", "Kelembapan 700 hPa (%)", "YlGnBu", 0, 100),
                ("Tutupan_Awan_Pct", "Tutupan awan (%)", "Blues", 0, 100),
            ]):
                if i and i % 2 == 0:
                    halaman()
                    story.append(heading("Lampiran 3 (lanjutan) - Peta spasial DSS"))
                fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
                try:
                    if field == "SPI_1":
                        geom.plot(ax=ax, color=geom["Kategori_SPI"].map(SPI_WARNA).fillna("#808080"), edgecolor="#64748b", linewidth=.25)
                        ax.legend(handles=[Patch(facecolor=SPI_WARNA[k], label=k) for k in SPI_KATEGORI] + [Patch(facecolor="#808080", label="Data tidak tersedia")], loc="lower center", bbox_to_anchor=(.5, -.14), ncol=4, fontsize=6.5, frameon=False)
                    else:
                        vals = pd.to_numeric(geom[field], errors="coerce")
                        if vals.notna().any():
                            geom.plot(
                                ax=ax,
                                column=field,
                                cmap=cmap,
                                vmin=lo,
                                vmax=hi if hi is not None else max(float(vals.max()), 1),
                                legend=True,
                                legend_kwds={"orientation": "horizontal", "shrink": .65, "pad": .02, "extend": "neither"},
                                edgecolor="#64748b",
                                linewidth=.25,
                                missing_kwds={"color": "#808080"},
                            )
                        else:
                            geom.plot(ax=ax, color="#808080", edgecolor="#64748b", linewidth=.25)
                            ax.set_title("Data tidak tersedia", fontsize=10)
                    ax.set_axis_off()
                    img = fit_image(fig_bytes(fig), W, 270)
                    story.append(KeepTogether([para(f"{label} | {tanggal:%d-%m-%Y}", "OMCSmall"), img, Spacer(1, 8)]))
                finally:
                    plt.close(fig)
    else:
        story.append(para("Lampiran peta DSS tidak dipilih."))
    story.append(para("Sumber: dataset meteorologi DSS dan batas administrasi yang dimuat dashboard.", "OMCSmall"))
    halaman("portrait")
    story.append(heading("Lampiran 4 - Dinamika atmosfer dan profil wilayah fokus"))
    story.append(para(f"{row['KabKota']}, {row['Provinsi']} | Maksimal 7 tanggal sejak target.", "OMCSmall"))
    tren = df_tren.sort_values("Tanggal").head(7)
    if not tren.empty:
        x = np.arange(len(tren))
        ticks = pd.to_datetime(tren["Tanggal"]).dt.strftime("%d/%m")
        fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
        ax.bar(x, tren["CH_Harian_mm"], color="#79B9D4", label="Hujan (mm)")
        ax.set_ylabel("Hujan (mm)")
        ax2 = ax.twinx()
        ax2.plot(x, tren["Skor_OMC"], "o-", color="#C66528", label="Skor OMC")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Skor OMC")
        ax.set_xticks(x, ticks)
        ax.grid(axis="y", alpha=.2)
        ax2.axhline(75, color="#087C83", linestyle="--", linewidth=.7)
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        story.append(para("Tren skor OMC dan curah hujan", "OMCSmall"))
        story.append(fit_image(fig_bytes(fig), W, 205))
        fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
        for c, label, color in [("RH_850_Pct", "RH 850", "#087C83"), ("RH_700_Pct", "RH 700", "#2469A0"), ("Tutupan_Awan_Pct", "Awan", "#8293A3")]:
            ax.plot(x, tren[c], "o-", label=label, color=color)
        ax.set_ylim(0, 105)
        ax.set_ylabel("RH / awan (%)")
        ax.set_xticks(x, ticks)
        ax.grid(axis="y", alpha=.2)
        ax2 = ax.twinx()
        ax2.plot(x, tren["Lifted_Index_C"], "s--", color="#C66528", label="LI")
        ax2.set_ylabel("LI (°C)")
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        ax2.legend(loc="lower right", fontsize=8)
        story.append(para("Kelembapan, tutupan awan dan Lifted Index", "OMCSmall"))
        story.append(fit_image(fig_bytes(fig), W, 205))
    else:
        story.append(para("Tidak ada data tren sejak tanggal target."))
    story.append(heading("Profil sub-skor pada tanggal target"))
    fields = ["Sub_Kekeringan", "Sub_Awan", "Sub_Labilitas", "Sub_RH_Lapisan", "Sub_Angin"]
    story.append(table(["Komponen", "Sub-skor (0-100)"], [[k, num(f)] for k, f in zip(names, fields)], [W * .72, W * .28]))
    doc.build(story)
    return buf.getvalue()


# 6. SIDEBAR KONTROL & FILTER BERTINGKAT

for _key in ("omc_show_report", "omc_show_guide"):
    st.session_state.setdefault(_key, False)


def kembali_ke_peta():
    st.session_state["omc_show_report"] = False
    st.session_state["omc_show_guide"] = False


def buka_laporan():
    st.session_state["omc_show_report"] = True
    st.session_state["omc_show_guide"] = False


def buka_panduan():
    st.session_state["omc_show_report"] = False
    st.session_state["omc_show_guide"] = True


def pindah_halaman_panduan(delta, jumlah):
    st.session_state["omc_guide_page"] = max(1, min(jumlah,
        st.session_state.get("omc_guide_page", 1) + delta))


@st.cache_data(show_spinner=False)
def render_halaman_pdf(pdf_bytes: bytes) -> list[bytes]:
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        hasil = []
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            hasil.append(pix.tobytes("png"))
        return hasil
    except Exception:
        return []


def tampilkan_panduan_pengguna():
    st.title("📘 Panduan Pengguna")
    st.caption("Informasi dan panduan penggunaan dashboard DSS Prioritas & Start-Off OMC")

    base_dir = Path(__file__).resolve().parent
    kandidat_folder = [
        p for root in [base_dir, base_dir.parent]
        if root.is_dir()
        for p in root.iterdir()
        if p.is_dir() and p.name.lower() == "panduan"
    ]

    kandidat_pdf = []
    for f in kandidat_folder:
        kandidat_pdf.extend(sorted(f.glob("*.pdf")))
        kandidat_pdf.extend(sorted(f.glob("*.PDF")))
    for root in [base_dir, base_dir.parent]:
        if root.is_dir():
            kandidat_pdf.extend(sorted(root.glob("*Capstone*.pdf")))
            kandidat_pdf.extend(sorted(root.glob("*Capstone*.PDF")))

    pdf = kandidat_pdf[0] if kandidat_pdf else None
    if pdf is None or not pdf.is_file():
        st.error("File panduan belum tersedia. Pastikan file PDF sudah diunggah ke folder panduan/.")
        st.button("Kembali ke Peta", key="omc_guide_back_empty", on_click=kembali_ke_peta)
        return

    pdf_bytes = pdf.read_bytes()
    with st.container(border=True):
        info, unduh = st.columns([2, 1], gap="medium")
        with info:
            st.markdown("**Panduan Pengguna DSS Operasional OMC — Kelompok 15**")
            st.caption("Dokumen Panduan • PDF • Prosedur penggunaan, metodologi, ambang batas, dan referensi")
        with unduh:
            st.download_button(
                "📥 Unduh Panduan (PDF)",
                data=pdf_bytes,
                file_name="Panduan_Pengguna_DSS_OMC_Kelompok_15.pdf",
                mime="application/pdf",
                width="stretch",
                key="omc_download_guide",
            )

    with st.expander("Catatan penggunaan versi dashboard ini", expanded=False):
        st.write(
            "Filter langsung memperbarui visualisasi tanpa tombol konfirmasi. Bobot dikunci pada komposisi seimbang "
            "50% Kekeringan & Iklim (HTH 24, SPI 19, ENSO 7) dan 50% Kesiapan Atmosfer (RH 20, Awan & Showers 14, "
            "LI 10, Angin 6) dengan ambang HTH 14 hari, penalti hujan alami, serta syarat wajib defisit kekeringan."
        )
        st.caption(
            "Metode SPI klimatologis dalam dokumen berbeda dari proksi SPI tujuh harian yang digunakan ketika "
            "dashboard berada dalam mode fallback."
        )

    folder_hal = next((p for p in pdf.parent.iterdir() if p.is_dir() and p.name.lower() == "halaman"), None)
    file_png = sorted(folder_hal.glob("*.png")) if folder_hal else []
    gambar_halaman = [p.read_bytes() for p in file_png] if file_png else render_halaman_pdf(pdf_bytes)

    if gambar_halaman:
        jumlah = len(gambar_halaman)
        if not 1 <= st.session_state.get("omc_guide_page", 1) <= jumlah:
            st.session_state["omc_guide_page"] = 1
        st.session_state.setdefault("omc_guide_page", 1)
        bagian = {
            1: "Prosedur penggunaan",
            2: "Pengaturan dan evaluasi",
            3: "Metodologi SPI",
            4: "Rumus SPI",
            5: "Klasifikasi SPI dan ENSO",
            6: "Parameter atmosfer dan diagram alir",
            7: "Pembobotan parameter",
            8: "Ambang batas parameter",
            9: "Klasifikasi keputusan",
            10: "Daftar pustaka",
            11: "Halaman akhir",
        }
        dengan = st.columns([1, 3, 1], gap="small")
        with dengan[0]:
            st.button(
                "‹ Sebelumnya",
                disabled=st.session_state["omc_guide_page"] <= 1,
                on_click=pindah_halaman_panduan,
                args=(-1, jumlah),
                width="stretch",
                key="omc_guide_prev",
            )
        with dengan[1]:
            pilihan = st.selectbox(
                "Pilih halaman",
                list(range(1, jumlah + 1)),
                format_func=lambda n: f"Halaman {n} — {bagian.get(n, '')}",
                key="omc_guide_page",
                label_visibility="collapsed",
            )
        with dengan[2]:
            st.button(
                "Berikutnya ›",
                disabled=st.session_state["omc_guide_page"] >= jumlah,
                on_click=pindah_halaman_panduan,
                args=(1, jumlah),
                width="stretch",
                key="omc_guide_next",
            )
        st.caption(f"Halaman {pilihan} dari {jumlah} • Pratinjau dokumen asli")
        with st.container(border=True):
            st.image(gambar_halaman[pilihan - 1], width="stretch")
    else:
        st.info("Pratinjau halaman tidak aktif (pastikan `pymupdf` tercantum di `requirements.txt`). Dokumen PDF tetap dapat diunduh melalui tombol di atas.")

    st.button("Kembali ke Peta", key="omc_guide_back_main", on_click=kembali_ke_peta)


with st.sidebar:
    st.title("🌦️ DSS Operasional OMC")
    panel_kontrol = st.container()
    st.subheader("5. Panduan Pengguna")
    st.caption("Prosedur penggunaan, metodologi, dan referensi dashboard.")
    if st.session_state["omc_show_guide"]:
        st.button("Kembali ke Peta", key="omc_guide_back_sidebar", on_click=kembali_ke_peta, width="stretch")
    else:
        st.button("📘 Buka Panduan Pengguna", key="omc_guide_open", on_click=buka_panduan, width="stretch")

if st.session_state["omc_show_guide"]:
    tampilkan_panduan_pengguna()
    if not st.session_state.get("omc_data_loaded", False):
        with panel_kontrol:
            st.caption("Kontrol analisis tersedia saat kembali ke peta dan data berhasil dimuat.")
        st.stop()

# Definisi bobot penilaian baku (terkunci 100%: Opsi A — 50% Kekeringan + 50% Atmosfer)
w_kering = 50.0
w_awan = 14.0
w_li = 10.0
w_rh = 20.0
w_angin = 6.0

with panel_kontrol:
    gdf_all_kab, gdf_prov_border = load_geojson_kabkota()
    st.caption(f"Skala Kabupaten/Kota ({len(gdf_all_kab)} Wilayah) • NOAA GFS & ENSO")

    if st.button("🔄 Muat Ulang Cache Tampilan", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    try:
        df_raw, wib_today, gfs_meta = load_gfs_025_dataset(gdf_all_kab)
        oni_val, enso_fase, enso_period = fetch_enso_noaa()
        st.session_state["omc_data_loaded"] = True
    except Exception as e:
        st.error(f"Gagal memuat dataset GFS: {e}")
        st.info("Pastikan workflow GitHub Actions sudah selesai (centang hijau) lalu klik Muat Ulang Cache.")
        st.stop()

    st.subheader("1. Filter Cakupan & Tanggal")
    pulau_opts = ["Seluruh Indonesia", "Sumatera", "Jawa", "Bali & Nusa Tenggara", "Kalimantan", "Sulawesi", "Maluku & Papua"]
    sel_pulau = st.selectbox("Cakupan Pulau / Nasional:", pulau_opts, index=0)

    df_step1 = df_raw if sel_pulau == "Seluruh Indonesia" else df_raw[df_raw["Pulau"] == sel_pulau]
    prov_opts = ["Semua Provinsi"] + sorted(df_step1["Provinsi"].unique())
    sel_prov = st.selectbox("Filter Provinsi (Opsional):", prov_opts, index=0)

    df_step2 = df_step1 if sel_prov == "Semua Provinsi" else df_step1[df_step1["Provinsi"] == sel_prov]
    kab_list = sorted(df_step2["KabKota"].unique())
    sel_kab = st.selectbox("Kabupaten/Kota Fokus Grafik Harian:", kab_list, index=0)

    tgl_tersedia = sorted(df_raw[df_raw["Tanggal"] >= wib_today]["Tanggal"].unique())
    if not tgl_tersedia:
        tgl_tersedia = sorted(df_raw["Tanggal"].unique())[-7:]

    sel_tgl = st.selectbox(
        "Tanggal Target Operasi:",
        tgl_tersedia,
        format_func=lambda x: f"{x.strftime('%d %b %Y')} ({'Hari Ini' if x == wib_today else f'H+{(x - wib_today).days}'})"
    )

    st.subheader("2. Layer & Tampilan Peta")
    map_var = st.selectbox(
        "Layer / Parameter Peta:",
        [
            "Skor_OMC",
            "SPI_1",
            "CDD_Berjalan_Hari",
            "RH_850_Pct",
            "RH_700_Pct",
            "Lifted_Index_C",
            "Tutupan_Awan_Pct",
            "CH_Harian_mm",
        ],
        format_func=lambda k: {
            "Skor_OMC": "Skor Kelayakan & Prioritas OMC (0–100)",
            "SPI_1": "Indeks SPI (9 Kategori)",
            "CDD_Berjalan_Hari": "Hari Tanpa Hujan / HTH (Hari)",
            "RH_850_Pct": "Kelembapan Udara 850 hPa (%)",
            "RH_700_Pct": "Kelembapan Udara 700 hPa (%)",
            "Lifted_Index_C": "Ketidakstabilan Lifted Index (°C)",
            "Tutupan_Awan_Pct": "Tutupan Awan Target (%)",
            "CH_Harian_mm": "Prakiraan Curah Hujan Harian (mm)",
        }[k],
        key="omc_layer_peta",
        on_change=kembali_ke_peta,
    )

    show_map_labels = st.checkbox("Tampilkan Label Nama Kab/Kota di Peta", value=(sel_prov != "Semua Provinsi"))
    if show_map_labels:
        show_map_values = st.checkbox("Sertakan Nilai Angka pada Label Peta", value=True)
    else:
        show_map_values = False
    highlight_focus = st.checkbox("Sorot Batas Kab/Kota Fokus di Peta", value=True)

    st.subheader("3. Bobot Penilaian Baku")
    st.markdown("""
    <div class="locked-box">
        🔒 <b>Komposisi Bobot Tetap (100%):</b><br/>
        • <b>50% Kekeringan &amp; Iklim</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">HTH 14-Hr (24%) • SPI-1 (19%) • ENSO (7%)</span><br/>
        • <b>20% Kelembapan Lapisan</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">RH 850 hPa (10%) • RH 700 hPa (10%)</span><br/>
        • <b>14% Bibit Awan Konvektif</b><br/>
        &nbsp;&nbsp;<span style="opacity:0.85;">Tutupan Awan (8%) • Showers (6%)</span><br/>
        • <b>10% Labilitas Atmosfer (LI)</b><br/>
        • <b>6% Stabilitas Angin 850 hPa</b><br/>
        • <b>Penalti Hujan &amp; Drought Gate</b>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("4. Unduh Laporan")
    st.caption("Laporan PDF mengikuti wilayah, tanggal target, dan bobot aktif.")
    if st.session_state["omc_show_report"]:
        st.button("Kembali ke Peta", key="omc_back_map", on_click=kembali_ke_peta, width="stretch")
    else:
        st.button("📄 Unduh Laporan", key="omc_open_report", on_click=buka_laporan, type="primary", width="stretch")

if st.session_state["omc_show_guide"]:
    st.stop()

df_scored = hitung_skor_omc(df_raw, oni_val, w_kering, w_awan, w_li, w_rh, w_angin)
df_hari_ini = df_scored[df_scored["Tanggal"] == sel_tgl].copy()
if sel_pulau != "Seluruh Indonesia":
    df_hari_ini = df_hari_ini[df_hari_ini["Pulau"] == sel_pulau]
if sel_prov != "Semua Provinsi":
    df_hari_ini = df_hari_ini[df_hari_ini["Provinsi"] == sel_prov]

df_hari_ini = df_hari_ini.sort_values(["Skor_OMC", "CDD_Berjalan_Hari"], ascending=[False, False]).reset_index(drop=True)
df_hari_ini["Peringkat"] = df_hari_ini.index + 1


# 7. HEADER, STAMP SIKLUS GFS & RINGKASAN EKSEKUTIF

judul_cakupan = sel_prov if sel_prov != "Semua Provinsi" else sel_pulau
st.title("🛰️ Sistem Pendukung Keputusan (DSS) Prioritas & Start-Off OMC")
st.markdown(
    f"<div class='status-pill'>📡 Resolusi: <b>{gfs_meta['resolusi']}</b> &nbsp;|&nbsp; "
    f"🕒 Siklus Data GFS: <b>{gfs_meta['updated_wib']}</b> &nbsp;|&nbsp; "
    f"🗺️ Cakupan: <b>{judul_cakupan} ({len(df_hari_ini)} Kab/Kota)</b></div>",
    unsafe_allow_html=True
)

if str(gfs_meta.get("resolusi", "")).startswith("Mode Fallback"):
    st.warning("Mode fallback: indeks SPI menggunakan akumulasi hujan 7 hari dengan standardisasi periode pendek, bukan SPI-1 klimatologis 30 hari.")

if df_hari_ini.empty:
    st.info("Data tidak tersedia pada cakupan dan tanggal target yang dipilih.")
    st.stop()

fokus_tersedia = df_hari_ini[df_hari_ini["KabKota"] == sel_kab]
if fokus_tersedia.empty:
    st.info("Data kabupaten/kota fokus tidak tersedia pada tanggal target. Pilih wilayah atau tanggal lain.")
    st.stop()
row_fokus = fokus_tersedia.iloc[0]
top_kab = df_hari_ini.iloc[0]

# HALAMAN KHUSUS UNDUH LAPORAN
if st.session_state["omc_show_report"]:
    st.header("📄 Unduh Laporan")
    st.markdown("**Laporan Prospek Operasi Modifikasi Cuaca (PDF)**")
    st.caption("Laporan mengikuti cakupan, tanggal target, wilayah fokus dan bobot aktif.")
    with st.container(border=True):
        st.markdown("**Cakupan laporan**")
        c_lap1, c_lap2, c_lap3 = st.columns([1, 1, 1])
        c_lap1.write(f"**Wilayah:** {judul_cakupan}")
        c_lap2.write(f"**Tanggal target:** {sel_tgl:%d-%m-%Y}")
        c_lap3.write(f"**Jumlah wilayah:** {len(df_hari_ini)} kab/kota")
        st.caption(f"Kabupaten/kota fokus: {row_fokus['KabKota']}, {row_fokus['Provinsi']}")
    with st.expander("Pengaturan laporan & catatan analisis", expanded=True):
        draft = st.session_state.get("omc_pdf_draft", {})
        for field, default in {"pdf_kering": "", "pdf_cuaca": "", "pdf_rek": "", "pdf_peta": True}.items():
            if field not in st.session_state:
                st.session_state[field] = draft.get(field, default)
        st.caption("Catatan bersifat opsional dan dicetak sebagai masukan analis, bukan hasil perhitungan otomatis.")
        cat_kering = st.text_area("Analisis kekeringan (SPI, HTH, ENSO)", key="pdf_kering", placeholder="Tambahkan interpretasi kebutuhan peningkatan curah hujan...")
        cat_cuaca = st.text_area("Analisis dinamika atmosfer", key="pdf_cuaca", placeholder="Tambahkan interpretasi hujan, awan, kelembapan, LI dan angin...")
        cat_rek = st.text_area("Catatan rekomendasi operasi", key="pdf_rek", placeholder="Tambahkan catatan wilayah dan tindak lanjut...")
        pdf_peta = st.checkbox("Sertakan lampiran peta spasial DSS", key="pdf_peta")
        st.session_state["omc_pdf_draft"] = {
            "pdf_kering": cat_kering, "pdf_cuaca": cat_cuaca, "pdf_rek": cat_rek,
            "pdf_peta": pdf_peta,
        }
        st.caption("Lampiran tabel memuat seluruh kabupaten/kota pada cakupan dan tanggal target yang dipilih.")
        pdf_bobot = [w_kering, w_awan, w_li, w_rh, w_angin]
        pdf_narasi = {"kekeringan": cat_kering, "cuaca": cat_cuaca, "rekomendasi": cat_rek}
        pdf_tren = df_scored[(df_scored["KabKota"] == row_fokus["KabKota"]) & (df_scored["Provinsi"] == row_fokus["Provinsi"]) & (df_scored["Tanggal"] >= sel_tgl)].copy()
        pdf_sig = hashlib.sha256((df_hari_ini.to_csv(index=False) + pdf_tren.to_csv(index=False) + repr((judul_cakupan, sel_tgl, row_fokus["KabKota"], row_fokus["Provinsi"], gfs_meta, oni_val, enso_fase, enso_period, pdf_bobot, pdf_narasi, pdf_peta))).encode("utf-8")).hexdigest()
        if st.button("Buat laporan PDF", type="primary", width="stretch", key="buat_pdf"):
            st.session_state.pop("omc_pdf_hasil", None)
            try:
                with st.spinner("Menyusun tabel, peta dan grafik laporan..."):
                    pdf_bytes = buat_laporan_pdf(df_hari_ini, pdf_tren, gdf_all_kab, row_fokus, sel_tgl, judul_cakupan, gfs_meta, oni_val, enso_fase, enso_period, pdf_bobot, pdf_narasi, pdf_peta)
                st.session_state["omc_pdf_hasil"] = (pdf_sig, pdf_bytes)
            except ImportError:
                st.error("Library ReportLab atau Pillow belum tersedia. Jalankan: py -m pip install reportlab pillow")
            except Exception as e:
                st.error(f"Gagal membuat laporan PDF: {e}")
        pdf_hasil = st.session_state.get("omc_pdf_hasil")
        if pdf_hasil and pdf_hasil[0] == pdf_sig:
            st.success("Laporan PDF siap diunduh.")
            safe_cakupan = re.sub(r"[^A-Za-z0-9_-]+", "_", judul_cakupan)
            st.download_button("📥 Unduh laporan PDF", data=pdf_hasil[1], file_name=f"Laporan_OMC_{safe_cakupan}_{sel_tgl:%Y%m%d}.pdf", mime="application/pdf", width="stretch", key="unduh_pdf")
        elif pdf_hasil:
            st.info("Pilihan atau isi laporan berubah. Buat laporan PDF kembali untuk memperbarui hasil.")
    st.stop()

jml_start = int((df_hari_ini["Skor_OMC"] >= 75).sum())
jml_lanjut = int(((df_hari_ini["Skor_OMC"] >= 60) & (df_hari_ini["Skor_OMC"] < 75)).sum())
jml_mon = int(((df_hari_ini["Skor_OMC"] >= 45) & (df_hari_ini["Skor_OMC"] < 60)).sum())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(f"Skor OMC ({sel_kab})", f"{row_fokus['Skor_OMC']}/100", row_fokus["Status_Operasi"])
c2.metric("Indeks SPI-1 & HTH", f"SPI {row_fokus['SPI_1']:+.2f}",
          f"{row_fokus['Kategori_SPI']} • HTH {int(row_fokus['CDD_Berjalan_Hari'])} Hari",
          delta_color="off")
c3.metric(f"Indeks ENSO ({enso_period})", f"ONI {oni_val:+.2f}°C", enso_fase)
c4.metric("RH 850 / 700 hPa", f"{row_fokus['RH_850_Pct']:.0f}% / {row_fokus['RH_700_Pct']:.0f}%", f"LI {row_fokus['Lifted_Index_C']:.1f}°C")
c5.metric("Prioritas #1 Wilayah", f"{top_kab['KabKota']}", f"{top_kab['Provinsi']} ({top_kab['Skor_OMC']})")
c6.metric("Status Operasi Cakupan", f"{jml_start} START", f"{jml_lanjut} Lanjut • {jml_mon} Mon")

if pd.isna(row_fokus["Skor_OMC"]):
    st.warning(f"Data tidak lengkap untuk {sel_kab}. Skor dan rekomendasi operasi belum dapat ditentukan.")
elif row_fokus["Skor_OMC"] >= 75:
    st.success(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Defisit kekeringan tinggi (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}, ENSO {enso_fase}) "
        f"bertemu dengan atmosfer konvektif lembap (RH 850 hPa {row_fokus['RH_850_Pct']:.0f}%, LI {row_fokus['Lifted_Index_C']:.1f}°C)."
    )
elif row_fokus["Skor_OMC"] >= 60:
    st.info(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Wilayah mengalami defisit kekeringan dengan potensi awan konvektif memadai (Tutupan awan {row_fokus['Tutupan_Awan_Pct']:.0f}%, SPI-1 {row_fokus['SPI_1']:+.2f}). "
        f"Siapkan armada penyemaian sambil memantau citra satelit/radar cuaca terkini."
    )
elif row_fokus["Skor_OMC"] >= 45:
    st.warning(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Wilayah sudah menunjukkan urgensi kekeringan (HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, SPI-1 {row_fokus['SPI_1']:+.2f}) namun bibit awan/kelembapan masih terbatas. "
        f"Disarankan pemantauan perkembangan awan lokal sebelum sortie penerbangan."
    )
else:
    st.error(
        f"**Rekomendasi Operasi ({sel_kab}, {row_fokus['Provinsi']} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Wilayah dalam kondisi basah/normal atau sudah turun hujan alami (SPI: {row_fokus['Kategori_SPI']} {row_fokus['SPI_1']:+.2f}, HTH {int(row_fokus['CDD_Berjalan_Hari'])} hari, CH {row_fokus['CH_Harian_mm']:.1f} mm)."
    )

st.divider()

# 8. PETA SEBARAN SPASIAL & TABEL PERINGKAT KABUPATEN/KOTA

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
        "Skor_OMC": ("YlOrRd", 35, 85, "Skor Kelayakan OMC (0–100)"),
        "SPI_1": ("RdYlBu", -2.5, 2.5, "Indeks SPI-1 (Merah = Kering, Biru = Basah)"),
        "CDD_Berjalan_Hari": ("OrRd", 0, 15, "Hari Tanpa Hujan / HTH (Hari)"),
        "RH_850_Pct": ("YlGnBu", 45, 95, "RH 850 hPa (%)"),
        "RH_700_Pct": ("YlGnBu", 35, 95, "RH 700 hPa (%)"),
        "Lifted_Index_C": ("RdYlBu_r", -6, 4, "Lifted Index (°C)"),
        "Tutupan_Awan_Pct": ("Blues", 10, 100, "Tutupan Awan (%)"),
        "CH_Harian_mm": ("PuBuGn", 0, 30, "Curah Hujan Harian (mm)"),
    }
    cmap_name, vmin, vmax, cbar_label = cmap_dict[map_var]

    if map_var == "SPI_1":
        gdf_plot.plot(
            ax=ax, color=gdf_plot["Kategori_SPI"].map(SPI_WARNA),
            edgecolor="#ffffff",
            linewidth=0.18 if sel_prov == "Semua Provinsi" else 0.65,
        )
        handles = [Patch(facecolor=SPI_WARNA[k], edgecolor="#ffffff", linewidth=0.4,
                         label=f"{k}\n{SPI_RENTANG[k]}") for k in SPI_KATEGORI]
        if (gdf_plot["Kategori_SPI"] == "Data tidak tersedia").any():
            handles.append(Patch(facecolor=SPI_WARNA["Data tidak tersedia"], label="Data tidak tersedia"))
        leg = ax.legend(handles=handles, title="Klasifikasi SPI-1", loc="upper center",
                        bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7,
                        title_fontsize=9, facecolor="#0e1117", edgecolor="#4b5563",
                        labelcolor="white", framealpha=1.0)
        leg.get_title().set_color("white")
        fig_map.subplots_adjust(bottom=0.30 if len(handles) == 10 else 0.25)
    else:
        gdf_plot.plot(
            column=map_var,
            ax=ax,
            cmap=cmap_name,
            vmin=vmin,
            vmax=vmax,
            edgecolor="#ffffff",
            linewidth=0.18 if sel_prov == "Semua Provinsi" else 0.65,
            legend=True,
            legend_kwds={
                "label": cbar_label,
                "orientation": "horizontal",
                "shrink": 0.62,
                "pad": 0.025,
                "extend": "neither",
            }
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

    if map_var != "SPI_1" and len(fig_map.axes) > 1:
        cbar = fig_map.axes[-1]
        cbar.xaxis.label.set_color("white")
        cbar.tick_params(colors="white", labelsize=8)

    st.pyplot(fig_map, width="stretch")
    plt.close(fig_map)

with col_rank:
    st.subheader(f"🏆 Peringkat Prioritas ({len(df_hari_ini)} Kab/Kota)")
    tampil_cols = ["Peringkat", "KabKota", "Provinsi", "Skor_OMC", "Status_Operasi", "CDD_Berjalan_Hari", "SPI_1", "Kategori_SPI", "Skor_SPI"]
    df_disp = df_hari_ini[tampil_cols].rename(columns={
        "Peringkat": "#",
        "KabKota": "Kabupaten/Kota",
        "Skor_OMC": "Skor",
        "Status_Operasi": "Rekomendasi",
        "CDD_Berjalan_Hari": "HTH (Hr)",
        "SPI_1": "SPI-1",
        "Kategori_SPI": "Kategori SPI",
        "Skor_SPI": "Skor SPI (0–19)"
    })
    st.dataframe(df_disp, width="stretch", hide_index=True, height=375)

    csv_dl = df_hari_ini.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Unduh Laporan OMC {judul_cakupan} ({sel_tgl.strftime('%d-%m-%Y')}).CSV",
        data=csv_dl,
        file_name=f"Rekomendasi_OMC_{judul_cakupan.replace(' ', '_')}_{sel_tgl}.csv",
        mime="text/csv",
        width="stretch"
    )

st.divider()

# 9. GRAFIK PRAKIRAAN HARIAN KE DEPAN & PROFIL SUB-SKOR KAB/KOTA FOKUS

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
    st.plotly_chart(fig_skor, width="stretch")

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
    st.plotly_chart(fig_atm, width="stretch")

with g3:
    kategori_radar = ["Kekeringan & ENSO", "Bibit Awan", "Labilitas (LI)", "RH 850/700", "Angin 850"]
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
    st.plotly_chart(fig_radar, width="stretch")


# 10. CATATAN METODOLOGI & VALIDASI AKADEMIK

with st.expander("📘 Catatan Metodologi Ilmiah, Siklus Pembaruan Data & Kriteria Ambang Batas"):
    st.markdown(r"""
- **Pemrosesan Spasial Seragam $0{,}25^\circ \times 0{,}25^\circ$ ($\approx 27{,}8\text{ km}$):** Seluruh Kabupaten/Kota di Indonesia dipetakan ke grid asli model cuaca numerik global **NOAA GFS** dan dipadukan dengan indeks telekoneksi **ONI / Niño 3.4 NOAA**. Pembaruan data otomatis terjadwal mengikuti siklus rilis 6-jaman GFS (00, 06, 12, dan 18 UTC).
- **Komposisi Skor Seimbang (Baku 50% Kekeringan + 50% Atmosfer):**
  - **Kebutuhan Kekeringan & ENSO (50 poin):** HTH/CDD berjalan (maks 24 poin bila $\ge 14\text{ hari}$), SPI (maks 19 poin; skor bertingkat menurut kategori di bawah), dan indeks ONI NOAA (maks 7 poin bila El Niño kuat $\ge +1{,}5^\circ\text{C}$).
  - **Bibit Awan Konvektif (14 poin):** Tutupan awan (maks 8 poin) dan *convective showers* (maks 6 poin). Curah hujan harian tidak diberi poin positif agar hujan lebat tidak menaikkan prioritas.
  - **Labilitas Atmosfer / LI (10 poin):** Maksimum 10 poin bila $\text{LI} \le -4^\circ\text{C}$ (0 bila $\ge +2^\circ\text{C}$).
  - **Kelembapan 850 & 700 hPa (20 poin):** Masing-masing 10 poin untuk $\text{RH}_{850} \ge 85\%$ dan $\text{RH}_{700} \ge 80\%$.
  - **Stabilitas Angin 850 hPa (6 poin):** Kurva trapesium ideal pada kecepatan **$10–25\text{ km/jam}$** (0 bila $\le 5$ atau $\ge 50\text{ km/jam}$).
- **Penalti Hujan Alami & Syarat Wajib Kekeringan (*Drought Gate*):**
  - **Reduksi Hujan Alami:** Apabila prakiraan curah hujan harian melebihi $5\text{ mm}$, skor total dikurangi secara linear hingga **$-20\text{ poin}$** pada hujan $\ge 20\text{ mm/hari}$.
  - **Penguncian Wilayah Basah/Normal:** Wilayah dalam fase basah ($\text{SPI} > +0{,}5$ atau hujan $\ge 10\text{ mm/hari}$) otomatis dikunci ke kategori **OFF / Non-Prioritas**, dan wilayah tanpa defisit kekeringan ($\text{SPI} \ge -0{,}5$ dan $\text{HTH} < 7\text{ hari}$) dibatasi maksimal $44{,}9$ (**OFF**) sehingga hanya wilayah dengan defisit kekeringan nyata yang dapat menempati peringkat prioritas.
- **Klasifikasi Keputusan Harian:** **START ($\ge 75$)** = Layak eksekusi penyemaian segera; **LANJUT ($60–74{,}9$)** = Siaga operasi / koordinasi armada; **MONITORING ($45–59{,}9$)** = Wilayah kering, pantau pertumbuhan awan lokal; **OFF ($< 45$)** = Wilayah basah/normal atau tidak memenuhi syarat operasi.
    """)
    st.markdown("**Threshold SPI dan skor kebutuhan OMC (baku 0–19 poin):**")
    st.dataframe(pd.DataFrame({
        "Kategori SPI": SPI_KATEGORI[::-1],
        "Threshold": [SPI_RENTANG[k] for k in SPI_KATEGORI[::-1]],
        "Skor SPI (0–19)": [SPI_SKOR[k] for k in SPI_KATEGORI[::-1]],
    }), hide_index=True, width="stretch")
    st.caption("Skor 0–19 adalah pembobotan kebutuhan kekeringan pada DSS, bukan standar klasifikasi SPI. "
               "Mode fallback memakai akumulasi hujan 7 hari dan standardisasi periode pendek, "
               "sehingga bukan SPI-1 klimatologis 30 hari.")
