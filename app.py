import os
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
# 1. KONFIGURASI HALAMAN & GAYA VISUAL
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
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 12px 16px;
        border-radius: 10px;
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
# 3. PENGAMBILAN DATA OTOMATIS OPEN-METEO GFS (60 HARI LALU + 7 HARI DEPAN)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_gfs_all_provinces():
    lats = ",".join(str(p[2]) for p in PROVINSI_META)
    lons = ",".join(str(p[3]) for p in PROVINSI_META)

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

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lats}&longitude={lons}"
        f"&hourly={hourly_vars}"
        f"&past_days=60&forecast_days=7"
        f"&timezone=Asia%2FJakarta"
    )

    req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Indonesia-38Prov/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_list = json.loads(resp.read().decode("utf-8"))

    if isinstance(raw_list, dict):
        raw_list = [raw_list]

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
            if ch < 1.0:
                streak += 1
            else:
                streak = 0
            cdd_list.append(streak)
        daily["CDD_Berjalan_Hari"] = cdd_list

        roll_30 = daily["CH_Harian_mm"].rolling(30, min_periods=7).sum()
        mean_r = roll_30.mean()
        std_r = roll_30.std() if roll_30.std() > 1e-3 else 1.0
        daily["Indeks_Kekeringan_30H"] = ((roll_30 - mean_r) / std_r).clip(-3.0, 3.0)

        daily["Provinsi"] = prov
        daily["Pulau"] = pulau
        daily["Jenis"] = np.where(daily["Tanggal"] < wib_now, "Historis 60 Hari", "Prakiraan 7 Hari")
        all_daily.append(daily)

    df_all = pd.concat(all_daily, ignore_index=True)
    return df_all, wib_now

# ==============================================================================
# 4. PERHITUNGAN SKOR KELAYAKAN & PRIORITAS OMC HARIAN (0–100)
# ==============================================================================
def hitung_skor_omc(df, w_kering, w_awan, w_li, w_rh_lapisan, w_angin):
    d = df.copy()

    s_cdd = np.clip((d["CDD_Berjalan_Hari"] / 21.0) * 100.0, 0, 100)
    s_spi = np.clip((-d["Indeks_Kekeringan_30H"] / 2.0) * 100.0, 0, 100)
    sub_kekeringan = 0.6 * s_cdd + 0.4 * s_spi

    s_cloud = np.clip((d["Tutupan_Awan_Pct"] / 85.0) * 100.0, 0, 100)
    s_show = np.clip((d["Showers_mm"] / 8.0) * 100.0, 0, 100)
    sub_awan = 0.65 * s_cloud + 0.35 * s_show

    sub_li = np.clip(((2.0 - d["Lifted_Index_C"]) / 6.0) * 100.0, 0, 100)

    rh_mid = 0.55 * d["RH_850_Pct"] + 0.45 * d["RH_700_Pct"]
    sub_rh = np.clip(((rh_mid - 50.0) / 38.0) * 100.0, 0, 100)

    sub_angin = np.where(
        d["Angin_850_kmj"] <= 25.0,
        100.0,
        np.clip(100.0 - (d["Angin_850_kmj"] - 25.0) * 2.5, 0, 100)
    )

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
# 5. SIDEBAR KONTROL & FILTER
# ==============================================================================
with st.sidebar:
    st.title("🌦️ DSS Operasional OMC")
    st.caption("Integrasi Kebutuhan Kekeringan & Prakiraan Atmosfer Harian NOAA GFS (38 Provinsi)")

    if st.button("🔄 Perbarui Data GFS Terbaru", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Menarik data atmosfer 38 provinsi dari Open-Meteo GFS..."):
        df_raw, wib_today = fetch_gfs_all_provinces()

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
            "RH_850_Pct",
            "RH_700_Pct",
            "Lifted_Index_C",
            "Tutupan_Awan_Pct",
            "CH_Harian_mm",
            "CDD_Berjalan_Hari"
        ],
        format_func=lambda k: {
            "Skor_OMC": "Skor Kelayakan & Prioritas OMC (0–100)",
            "RH_850_Pct": "Kelembapan Udara 850 hPa (%)",
            "RH_700_Pct": "Kelembapan Udara 700 hPa (%)",
            "Lifted_Index_C": "Ketidakstabilan Lifted Index (°C)",
            "Tutupan_Awan_Pct": "Tutupan Awan Target (%)",
            "CH_Harian_mm": "Prakiraan Curah Hujan Harian (mm)",
            "CDD_Berjalan_Hari": "Hari Tanpa Hujan / CDD Berjalan (Hari)"
        }[k]
    )

    show_map_labels = st.checkbox("Tampilkan Label Nama Wilayah di Peta", value=(sel_pulau != "Seluruh Indonesia"))
    if show_map_labels:
        show_map_values = st.checkbox("Sertakan Nilai Angka pada Label Peta", value=True)
    else:
        show_map_values = False
    highlight_focus = st.checkbox("Sorot Batas Provinsi Fokus di Peta", value=True)

    st.subheader("3. Uji Sensitivitas Bobot (%)")
    w_kering = st.slider("Kebutuhan Kekeringan (CDD & SPI)", 0, 60, 30, 5)
    w_awan = st.slider("Tutupan Awan & Showers", 0, 50, 25, 5)
    w_li = st.slider("Labilitas Atmosfer (Lifted Index)", 0, 50, 20, 5)
    w_rh = st.slider("Kelembapan 850 & 700 hPa", 0, 50, 15, 5)
    w_angin = st.slider("Stabilitas Angin 850 hPa", 0, 30, 10, 5)

df_scored = hitung_skor_omc(df_raw, w_kering, w_awan, w_li, w_rh, w_angin)
df_hari_ini = df_scored[df_scored["Tanggal"] == sel_tgl].copy()
if sel_pulau != "Seluruh Indonesia":
    df_hari_ini = df_hari_ini[df_hari_ini["Pulau"] == sel_pulau]

df_hari_ini = df_hari_ini.sort_values("Skor_OMC", ascending=False).reset_index(drop=True)
df_hari_ini["Peringkat"] = df_hari_ini.index + 1

# ==============================================================================
# 6. HEADER & RINGKASAN EKSEKUTIF
# ==============================================================================
st.title("🛰️ Sistem Pendukung Keputusan (DSS) Prioritas & Start-Off OMC Harian")
st.caption(
    f"Sumber Data Otomatis: Model Numerik NOAA GFS via Open-Meteo (38 Provinsi) | "
    f"Target Evaluasi: **{sel_tgl.strftime('%d %B %Y')}** | Kawasan: **{sel_pulau}**"
)

row_fokus = df_scored[(df_scored["Provinsi"] == sel_prov) & (df_scored["Tanggal"] == sel_tgl)].iloc[0]
top_prov = df_hari_ini.iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"Skor OMC ({sel_prov})", f"{row_fokus['Skor_OMC']}/100", row_fokus["Status_Operasi"])
c2.metric("RH 850 / 700 hPa", f"{row_fokus['RH_850_Pct']:.0f}% / {row_fokus['RH_700_Pct']:.0f}%", "Target ≥ 70%")
c3.metric("Lifted Index Min", f"{row_fokus['Lifted_Index_C']:.1f} °C", "Konvektif < -2°C")
c4.metric("Tutupan Awan / CH", f"{row_fokus['Tutupan_Awan_Pct']:.0f}%", f"{row_fokus['CH_Harian_mm']:.1f} mm/hari")
c5.metric("Prioritas #1 Kawasan", top_prov["Provinsi"], f"Skor {top_prov['Skor_OMC']}/100")

if row_fokus["Skor_OMC"] >= 75:
    st.success(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Kelembapan lapisan 850 hPa ({row_fokus['RH_850_Pct']:.0f}%) dan labilitas atmosfer (LI {row_fokus['Lifted_Index_C']:.1f}°C) "
        f"sangat mendukung pertumbuhan awan target dengan HTH berjalan {int(row_fokus['CDD_Berjalan_Hari'])} hari."
    )
elif row_fokus["Skor_OMC"] >= 60:
    st.info(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Potensi awan konvektif cukup memadai (Tutupan awan {row_fokus['Tutupan_Awan_Pct']:.0f}%, Angin 850 hPa {row_fokus['Angin_850_kmj']:.0f} km/jam). "
        f"Siapkan armada penyemaian sambil memantau citra satelit/radar cuaca terkini."
    )
elif row_fokus["Skor_OMC"] >= 45:
    st.warning(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Kesiapan atmosfer masih bersifat moderat (RH 850 hPa {row_fokus['RH_850_Pct']:.0f}%, LI {row_fokus['Lifted_Index_C']:.1f}°C). "
        f"Disarankan pemantauan perkembangan awan lokal sebelum sortie penerbangan."
    )
else:
    st.error(
        f"**Rekomendasi Operasi ({sel_prov} — {sel_tgl.strftime('%d %b %Y')}): {row_fokus['Status_Operasi']}** | "
        f"Parameter atmosfer atau kebutuhan kekeringan belum memenuhi ambang kelayakan penyemaian awan pada tanggal ini."
    )

st.divider()

# ==============================================================================
# 7. PETA SEBARAN SPASIAL & TABEL PERINGKAT HARIAN
# ==============================================================================
col_map, col_rank = st.columns([1.45, 1.0])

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
        "RH_850_Pct": ("YlGnBu", 45, 95, "RH 850 hPa (%)"),
        "RH_700_Pct": ("YlGnBu", 35, 95, "RH 700 hPa (%)"),
        "Lifted_Index_C": ("RdYlBu_r", -6, 4, "Lifted Index (°C)"),
        "Tutupan_Awan_Pct": ("Blues", 10, 100, "Tutupan Awan (%)"),
        "CH_Harian_mm": ("PuBuGn", 0, 30, "Curah Hujan Harian (mm)"),
        "CDD_Berjalan_Hari": ("OrRd", 0, 25, "Hari Tanpa Hujan (Hari)"),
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
                val_txt = f"{r[map_var]:.1f}" if map_var in ["Lifted_Index_C", "CH_Harian_mm", "Skor_OMC"] else f
