import io
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Dashboard Evaluasi Kebutuhan Hujan & Prioritas OMC",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_all_data():
    df_hist = pd.read_csv("data/Dataset_DSS_OMC_1996_2025.csv")
    df_hist["Tanggal"] = pd.to_datetime(df_hist["Tanggal"])
    df_hist["Sumber_Data"] = "Historis (1996–2025)"

    path_proj = "data/Proyeksi_DSS_OMC_2026_2030.csv"
    if os.path.exists(path_proj):
        df_proj = pd.read_csv(path_proj)
        df_proj["Tanggal"] = pd.to_datetime(df_proj["Tanggal"])
        df_proj["Sumber_Data"] = "Proyeksi (2026–2030)"
        df_all = pd.concat([df_hist, df_proj], ignore_index=True)
    else:
        df_all = df_hist.copy()

    df_all["KEY"] = df_all["Provinsi"].astype(str).str.strip().str.upper()
    return df_all

@st.cache_data
def load_peta():
    gdf = gpd.read_file("data/Indonesia_Provinsi_Clean.geojson")
    gdf["KEY"] = gdf["Provinsi"].astype(str).str.strip().str.upper()
    return gdf

def petakan_pulau(nama):
    p = str(nama).upper()
    if any(k in p for k in ["JAKARTA", "JAWA", "BANTEN", "YOGYAKARTA"]):
        return "Pulau Jawa"
    if any(k in p for k in ["ACEH", "SUMATERA", "SUMATRA", "RIAU", "JAMBI", "BENGKULU", "LAMPUNG", "BANGKA"]):
        return "Pulau Sumatera"
    if "KALIMANTAN" in p:
        return "Pulau Kalimantan"
    if any(k in p for k in ["SULAWESI", "GORONTALO"]):
        return "Pulau Sulawesi"
    if any(k in p for k in ["BALI", "NUSA TENGGARA"]):
        return "Bali & Nusa Tenggara"
    if any(k in p for k in ["MALUKU", "PAPUA", "IRIAN"]):
        return "Maluku & Papua"
    return "Lainnya"

def hitung_skor_dan_rank(df_in, weights):
    df_out = df_in.copy()
    total_w = max(sum(weights.values()), 1)

    s_spi3 = np.clip((-df_out["SPI_3_Mean"] / 2.0) * 100, 0, 100)
    s_spi3_min = np.clip((-df_out["SPI_3_Min"] / 2.5) * 100, 0, 100)
    s_cdd = np.clip((df_out["CDD_Max_Hari"] / 30.0) * 100, 0, 100)
    s_anom = np.clip((-df_out["Anomali_CH_mm"] / 150.0) * 100, 0, 100)
    s_rh = np.clip(((df_out["RH_Mean_Pct"] - 65.0) / 20.0) * 100, 0, 100)

    df_out["Skor_Kebutuhan_Hujan"] = (
        (weights["SPI3_Mean"] * s_spi3 +
         weights["SPI3_Min"] * s_spi3_min +
         weights["CDD"] * s_cdd +
         weights["Anomali"] * s_anom +
         weights["RH"] * s_rh) / total_w
    ).round(2)

    df_out["Peringkat"] = df_out["Skor_Kebutuhan_Hujan"].rank(ascending=False, method="min").astype(int)
    return df_out

def kategori_prioritas(skor):
    if pd.isna(skor):
        return "Data Tidak Lengkap"
    elif skor >= 65:
        return "Prioritas 1 (Sangat Tinggi)"
    elif skor >= 45:
        return "Prioritas 2 (Tinggi)"
    elif skor >= 25:
        return "Prioritas 3 (Sedang)"
    return "Non-Prioritas"

df_all = load_all_data()
df_all["Pulau"] = df_all["Provinsi"].apply(petakan_pulau)
gdf_indo = load_peta()

nama_bulan = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}

# ==============================================================================
# SIDEBAR KIRI: FILTER WILAYAH, PERIODE, SKENARIO & KALIBRASI BOBOT
# ==============================================================================
st.sidebar.title("🔍 Filter & Kontrol Dashboard")

st.sidebar.subheader("1. Filter Wilayah")
pilihan_pulau = st.sidebar.selectbox(
    "Kawasan / Pulau:",
    ["Seluruh Indonesia", "Pulau Jawa", "Pulau Sumatera", "Pulau Kalimantan", "Pulau Sulawesi", "Bali & Nusa Tenggara", "Maluku & Papua"],
    index=1
)

if pilihan_pulau == "Seluruh Indonesia":
    daftar_prov = sorted(df_all["Provinsi"].unique())
else:
    daftar_prov = sorted(df_all[df_all["Pulau"] == pilihan_pulau]["Provinsi"].unique())

pilih_prov_multi = st.sidebar.multiselect(
    "Filter Provinsi Spesifik (Kosong = Semua di Kawasan):",
    options=daftar_prov,
    default=[]
)
target_provinsi = pilih_prov_multi if len(pilih_prov_multi) > 0 else daftar_prov

provinsi_fokus = st.sidebar.selectbox(
    "Wilayah Fokus Grafik Time Series & Proyeksi:",
    options=target_provinsi,
    index=0
)

st.sidebar.markdown("---")
st.sidebar.subheader("2. Filter Skenario")
pilih_skenario = st.sidebar.selectbox(
    "Pilih Skenario Analisis:",
    [
        "Proyeksi SARIMA (2026–2030)",
        "Historis Aktual (1996–2025)",
        "Skenario Komposit El Niño",
        "Skenario Komposit Netral",
        "Skenario Komposit La Niña"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.subheader("3. Filter Periode")
if pilih_skenario == "Proyeksi SARIMA (2026–2030)":
    tahun_opsi = sorted(df_all[df_all["Tahun"] >= 2026]["Tahun"].unique())
    pilih_tahun = st.sidebar.selectbox("Tahun Proyeksi:", tahun_opsi, index=0)
    pilih_bulan = st.sidebar.selectbox("Bulan Proyeksi:", list(range(1, 13)), format_func=lambda m: nama_bulan[m], index=7)
    df_view = df_all[(df_all["Tahun"] == pilih_tahun) & (df_all["Bulan"] == pilih_bulan) & (df_all["Provinsi"].isin(target_provinsi))].copy()
    label_periode = f"Proyeksi {nama_bulan[pilih_bulan]} {pilih_tahun}"

elif pilih_skenario == "Historis Aktual (1996–2025)":
    tahun_opsi = sorted(df_all[df_all["Tahun"] <= 2025]["Tahun"].unique(), reverse=True)
    idx_2015 = tahun_opsi.index(2015) if 2015 in tahun_opsi else 0
    pilih_tahun = st.sidebar.selectbox("Tahun Historis:", tahun_opsi, index=idx_2015)
    pilih_bulan = st.sidebar.selectbox("Bulan Historis:", list(range(1, 13)), format_func=lambda m: nama_bulan[m], index=9)
    df_view = df_all[(df_all["Tahun"] == pilih_tahun) & (df_all["Bulan"] == pilih_bulan) & (df_all["Provinsi"].isin(target_provinsi))].copy()
    label_periode = f"Historis {nama_bulan[pilih_bulan]} {pilih_tahun}"

else:
    map_fase = {
        "Skenario Komposit El Niño": "El Nino",
        "Skenario Komposit Netral": "Netral",
        "Skenario Komposit La Niña": "La Nina"
    }
    fase_target = map_fase[pilih_skenario]
    pilih_bulan = st.sidebar.selectbox("Bulan (Komposit 30 Tahun):", list(range(1, 13)), format_func=lambda m: nama_bulan[m], index=7)
    df_sub = df_all[(df_all["Tahun"] <= 2025) & (df_all["Fase_ENSO"] == fase_target) & (df_all["Bulan"] == pilih_bulan) & (df_all["Provinsi"].isin(target_provinsi))]
    df_view = df_sub.groupby(["Provinsi", "KEY"], as_index=False).agg({
        "CH_Aktual_mm": "mean",
        "Anomali_CH_mm": "mean",
        "SPI_1_Mean": "mean",
        "SPI_3_Mean": "mean",
        "SPI_3_Min": "mean",
        "CDD_Mean_Hari": "mean",
        "CDD_Max_Hari": "mean",
        "RH_Mean_Pct": "mean"
    })
    label_periode = f"{pilih_skenario} — {nama_bulan[pilih_bulan]}"

st.sidebar.markdown("---")
st.sidebar.subheader("4. Parameter Peta & Bobot DSS")
opsi_param_peta = {
    "Skor Kebutuhan Hujan (0–100)": ("Skor_Kebutuhan_Hujan", "YlOrRd", 0, 100),
    "Indeks Kekeringan (SPI-3)": ("SPI_3_Mean", "RdYlBu", -2.5, 2.5),
    "Hari Kering Berturut-turut / CDD Max (Hari)": ("CDD_Max_Hari", "OrRd", 0, 31),
    "Curah Hujan Bulanan (mm)": ("CH_Aktual_mm", "Blues", 0, 400),
    "Anomali Curah Hujan (mm)": ("Anomali_CH_mm", "BrBG", -150, 150),
    "Kelembapan Udara / RH (%)": ("RH_Mean_Pct", "GnBu", 65, 85)
}
param_peta_label = st.sidebar.selectbox("Layer Parameter Peta:", list(opsi_param_peta.keys()), index=0)
kolom_peta, cmap_peta, vmin_peta, vmax_peta = opsi_param_peta[param_peta_label]

with st.sidebar.expander("⚖️ Bobot Kriteria DSS (Nilai Awal)"):
    w_spi3 = st.slider("Bobot SPI-3 Rata-rata (%)", 0, 100, 35, 5)
    w_spi3_min = st.slider("Bobot SPI-3 Ekstrem Lokal (%)", 0, 100, 15, 5)
    w_cdd = st.slider("Bobot CDD Maksimum (%)", 0, 100, 25, 5)
    w_anom = st.slider("Bobot Anomali CH (%)", 0, 100, 15, 5)
    w_rh = st.slider("Bobot Kelayakan RH (%)", 0, 100, 10, 5)

bobot_awal = {
    "SPI3_Mean": w_spi3,
    "SPI3_Min": w_spi3_min,
    "CDD": w_cdd,
    "Anomali": w_anom,
    "RH": w_rh
}

df_view = hitung_skor_dan_rank(df_view, bobot_awal)
df_view["Status_Prioritas"] = df_view["Skor_Kebutuhan_Hujan"].apply(kategori_prioritas)
df_view = df_view.sort_values("Peringkat").reset_index(drop=True)

# ==============================================================================
# HALAMAN UTAMA (KANAN): JUDUL & RINGKASAN EVALUASI
# ==============================================================================
st.title("🌧️ Dashboard Evaluasi Kebutuhan Hujan & Pemetaan Wilayah Prioritas OMC")
st.markdown(
    f"**Filter Aktif:** Wilayah `{pilihan_pulau}` ({len(target_provinsi)} Provinsi) | "
    f"Periode `{label_periode}` | Skenario `{pilih_skenario}`"
)

k1, k2, k3, k4 = st.columns(4)
jml_p1 = int((df_view["Status_Prioritas"] == "Prioritas 1 (Sangat Tinggi)").sum())
jml_p2 = int((df_view["Status_Prioritas"] == "Prioritas 2 (Tinggi)").sum())
top_prov = df_view.iloc[0]["Provinsi"] if len(df_view) > 0 else "-"
top_skor = df_view.iloc[0]["Skor_Kebutuhan_Hujan"] if len(df_view) > 0 else 0
rata_skor = df_view["Skor_Kebutuhan_Hujan"].mean() if len(df_view) > 0 else 0

k1.metric("🔴 Prioritas 1 (Sangat Tinggi)", f"{jml_p1} Provinsi")
k2.metric("🟠 Prioritas 2 (Tinggi)", f"{jml_p2} Provinsi")
k3.metric("🏆 Peringkat #1 Kebutuhan Hujan", f"{top_prov}", f"Skor: {top_skor:.2f} / 100")
k4.metric("📊 Rata-Rata Skor Wilayah", f"{rata_skor:.2f} / 100")

st.markdown("---")

# ==============================================================================
# BAGIAN 1: PETA PRIORITAS & SKOR KEBUTUHAN HUJAN
# ==============================================================================
st.header("1. Peta Prioritas dan Skor Kebutuhan Hujan")
col_map, col_skor = st.columns([1.35, 1])

with col_map:
    st.subheader(f"🗺️ Peta Prioritas ({pilihan_pulau} — {param_peta_label})")
    gdf_plot = gdf_indo.merge(df_view, on="KEY", how="inner")

    if len(gdf_plot) == 0:
        st.warning("Data poligon tidak ditemukan untuk kombinasi filter saat ini.")
    else:
        fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=130)
        gdf_plot.plot(
            column=kolom_peta,
            ax=ax,
            cmap=cmap_peta,
            vmin=vmin_peta,
            vmax=vmax_peta,
            edgecolor="black",
            linewidth=1.0,
            legend=True,
            legend_kwds={"label": param_peta_label, "shrink": 0.72}
        )
        if pilihan_pulau != "Seluruh Indonesia":
            for _, r in gdf_plot.iterrows():
                pt = r["geometry"].representative_point()
                ax.text(
                    pt.x, pt.y, r["Provinsi_x"], fontsize=7.5, ha="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.72, lw=0)
                )
        ax.set_xlabel("Bujur (°BT)")
        ax.set_ylabel("Lintang (°LU/LS)")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        st.image(buf.getvalue(), use_container_width=True)

with col_skor:
    st.subheader("📊 Skor Kebutuhan Hujan per Wilayah")
    st.dataframe(
        df_view[[
            "Peringkat", "Provinsi", "Skor_Kebutuhan_Hujan",
            "Status_Prioritas", "CH_Aktual_mm", "SPI_3_Mean", "CDD_Max_Hari"
        ]].rename(columns={
            "Skor_Kebutuhan_Hujan": "Skor Kebutuhan Hujan",
            "Status_Prioritas": "Kategori Prioritas",
            "CH_Aktual_mm": "CH (mm)",
            "SPI_3_Mean": "SPI-3",
            "CDD_Max_Hari": "CDD Max (Hr)"
        }),
        use_container_width=True,
        height=430,
        hide_index=True
    )

st.markdown("---")

# ==============================================================================
# BAGIAN 2: TIME SERIES PERUBAHAN HUJAN, INDEKS KEKERINGAN & KETIDAKPASTIAN PROYEKSI
# ==============================================================================
st.header(f"2. Time Series Perubahan Hujan, Indeks Kekeringan, dan Ketidakpastian Proyeksi ({provinsi_fokus})")

df_hist_p = df_all[(df_all["Provinsi"] == provinsi_fokus) & (df_all["Tahun"] <= 2025)].sort_values("Tanggal")
df_proj_p = df_all[(df_all["Provinsi"] == provinsi_fokus) & (df_all["Tahun"] >= 2026)].sort_values("Tanggal")

col_ts1, col_ts2 = st.columns(2)

with col_ts1:
    st.subheader("🌧️ Time Series Perubahan Hujan")
    fig_ch = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ch.add_trace(
        go.Bar(
            x=df_hist_p["Tanggal"], y=df_hist_p["Anomali_CH_mm"],
            name="Anomali Historis (mm)",
            marker_color=np.where(df_hist_p["Anomali_CH_mm"] < 0, "#d62728", "#1f77b4"),
            opacity=0.7
        ),
        secondary_y=False
    )
    if len(df_proj_p) > 0:
        fig_ch.add_trace(
            go.Scatter(
                x=df_proj_p["Tanggal"], y=df_proj_p["CH_Aktual_mm"],
                name="Proyeksi Curah Hujan 2026–2030 (mm)",
                line=dict(color="#2ca02c", width=2)
            ),
            secondary_y=True
        )
    fig_ch.update_layout(height=360, margin=dict(t=20, b=20), legend=dict(orientation="h", y=1.14))
    fig_ch.update_yaxes(title_text="Anomali CH (mm)", secondary_y=False)
    fig_ch.update_yaxes(title_text="Proyeksi CH (mm)", secondary_y=True)
    st.plotly_chart(fig_ch, use_container_width=True)

with col_ts2:
    st.subheader("🌵 Indeks Kekeringan (SPI-3 & CDD)")
    fig_dry = make_subplots(specs=[[{"secondary_y": True}]])
    fig_dry.add_trace(
        go.Scatter(
            x=df_hist_p["Tanggal"], y=df_hist_p["SPI_3_Mean"],
            name="SPI-3 Historis", line=dict(color="#ff7f0e", width=1.4)
        ),
        secondary_y=False
    )
    if len(df_proj_p) > 0:
        fig_dry.add_trace(
            go.Scatter(
                x=df_proj_p["Tanggal"], y=df_proj_p["SPI_3_Mean"],
                name="Proyeksi SPI-3 (2026–2030)", line=dict(color="#d62728", dash="dot", width=2)
            ),
            secondary_y=False
        )
    fig_dry.add_trace(
        go.Bar(
            x=df_hist_p["Tanggal"], y=df_hist_p["CDD_Max_Hari"],
            name="CDD Max (Hari)", marker_color="rgba(148, 103, 189, 0.35)"
        ),
        secondary_y=True
    )
    fig_dry.add_hline(y=-1.0, line_dash="dash", line_color="orange", secondary_y=False)
    fig_dry.add_hline(y=-2.0, line_dash="dash", line_color="red", secondary_y=False)
    fig_dry.update_layout(height=360, margin=dict(t=20, b=20), legend=dict(orientation="h", y=1.14))
    fig_dry.update_yaxes(title_text="Indeks SPI-3", secondary_y=False)
    fig_dry.update_yaxes(title_text="CDD Max (Hari)", secondary_y=True)
    st.plotly_chart(fig_dry, use_container_width=True)

if len(df_proj_p) > 0:
    st.subheader("🔮 Ketidakpastian Proyeksi Skor Kebutuhan Hujan (2026–2030)")
    df_pp = hitung_skor_dan_rank(df_proj_p, bobot_awal)
    total_w = max(sum(bobot_awal.values()), 1)

    skor_bawah = (
        w_spi3 * np.clip((-df_pp["SPI_3_Mean_P90"] / 2.0) * 100, 0, 100) +
        w_spi3_min * np.clip((-df_pp["SPI_3_Min_P90"] / 2.5) * 100, 0, 100) +
        w_cdd * np.clip((df_pp["CDD_Max_Hari_P10"] / 30.0) * 100, 0, 100) +
        w_anom * np.clip((-df_pp["Anomali_CH_mm_P90"] / 150.0) * 100, 0, 100) +
        w_rh * np.clip(((df_pp["RH_Mean_Pct"] - 65.0) / 20.0) * 100, 0, 100)
    ) / total_w

    skor_atas = (
        w_spi3 * np.clip((-df_pp["SPI_3_Mean_P10"] / 2.0) * 100, 0, 100) +
        w_spi3_min * np.clip((-df_pp["SPI_3_Min_P10"] / 2.5) * 100, 0, 100) +
        w_cdd * np.clip((df_pp["CDD_Max_Hari_P90"] / 30.0) * 100, 0, 100) +
        w_anom * np.clip((-df_pp["Anomali_CH_mm_P10"] / 150.0) * 100, 0, 100) +
        w_rh * np.clip(((df_pp["RH_Mean_Pct"] - 65.0) / 20.0) * 100, 0, 100)
    ) / total_w

    fig_unc = go.Figure()
    fig_unc.add_trace(go.Scatter(x=df_pp["Tanggal"], y=skor_atas, mode="lines", line=dict(width=0), showlegend=False))
    fig_unc.add_trace(go.Scatter(
        x=df_pp["Tanggal"], y=skor_bawah, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(214, 39, 40, 0.22)",
        name="Interval Ketidakpastian Proyeksi (80% CI / P10–P90)"
    ))
    fig_unc.add_trace(go.Scatter(
        x=df_pp["Tanggal"], y=df_pp["Skor_Kebutuhan_Hujan"],
        mode="lines+markers", line=dict(color="#d62728", width=2),
        name="Proyeksi Utama Skor Kebutuhan Hujan"
    ))
    fig_unc.add_hline(y=65, line_dash="dash", line_color="darkred", annotation_text="Prioritas 1 (65)")
    fig_unc.add_hline(y=45, line_dash="dash", line_color="orange", annotation_text="Prioritas 2 (45)")
    fig_unc.update_layout(
        yaxis_title="Skor Kebutuhan Hujan (0–100)",
        yaxis_range=[0, 105],
        height=340,
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", y=1.14)
    )
    st.plotly_chart(fig_unc, use_container_width=True)

st.markdown("---")

# ==============================================================================
# BAGIAN 3: TABEL SKALA PRIORITAS, UJI SENSITIVITAS & CATATAN DATA
# ==============================================================================
st.header("3. Tabel Skala Prioritas, Uji Sensitivitas, dan Catatan Data")

st.subheader("🧪 Uji Sensitivitas Perubahan Bobot (±10% – ±20%)")
param_uji = st.selectbox(
    "Pilih Parameter untuk Uji Sensitivitas Bobot:",
    ["SPI3_Mean", "CDD", "SPI3_Min", "Anomali", "RH"],
    format_func=lambda k: {
        "SPI3_Mean": "Bobot SPI-3 Rata-rata",
        "CDD": "Bobot CDD Maksimum",
        "SPI3_Min": "Bobot SPI-3 Ekstrem Lokal",
        "Anomali": "Bobot Anomali Curah Hujan",
        "RH": "Bobot Kelembapan RH"
    }[k]
)

faktor_list = [0.80, 0.90, 1.00, 1.10, 1.20]
label_list = ["-20%", "-10%", "Awal (0%)", "+10%", "+20%"]

df_sens = df_view[["Provinsi", "Skor_Kebutuhan_Hujan", "Peringkat"]].rename(
    columns={"Skor_Kebutuhan_Hujan": "Skor Awal", "Peringkat": "Rank Awal"}
)
for f, lbl in zip(faktor_list, label_list):
    b_mod = bobot_awal.copy()
    b_mod[param_uji] = bobot_awal[param_uji] * f
    res_m = hitung_skor_dan_rank(df_view, b_mod)
    df_sens[f"Skor ({lbl})"] = res_m["Skor_Kebutuhan_Hujan"]
    df_sens[f"Rank ({lbl})"] = res_m["Peringkat"]

kol_skor_s = [f"Skor ({lbl})" for lbl in label_list]
kol_rank_s = [f"Rank ({lbl})" for lbl in label_list]
df_sens["Simpangan Baku Skor"] = df_sens[kol_skor_s].std(axis=1).round(2)
df_sens["Pergeseran Rank Maks"] = (df_sens[kol_rank_s].max(axis=1) - df_sens[kol_rank_s].min(axis=1)).astype(int)
df_sens["Kestabilan"] = np.where(df_sens["Pergeseran Rank Maks"] <= 2, "Stabil", "Sensitif")

col_s_tbl, col_s_fig = st.columns([1.3, 1])
with col_s_tbl:
    st.dataframe(
        df_sens[[
            "Rank Awal", "Provinsi", "Skor Awal",
            "Skor (-20%)", "Skor (-10%)", "Skor (+10%)", "Skor (+20%)",
            "Simpangan Baku Skor", "Pergeseran Rank Maks", "Kestabilan"
        ]],
        use_container_width=True,
        height=340,
        hide_index=True
    )

with col_s_fig:
    top_s = df_sens.head(10)
    fig_s = go.Figure()
    for lbl in label_list:
        fig_s.add_trace(go.Scatter(
            x=top_s["Provinsi"], y=top_s[f"Skor ({lbl})"],
            mode="lines+markers", name=f"Bobot {lbl}"
        ))
    fig_s.update_layout(
        title="Grafik Sensitivitas Skor (±10% & ±20%)",
        yaxis_title="Skor Kebutuhan Hujan",
        height=340,
        margin=dict(t=40, b=20)
    )
    st.plotly_chart(fig_s, use_container_width=True)

col_skala, col_catatan = st.columns(2)

with col_skala:
    st.subheader("📋 Tabel Skala Prioritas")
    st.table(pd.DataFrame([
        {
            "Rentang Skor": "65.00 – 100.00",
            "Kategori Prioritas": "Prioritas 1 (Sangat Tinggi)",
            "Kriteria Kondisi": "Kekeringan berat/ekstrem (SPI-3 ≤ -1,5), CDD panjang, defisit hujan signifikan",
            "Tindak Lanjut": "Wilayah Target Utama Start-Off OMC"
        },
        {
            "Rentang Skor": "45.00 – 64.99",
            "Kategori Prioritas": "Prioritas 2 (Tinggi)",
            "Kriteria Kondisi": "Kekeringan menengah (SPI-3 -1,0 s.d. -1,5), hari kering meningkat",
            "Tindak Lanjut": "Wilayah Target Cadangan / Siaga OMC"
        },
        {
            "Rentang Skor": "25.00 – 44.99",
            "Kategori Prioritas": "Prioritas 3 (Sedang)",
            "Kriteria Kondisi": "Defisit curah hujan ringan atau periode transisi musim",
            "Tindak Lanjut": "Pemantauan Berkala"
        },
        {
            "Rentang Skor": "0.00 – 24.99",
            "Kategori Prioritas": "Non-Prioritas",
            "Kriteria Kondisi": "Kondisi curah hujan normal hingga di atas normal (basah)",
            "Tindak Lanjut": "Tidak Memerlukan Pelaksanaan OMC"
        }
    ]))

with col_catatan:
    st.subheader("📝 Catatan Data")
    st.info(
        "- **Curah Hujan & Anomali:** CHIRPS v2.0 (1996–2025) resolusi 0,05° x 0,05°, diagregasi secara spasial (zonal statistics) ke batas provinsi Indonesia.\n"
        "- **Indeks Kekeringan:** SPI-3 dihitung menggunakan fitting distribusi Gamma per bulan kalender; CDD dihitung dari jumlah hari kering berturut-turut maksimum (CH < 1,0 mm/hari).\n"
        "- **Kelembapan Udara (RH):** Data RH harian (1996–2025); kekosongan pada tahun 2010 telah diisi menggunakan nilai klimatologis bulanan 30 tahun.\n"
        "- **Proyeksi & Ketidakpastian:** Proyeksi periode 2026–2030 menggunakan model musiman SARIMA (1,0,1)x(1,1,1)12 dengan rentang ketidakpastian interval kepercayaan 80% (P10–P90)."
    )

# ==============================================================================
# BAGIAN 4: PENETAPAN WILAYAH TARGET START-OFF OMC
# ==============================================================================
st.markdown("---")
st.header("4. Penetapan Wilayah Target Start-Off OMC")

ambang_target = st.slider("Ambang Batas Minimal Skor Kebutuhan Hujan Wilayah Target:", 30.0, 80.0, 45.0, 2.5)
df_target_omc = df_view[df_view["Skor_Kebutuhan_Hujan"] >= ambang_target].copy()

if len(df_target_omc) == 0:
    st.warning("Tidak ada wilayah yang memenuhi ambang skor target pada filter saat ini.")
else:
    st.success(f"Ditetapkan **{len(df_target_omc)} Wilayah Target Prioritas** untuk dilanjutkan ke **Dashboard Start-Off OMC**:")
    st.dataframe(
        df_target_omc[[
            "Peringkat", "Provinsi", "Skor_Kebutuhan_Hujan", "Status_Prioritas",
            "CH_Aktual_mm", "Anomali_CH_mm", "SPI_3_Mean", "CDD_Max_Hari", "RH_Mean_Pct"
        ]],
        use_container_width=True,
        hide_index=True
    )
    st.download_button(
        label="🚀 Unduh & Teruskan Daftar Wilayah Target Start-Off OMC (.CSV)",
        data=df_target_omc.to_csv(index=False).encode("utf-8"),
        file_name=f"Target_StartOff_OMC_{pilihan_pulau.replace(' ', '_')}_{label_periode.replace(' ', '_')}.csv",
        mime="text/csv"
    )
