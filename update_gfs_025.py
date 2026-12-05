import os
import re
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import geopandas as gpd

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

def main():
    geojson_path = "data/Indonesia_KabKota_Clean.geojson"
    if not os.path.exists(geojson_path):
        geojson_path = "data/Indonesia2.shp"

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
    gdf["grid025_lat"] = (np.round(pts.y * 4.0) / 4.0).round(2)
    gdf["grid025_lon"] = (np.round(pts.x * 4.0) / 4.0).round(2)

    grids = sorted(set((r["grid025_lat"], r["grid025_lon"]) for _, r in gdf.iterrows()))
    print(f"Memulai penarikan {len(grids)} sel grid unik 0.25 derajat untuk {len(gdf)} Kab/Kota...")

    hourly_vars = ",".join([
        "precipitation", "showers", "cloud_cover", "lifted_index",
        "relative_humidity_850hPa", "relative_humidity_700hPa",
        "wind_speed_850hPa", "relative_humidity_2m"
    ])

    raw_list = []
    # Batch 30 grid + jeda 12 detik + auto-retry agar 100% bebas HTTP 429
    for start_i in range(0, len(grids), 30):
        chunk = grids[start_i:start_i + 30]
        lats = ",".join(str(g[0]) for g in chunk)
        lons = ",".join(str(g[1]) for g in chunk)
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}"
            f"&hourly={hourly_vars}&past_days=30&forecast_days=7&timezone=Asia%2FJakarta"
        )
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "DSS-OMC-Batch025/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    part = json.loads(resp.read().decode("utf-8"))
                    raw_list.extend(part if isinstance(part, list) else [part])
                print(f"Batch {start_i // 30 + 1} selesai ({min(start_i + 30, len(grids))}/{len(grids)} grid)")
                break
            except Exception as err:
                print(f"Peringatan batch {start_i // 30 + 1} (percobaan {attempt + 1}): {err}")
                if attempt < 3:
                    time.sleep(25 * (attempt + 1))
                else:
                    raise err

        if start_i + 30 < len(grids):
            time.sleep(12.0)

    wib_dt = datetime.now(timezone(timedelta(hours=7)))
    wib_now = wib_dt.date()
    updated_str = wib_dt.strftime("%d %b %Y, %H:%M WIB")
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

        cdd_list, streak = [], 0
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

    all_kab_dfs = []
    for _, r in gdf.iterrows():
        d_copy = grid_daily_map[(r["grid025_lat"], r["grid025_lon"])].copy()
        d_copy["KabKota"] = r["KabKota"]
        d_copy["Provinsi"] = r["Provinsi"]
        d_copy["Pulau"] = r["Pulau"]
        all_kab_dfs.append(d_copy)

    df_final = pd.concat(all_kab_dfs, ignore_index=True)
    os.makedirs("data", exist_ok=True)
    df_final.to_parquet("data/gfs_025_latest.parquet", index=False)

    with open("data/gfs_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "updated_wib": updated_str,
            "base_date": str(wib_now),
            "resolusi": "0.25° x 0.25° (~27.8 km) Asli NOAA GFS",
            "total_kabkota": int(len(gdf)),
            "total_grid_unik": int(len(grids))
        }, f, ensure_ascii=False, indent=2)

    print(f"Selesai! Tersimpan {len(df_final)} baris pada {updated_str}")

if __name__ == "__main__":
    main()
