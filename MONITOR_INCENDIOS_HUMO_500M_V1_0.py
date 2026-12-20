#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MONITOR_INCENDIOS_HUMO_500M_V1_0.py
===================================
Monitor satelital unificado de incendios y plumas de humo a 500 m de resolución
espacial (GOES-19 ABI, AWS S3) para 3 regiones de Venezuela:

  1. centro_norte : Aragua, Carabobo, Yaracuy y Cojedes
  2. llanos_occ   : Portuguesa y Apure
  3. guarico      : Guárico

Características técnicas:
  • Descarga cada banda (B1, B2, B3, B7) UNA SOLA VEZ por marca de tiempo,
    recorta las 3 regiones en memoria y borra el NetCDF crudo de inmediato.
  • True Color 500 m (verde sintético NOAA/CIMSS + corrección atmosférica suave).
  • Focos activos:
      - Anomalías térmicas GOES-19 Banda 7 (3,9 µm, cada 10 min, sin clave).
      - Focos VIIRS 375 m (NASA FIRMS, 24 h) si se define FIRMS_MAP_KEY.
  • Salida por región:
      - Última escena en PNG (1080×1350, dark-mode elcompi.net).
      - Animación MP4 (H.264 / yuv420p, lista para Telegram y Reels) con pausa
        final de lectura, usando ffmpeg (respaldo automático a GIF si no hay ffmpeg).
      - resumen_incendios_500m.json con conteo de focos y rutas de salida.

AVISO: Producto automatizado generado por un script; puede contener errores.
Información de carácter educativo y orientativo (elcompi.net); no sustituye
análisis ni alertas meteorológicas o ambientales oficiales.
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import requests
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import median_filter, zoom

import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURACIÓN GENERAL
# =============================================================================
VERSION = "V1.0"
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("INCENDIOS_OUT_DIR", "salida_incendios_500m"))

GOES_BUCKET = "https://noaa-goes19.s3.amazonaws.com"
GOES_PRODUCT = "ABI-L2-CMIPF"

# Regiones: extent = (lon_min, lon_max, lat_min, lat_max)
REGIONES = {
    "centro_norte": {
        "titulo": "CENTRO-NORTE (ARAGUA · CARABOBO · YARACUY · COJEDES)",
        "titulo_corto": "Centro-Norte",
        "extent": (-69.35, -66.65, 8.85, 10.75),
        "grid_step": 0.5,
        "cities": [
            ("Maracay", -67.60, 10.25),
            ("Valencia", -68.00, 10.18),
            ("San Felipe", -68.74, 10.34),
            ("San Carlos", -68.58, 9.66),
            ("Tinaquillo", -68.30, 9.92),
            ("La Victoria", -67.33, 10.23),
            ("Pto. Cabello", -68.01, 10.47),
            ("El Baúl", -68.30, 8.96),
            ("Nirgua", -68.56, 10.15),
        ],
    },
    "llanos_occ": {
        "titulo": "LLANOS OCCIDENTALES (PORTUGUESA · APURE)",
        "titulo_corto": "Portuguesa y Apure",
        "extent": (-72.20, -66.35, 6.10, 9.95),
        "grid_step": 1.0,
        "cities": [
            ("Acarigua", -69.20, 9.56),
            ("Guanare", -69.75, 9.04),
            ("Turén", -69.12, 9.33),
            ("San Fernando", -67.47, 7.89),
            ("Achaguas", -68.22, 7.78),
            ("Mantecal", -69.15, 7.56),
            ("Guasdualito", -70.73, 7.24),
            ("Elorza", -69.50, 7.06),
            ("Bruzual", -69.33, 8.05),
        ],
    },
    "guarico": {
        "titulo": "ESTADO GUÁRICO",
        "titulo_corto": "Guárico",
        "extent": (-68.30, -64.50, 7.40, 10.25),
        "grid_step": 0.5,
        "cities": [
            ("San Juan de los Morros", -67.35, 9.91),
            ("Calabozo", -67.43, 8.92),
            ("Valle de la Pascua", -66.01, 9.21),
            ("Altagracia de Orituco", -66.38, 9.86),
            ("Zaraza", -65.32, 9.35),
            ("El Sombrero", -67.06, 9.38),
            ("Las Mercedes", -66.40, 9.11),
            ("Tucupido", -65.79, 9.28),
            ("Camaguán", -67.61, 8.11),
            ("El Socorro", -65.74, 8.99),
        ],
    },
}

# Detección de anomalías térmicas en GOES-19 Banda 7 (3,9 µm)
B7_ABS_MIN_K = 325.0
B7_DELTA_LOCAL_K = 12.0

# NASA FIRMS (opcional)
FIRMS_MAP_KEY = (os.getenv("FIRMS_MAP_KEY") or "").strip()
FIRMS_SOURCES = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT")

IG_W, IG_H, DPI = 1080, 1350, 150
BRAND_TEXT = "elcompi.net"
USER_AGENT = "MONITOR_INCENDIOS_HUMO_500M/1.0 (elcompi.net; educational)"

DISCLAIMER = (
    "Producto automatizado generado por un script; puede contener errores. "
    "Información de carácter educativo y orientativo (elcompi.net); no sustituye "
    "análisis ni alertas meteorológicas o ambientales oficiales."
)


def _resolver_logo():
    candidatos = [
        os.getenv("LOGO_ELCOMPI"),
        str(SCRIPT_DIR / "compitrs.png"),
        str(Path.cwd() / "compitrs.png"),
        str(SCRIPT_DIR / "logo" / "compitrs.png"),
        r"D:\Arnaldo\script\logo\compitrs.png",
    ]
    for c in candidatos:
        if c and Path(c).is_file():
            return Path(c)
    return None


LOGO_PATH = _resolver_logo()


# =============================================================================
# UTILIDADES
# =============================================================================
def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def utc_to_hlv(dt_utc):
    return dt_utc - timedelta(hours=4)


def http_get(url, params=None, timeout=45, retries=2):
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    last = None
    for k in range(retries + 1):
        try:
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code}")
            if r.status_code in (403, 404):
                break
        except Exception as ex:
            last = ex
        if k < retries:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {last}")


def _goes_start(key):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    if not m:
        return None
    y, j, hh, mm, ss = (int(g) for g in m.groups())
    return datetime(y, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=j - 1)


def list_goes_keys(band, dt_utc):
    prefix = f"{GOES_PRODUCT}/{dt_utc:%Y}/{dt_utc.timetuple().tm_yday:03d}/{dt_utc:%H}/OR_{GOES_PRODUCT}-M6C{band:02d}_G19"
    try:
        r = http_get(GOES_BUCKET + "/", params={"list-type": "2", "prefix": prefix}, timeout=25, retries=1)
        return re.findall(r"<Key>([^<]+)</Key>", r.text)
    except Exception:
        return []


def find_daytime_timestamps(target_utc, n_frames=12):
    """Encuentra hasta n_frames escenas diurnas (07:00–17:40 HLV) más cercanas
    o anteriores a target_utc usando Banda 2 como referencia."""
    hlv = utc_to_hlv(target_utc)
    if hlv.hour < 7:
        ref_hlv = (hlv - timedelta(days=1)).replace(hour=16, minute=40, second=0, microsecond=0)
        target_utc = ref_hlv + timedelta(hours=4)
    elif hlv.hour >= 18:
        ref_hlv = hlv.replace(hour=16, minute=40, second=0, microsecond=0)
        target_utc = ref_hlv + timedelta(hours=4)

    seen = {}
    for dh in range(0, 6):
        t = target_utc - timedelta(hours=dh)
        for k in list_goes_keys(2, t):
            ts = _goes_start(k)
            if ts and ts <= target_utc + timedelta(minutes=5):
                hlv_ts = utc_to_hlv(ts)
                if 7 <= hlv_ts.hour <= 17:
                    seen[ts] = k
        if len(seen) >= n_frames:
            break

    return sorted(seen.keys())[-n_frames:]


def _find_matching_key(band, ts_utc, tol_min=3):
    cands = []
    for dh in (0, -1, 1):
        for k in list_goes_keys(band, ts_utc + timedelta(hours=dh)):
            t = _goes_start(k)
            if t:
                diff = abs((t - ts_utc).total_seconds()) / 60.0
                if diff <= tol_min:
                    cands.append((diff, k))
    return min(cands)[1] if cands else None


def download_and_crop_multi_regions(band, ts_utc, region_extents, tmp_dir):
    """Descarga un NetCDF de GOES-19 UNA SOLA VEZ, recorta todas las regiones
    solicitadas en memoria y borra el archivo crudo inmediatamente."""
    key = _find_matching_key(band, ts_utc)
    if not key:
        raise RuntimeError(f"No se encontró escena GOES-19 B{band:02d} para {ts_utc:%Y-%m-%d %H:%M} UTC")

    url = f"{GOES_BUCKET}/{key}"
    local_nc = Path(tmp_dir) / Path(key).name
    crops = {}
    try:
        log(f"  Descargando GOES-19 B{band:02d} ({ts_utc:%H:%M} UTC)...")
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        with s.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(local_nc, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)

        ds = xr.open_dataset(local_nc, engine="h5netcdf")
        try:
            pr = ds["goes_imager_projection"].attrs
            h = float(pr["perspective_point_height"])
            lon0 = float(pr["longitude_of_projection_origin"])
            sweep = pr.get("sweep_angle_axis", "x")
            if isinstance(sweep, bytes):
                sweep = sweep.decode()
            geos = ccrs.Geostationary(
                central_longitude=lon0, satellite_height=h, sweep_axis=sweep,
                globe=ccrs.Globe(
                    semimajor_axis=float(pr["semi_major_axis"]),
                    semiminor_axis=float(pr["semi_minor_axis"]),
                ),
            )
            x = np.asarray(ds["x"].values, float) * h
            y = np.asarray(ds["y"].values, float) * h

            for rkey, extent in region_extents.items():
                x0, x1, y0, y1 = extent
                gx, gy = np.meshgrid(
                    np.linspace(x0 - 0.15, x1 + 0.15, 40),
                    np.linspace(y0 - 0.15, y1 + 0.15, 40),
                )
                P = geos.transform_points(ccrs.PlateCarree(), gx.ravel(), gy.ravel())
                ok = np.isfinite(P[:, 0]) & np.isfinite(P[:, 1]) & (np.abs(P[:, 0]) < 1e8)
                ix = np.where((x >= P[ok, 0].min()) & (x <= P[ok, 0].max()))[0]
                iy = np.where((y >= P[ok, 1].min()) & (y <= P[ok, 1].max()))[0]
                arr = np.asarray(ds["CMI"].isel(x=ix, y=iy).values, np.float32)
                xs, ys = x[ix], y[iy]
                dx = abs(xs[1] - xs[0]) / 2.0
                dy = abs(ys[1] - ys[0]) / 2.0
                crops[rkey] = {
                    "data": arr,
                    "xs": xs,
                    "ys": ys,
                    "crs": geos,
                    "extent": (xs.min() - dx, xs.max() + dx, ys.min() - dy, ys.max() + dy),
                    "origin": "upper" if ys[0] > ys[-1] else "lower",
                }
        finally:
            ds.close()
    finally:
        local_nc.unlink(missing_ok=True)
    return crops


def build_true_color_500m(b1, b2, b3, gamma=2.2):
    """True Color 500 m con verde sintético NOAA/CIMSS y corrección atmosférica suave."""
    r = np.clip(b2["data"], 0.0, 1.0)
    th, tw = r.shape

    def _match(arr):
        a = np.clip(arr, 0.0, 1.0)
        if a.shape != (th, tw):
            a = zoom(a, (th / a.shape[0], tw / a.shape[1]), order=1)
        return np.clip(a, 0.0, 1.0)

    b = _match(b1["data"])
    nir = _match(b3["data"])
    b_corr = np.clip(b - 0.025, 0.0, 1.0)
    g = np.clip(0.45 * r + 0.10 * nir + 0.45 * b_corr, 0.0, 1.0)
    rgb = np.dstack([r, g, b_corr])
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.0 / gamma)
    return np.clip(rgb, 0.0, 1.0)


def detect_b7_hotspots(b7, extent):
    arr = np.asarray(b7["data"], float)
    med = median_filter(np.where(np.isfinite(arr), arr, np.nanmedian(arr)), size=7)
    hot = np.isfinite(arr) & (arr >= B7_ABS_MIN_K) & ((arr - med) >= B7_DELTA_LOCAL_K)
    iy, ix = np.where(hot)
    if len(iy) == 0:
        return []
    xs, ys = b7["xs"][ix], b7["ys"][iy]
    P = ccrs.PlateCarree().transform_points(b7["crs"], xs, ys)
    x0, x1, y0, y1 = extent
    out = []
    for (lo, la, _), t_k in zip(P, arr[iy, ix]):
        if np.isfinite(lo) and np.isfinite(la) and (x0 <= lo <= x1) and (y0 <= la <= y1):
            out.append((float(lo), float(la), float(t_k)))
    return out


def fetch_viirs_firms_24h(extent):
    if not FIRMS_MAP_KEY:
        return []
    x0, x1, y0, y1 = extent
    area = f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}"
    pts = []
    for src in FIRMS_SOURCES:
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/{src}/{area}/1"
        try:
            r = http_get(url, timeout=30, retries=1)
            for row in csv.DictReader(io.StringIO(r.text)):
                try:
                    pts.append((float(row["longitude"]), float(row["latitude"]), float(row.get("frp") or 0.0)))
                except Exception:
                    pass
        except Exception as ex:
            log(f"  ⚠ FIRMS {src} no disponible: {ex}")
    return pts


def render_frame(rkey, cfg, ts_utc, rgb, b2_meta, b7_hotspots, viirs_hotspots, out_path):
    hlv = utc_to_hlv(ts_utc)
    extent = cfg["extent"]
    fig = plt.figure(figsize=(IG_W / DPI, IG_H / DPI), dpi=DPI, facecolor="#0B131B")

    # Encabezado
    fig.text(0.045, 0.968, "FOCOS DE CALOR Y HUMO · 500 m",
             fontsize=14.0, fontweight="bold", color="#F5F7FA", va="top")
    fig.text(0.045, 0.938, cfg["titulo"],
             fontsize=9.2, fontweight="bold", color="#FFD54F", va="top")
    fig.text(0.045, 0.914,
             f"GOES-19 True Color 500 m  •  {hlv:%d/%m/%Y %H:%M} HLV ({ts_utc:%H:%M} UTC)",
             fontsize=8.4, color="#B0BEC5", va="top")
    fig.text(0.955, 0.938, "500 m · ABI", fontsize=7.6, fontweight="bold",
             color="#0B131B", ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.28", fc="#FFB300", ec="none"))
    fig.add_artist(Rectangle((0.045, 0.892), 0.91, 0.003, transform=fig.transFigure,
                             facecolor="#FF6D00", edgecolor="none"))

    # Mapa principal (set_extent ANTES de imshow para conservar resolución real de 500 m)
    ax = fig.add_axes([0.045, 0.165, 0.91, 0.715], projection=ccrs.PlateCarree())
    ax.set_facecolor("#0B131B")
    ax.set_extent(extent, ccrs.PlateCarree())
    ax.imshow(rgb, origin=b2_meta["origin"], extent=b2_meta["extent"],
              transform=b2_meta["crs"], interpolation="bilinear", regrid_shape=1400, zorder=1)

    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#4FC3F7", linewidth=0.55, alpha=0.55, zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#FFD54F", linewidth=0.8, alpha=0.85, zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#FFD54F", linewidth=0.8, alpha=0.80, zorder=6)
    ax.add_feature(cfeature.STATES.with_scale("10m"), edgecolor="#FFD54F", linewidth=0.85, alpha=0.80, zorder=7)

    step = cfg.get("grid_step", 0.5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#90A4AE", alpha=0.40, linestyle=":", zorder=8)
    gl.xlocator = mticker.FixedLocator(np.arange(-74.0, -60.0, step))
    gl.ylocator = mticker.FixedLocator(np.arange(5.0, 12.0, step))
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7.0, "color": "#B0BEC5"}

    if viirs_hotspots:
        ax.scatter([p[0] for p in viirs_hotspots], [p[1] for p in viirs_hotspots],
                   s=16, c="#FFEA00", edgecolors="#B71C1C", linewidths=0.6,
                   transform=ccrs.PlateCarree(), zorder=14)

    if b7_hotspots:
        ax.scatter([p[0] for p in b7_hotspots], [p[1] for p in b7_hotspots],
                   s=34, c="#FF3D00", edgecolors="white", linewidths=0.7,
                   marker="^", transform=ccrs.PlateCarree(), zorder=15)

    halo = [pe.withStroke(linewidth=2.0, foreground="#0A0F14")]
    for nm, x, y in cfg["cities"]:
        ax.plot(x, y, "o", ms=3.0, color="white", mec="#0A0F14", mew=0.6,
                transform=ccrs.PlateCarree(), zorder=18)
        ax.text(x + 0.05, y + 0.04, nm, fontsize=6.6, fontweight="bold", color="#F5F7FA",
                transform=ccrs.PlateCarree(), zorder=19, path_effects=halo)

    handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#FF3D00",
               markeredgecolor="white", markersize=6.5,
               label=f"Anomalía térmica GOES B7 ({len(b7_hotspots)})"),
    ]
    if viirs_hotspots:
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFEA00",
                              markeredgecolor="#B71C1C", markersize=5.5,
                              label=f"Focos VIIRS 375 m · 24 h ({len(viirs_hotspots)})"))
    handles.append(Line2D([0], [0], color="#FFD54F", lw=1.0, label="Límites estatales"))

    leg = ax.legend(
        handles=handles, loc="lower left", frameon=True, fontsize=6.6,
        facecolor=(0.05, 0.09, 0.14, 0.85), edgecolor="#546E7A", labelcolor="#F5F7FA",
    )
    leg.set_zorder(25)

    resumen = (
        f"Escena diurna GOES-19 a 500 m ({hlv:%H:%M} HLV). El humo de quemas e incendios "
        f"se distingue como plumas gris-azuladas derivando con el viento; las nubes se ven blanco brillante. "
        f"Anomalías térmicas detectadas en B7 (3,9 µm): {len(b7_hotspots)}"
        + (f" · Focos VIIRS 375 m (24 h): {len(viirs_hotspots)}." if viirs_hotspots else ".")
    )
    fig.text(0.045, 0.132, "\n".join(textwrap.wrap(resumen, width=106)),
             fontsize=7.6, color="#CFD8DC", va="top", linespacing=1.28)

    fig.text(0.045, 0.042, "\n".join(textwrap.wrap(DISCLAIMER, width=112)),
             fontsize=6.3, color="#90A4AE", va="bottom", style="italic")
    fig.text(0.045, 0.012,
             "Fuentes: NOAA GOES-19 ABI (AWS S3)" + (" · NASA FIRMS VIIRS 375 m" if viirs_hotspots else ""),
             fontsize=6.6, color="#78909C", va="bottom")
    fig.text(0.84, 0.012, BRAND_TEXT, fontsize=9.0, fontweight="bold", color="#64B5F6", ha="right", va="bottom")

    if LOGO_PATH and LOGO_PATH.is_file():
        try:
            img = plt.imread(str(LOGO_PATH))
            fw, fh = fig.get_size_inches()
            lh = 0.030
            lw = min(0.13, lh * fh / fw * img.shape[1] / img.shape[0])
            lax = fig.add_axes([0.955 - lw, 0.006, lw, lh])
            lax.imshow(img)
            lax.axis("off")
        except Exception:
            pass

    fig.savefig(out_path, dpi=DPI, facecolor="#0B131B")
    plt.close(fig)


def build_mp4_or_gif(frame_paths, out_mp4, fps=2.5):
    """Compila los cuadros PNG en MP4 (H.264 yuv420p, compatible con Telegram/Reels)
    con pausa final de lectura. Si ffmpeg no está instalado, genera GIF."""
    if len(frame_paths) < 2:
        return None
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="ff_concat_") as td:
            list_txt = Path(td) / "frames.txt"
            dur = round(1.0 / max(fps, 0.5), 3)
            lines = []
            for i, p in enumerate(frame_paths):
                ap = str(Path(p).resolve()).replace("\\", "/")
                lines.append(f"file '{ap}'")
                # Último cuadro se mantiene ~1.6 s para lectura cómoda
                lines.append(f"duration {1.6 if i == len(frame_paths) - 1 else dur}")
            # Repetir última entrada (requisito del demuxer concat de ffmpeg)
            last_ap = str(Path(frame_paths[-1]).resolve()).replace("\\", "/")
            lines.append(f"file '{last_ap}'")
            list_txt.write_text("\n".join(lines), encoding="utf-8")

            cmd = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                "-movflags", "+faststart", str(out_mp4),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and Path(out_mp4).exists():
                return Path(out_mp4)
            log(f"  ⚠ ffmpeg falló ({res.stderr[-200:].strip()}); usando respaldo GIF.")

    out_gif = Path(out_mp4).with_suffix(".gif")
    imgs = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in frame_paths]
    durs = [int(1000 / max(fps, 0.5))] * (len(imgs) - 1) + [1600]
    imgs[0].save(out_gif, save_all=True, append_images=imgs[1:], duration=durs, loop=0, optimize=True)
    return out_gif


def main():
    ap = argparse.ArgumentParser(description=f"Focos de calor y humo 500 m {VERSION}")
    ap.add_argument("--regiones", type=str, default="todas",
                    help="Regiones separadas por coma: centro_norte,llanos_occ,guarico o 'todas'")
    ap.add_argument("--animar", type=int, default=12,
                    help="Número de escenas consecutivas (1=solo PNG; 12=2 horas cada 10 min → MP4)")
    ap.add_argument("--fps", type=float, default=2.5,
                    help="Cuadros por segundo base de la animación MP4")
    ap.add_argument("--hora-utc", type=str, default="",
                    help="Fecha/hora objetivo opcional en UTC, formato YYYY-MM-DDTHH:MM")
    args = ap.parse_args()

    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.regiones.strip().lower() == "todas":
        sel_keys = list(REGIONES.keys())
    else:
        sel_keys = [k.strip().lower() for k in args.regiones.split(",") if k.strip().lower() in REGIONES]
    if not sel_keys:
        raise SystemExit(f"Regiones inválidas. Opciones: {', '.join(REGIONES.keys())}")

    target_utc = (
        datetime.strptime(args.hora_utc.strip(), "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        if args.hora_utc else datetime.now(timezone.utc)
    )

    n_frames = max(1, min(args.animar, 18))
    times = find_daytime_timestamps(target_utc, n_frames=n_frames)
    if not times:
        raise SystemExit("No se encontraron escenas diurnas de GOES-19 disponibles.")

    log(f"Regiones: {', '.join(sel_keys)} | Escenas ({len(times)}): {utc_to_hlv(times[0]):%d/%m %H:%M} → {utc_to_hlv(times[-1]):%H:%M} HLV")

    # Consultar VIIRS 375 m una vez por región (si existe FIRMS_MAP_KEY)
    region_extents = {k: REGIONES[k]["extent"] for k in sel_keys}
    viirs_by_reg = {k: fetch_viirs_firms_24h(ext) for k, ext in region_extents.items()}

    frames_by_reg = {k: [] for k in sel_keys}
    last_b7_count = {k: 0 for k in sel_keys}

    with tempfile.TemporaryDirectory(prefix="goes19_multi_") as tmp_dir:
        for ts in times:
            log(f"Procesando {utc_to_hlv(ts):%Y-%m-%d %H:%M} HLV ({ts:%H:%M} UTC)...")
            b1_c = download_and_crop_multi_regions(1, ts, region_extents, tmp_dir)
            b2_c = download_and_crop_multi_regions(2, ts, region_extents, tmp_dir)
            b3_c = download_and_crop_multi_regions(3, ts, region_extents, tmp_dir)
            b7_c = download_and_crop_multi_regions(7, ts, region_extents, tmp_dir)

            for rkey in sel_keys:
                cfg = REGIONES[rkey]
                rgb = build_true_color_500m(b1_c[rkey], b2_c[rkey], b3_c[rkey])
                b7_hot = detect_b7_hotspots(b7_c[rkey], cfg["extent"])
                last_b7_count[rkey] = len(b7_hot)
                out_png = OUTPUT_DIR / f"{rkey.upper()}_500M_{utc_to_hlv(ts):%Y%m%d_%H%M}HLV.png"
                render_frame(rkey, cfg, ts, rgb, b2_c[rkey], b7_hot, viirs_by_reg[rkey], out_png)
                frames_by_reg[rkey].append(out_png)

    resumen = {
        "producto": "monitor_incendios_humo_500m",
        "version": VERSION,
        "inicio_hlv": utc_to_hlv(times[0]).strftime("%d/%m/%Y %H:%M HLV"),
        "fin_hlv": utc_to_hlv(times[-1]).strftime("%d/%m/%Y %H:%M HLV"),
        "escenas": len(times),
        "regiones": {},
        "aviso": DISCLAIMER,
    }

    for rkey in sel_keys:
        fpaths = frames_by_reg[rkey]
        ultimo_png = OUTPUT_DIR / f"{rkey.upper()}_500M_ULTIMO.png"
        ultimo_png.write_bytes(fpaths[-1].read_bytes())

        anim_path = None
        if len(fpaths) > 1:
            anim_path = build_mp4_or_gif(fpaths, OUTPUT_DIR / f"{rkey.upper()}_500M_ANIM.mp4", fps=args.fps)

        resumen["regiones"][rkey] = {
            "nombre": REGIONES[rkey]["titulo_corto"],
            "focos_b7_ultima": last_b7_count[rkey],
            "focos_viirs_24h": len(viirs_by_reg[rkey]),
            "ultimo_png": str(ultimo_png),
            "animacion": str(anim_path) if anim_path else None,
        }
        log(f"✔ {REGIONES[rkey]['titulo_corto']}: B7={last_b7_count[rkey]} | PNG={ultimo_png.name}"
            + (f" | Video={anim_path.name}" if anim_path else ""))

    (OUTPUT_DIR / "resumen_incendios_500m.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"✔ Proceso completo en {time.time() - t0:.1f} s → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
