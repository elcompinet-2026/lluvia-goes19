import json
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import matplotlib
from matplotlib.colors import Normalize
from netCDF4 import Dataset
import numpy as np
from PIL import Image

# =========================================================================
# GENERADOR DE CAPA TRANSPARENTE DE LLUVIA SATELITAL (ÚLTIMA HORA)
# Fuente: NOAA Enterprise Rain Rate GOES-19 (AWS S3: noaa-enterprise-rainrate-pds)
# Salida: salida/lluvia_sat_1h.png + salida/lluvia_sat_1h.json
# =========================================================================

BUCKET_ERR  = "noaa-enterprise-rainrate-pds"
SAT_PREFIX  = "G19/"
OUT_DIR     = "salida"
N_ESCENAS   = 6  # 6 escenas x 10 min = última hora acumulada

# Recuadro geográfico de Venezuela (coincide con el encuadre del mapa Leaflet)
LAT_MIN, LAT_MAX = 0.0, 13.0
LON_MIN, LON_MAX = -74.0, -57.0
GRID_STEP        = 0.02  # ~2 km (resolución nativa GOES-19)

UMBRAL_TRANSPARENCIA_MM = 0.5   # < 0.5 mm se renderiza 100% transparente (evita ruido azul)
VMAX_MM                 = 50.0  # Tope de escala de color para 1 hora (mm)


def _es_carpeta_fecha(nombre: str) -> bool:
    """Detecta carpetas numéricas de año/mes/día/hora/fecha."""
    limpio = nombre.strip("/")
    return bool(re.fullmatch(r"\d{2,8}", limpio))


def listar_ultimas_escenas_err(s3_client, n_escenas: int = 6) -> list[str]:
    """
    Explora dinámicamente s3://noaa-enterprise-rainrate-pds/G19/ descendiendo
    siempre por las carpetas más recientes hasta obtener los últimos N archivos .nc.
    """
    claves_nc = []

    def explorar(prefijo: str, profundidad: int = 0) -> None:
        if profundidad > 6 or len(claves_nc) >= n_escenas * 3:
            return

        subcarpetas = []
        archivos_locales = []

        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=BUCKET_ERR, Prefix=prefijo, Delimiter="/"):
            for cp in page.get("CommonPrefixes", []):
                subcarpetas.append(cp["Prefix"])
            for obj in page.get("Contents", []):
                k = obj["Key"]
                if k.endswith(".nc"):
                    archivos_locales.append(k)

        if archivos_locales:
            claves_nc.extend(archivos_locales)

        if not subcarpetas:
            return

        subcarpetas.sort(reverse=True)
        nombres = [p[len(prefijo):] for p in subcarpetas]

        if all(_es_carpeta_fecha(nm) for nm in nombres):
            candidatas = subcarpetas[:2]
        else:
            candidatas = sorted(
                subcarpetas,
                key=lambda p: (
                    0 if any(t in p.upper() for t in ("FD", "FLDK", "FULL", "RRQPE", "ERR")) else 1,
                    p,
                ),
            )[:4]

        for sub in candidatas:
            explorar(sub, profundidad + 1)
            if len(claves_nc) >= n_escenas * 2:
                break

    explorar(SAT_PREFIX, 0)
    claves_nc = sorted(set(claves_nc))

    if not claves_nc:
        raise RuntimeError(
            f"No se encontraron archivos .nc recientes dentro de s3://{BUCKET_ERR}/{SAT_PREFIX}."
        )
    return claves_nc[-n_escenas:]


def extraer_fecha_escena(nombre_archivo: str) -> tuple[str, str]:
    """Extrae la fecha/hora de inicio de barrido (_sYYYYMMDDHHMM...) en HLV y UTC."""
    m = re.search(r"_s(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})", nombre_archivo)
    if m:
        y, mo, d, hh, mm = map(int, m.groups())
        dt_utc = datetime(y, mo, d, hh, mm, tzinfo=timezone.utc)
    else:
        dt_utc = datetime.now(timezone.utc)
    dt_hlv = dt_utc.astimezone(timezone(timedelta(hours=-4)))
    return dt_hlv.strftime("%d/%m/%Y %H:%M HLV"), dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def latlon_a_abi_xy(lat_deg: np.ndarray, lon_deg: np.ndarray, proj_var) -> tuple[np.ndarray, np.ndarray]:
    """Convierte malla (lat, lon) a coordenadas angulares (x, y) de GOES-R ABI."""
    r_eq  = float(proj_var.semi_major_axis)
    r_pol = float(proj_var.semi_minor_axis)
    H     = r_eq + float(proj_var.perspective_point_height)
    lon_0 = np.deg2rad(float(proj_var.longitude_of_projection_origin))

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)

    e2 = (r_eq**2 - r_pol**2) / (r_eq**2)
    phi_c = np.arctan((r_pol**2 / r_eq**2) * np.tan(lat))
    r_c = r_pol / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))

    s_x = H - r_c * np.cos(phi_c) * np.cos(lon - lon_0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lon - lon_0)
    s_z = r_c * np.sin(phi_c)

    s_norm = np.sqrt(s_x**2 + s_y**2 + s_z**2)
    y = np.arctan(s_z / s_x)
    x = np.arcsin(-s_y / s_norm)
    return x, y


def _detectar_var_lluvia(ds: Dataset) -> str:
    """Detecta automáticamente el nombre de la variable de tasa de lluvia en el NetCDF."""
    for cand in ("RRQPE", "RainRate", "rain_rate", "ERR", "precipitation_rate"):
        if cand in ds.variables:
            return cand
    for name, var in ds.variables.items():
        if len(var.dimensions) == 2 and any(k in name.lower() for k in ("rain", "rrqpe", "precip", "rate")):
            return name
    raise KeyError(f"No se encontró variable de lluvia en NetCDF. Variables: {list(ds.variables.keys())}")


def leer_tasa_en_malla(nc_path: str, lat_grid: np.ndarray, lon_grid: np.ndarray) -> np.ndarray:
    """Extrae la tasa de lluvia (mm/h) del NetCDF GOES-19 proyectada a la malla de Venezuela."""
    with Dataset(nc_path, "r") as ds:
        var_name = _detectar_var_lluvia(ds)

        if "goes_imager_projection" in ds.variables and "x" in ds.variables and "y" in ds.variables:
            proj = ds.variables["goes_imager_projection"]
            x_coords = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_coords = np.asarray(ds.variables["y"][:], dtype=np.float64)

            x_v, y_v = latlon_a_abi_xy(lat_grid, lon_grid, proj)

            ix = np.clip(np.searchsorted(x_coords, x_v), 0, len(x_coords) - 1)
            if y_coords[0] > y_coords[-1]:
                y_asc = y_coords[::-1]
                iy = (len(y_coords) - 1) - np.clip(np.searchsorted(y_asc, y_v), 0, len(y_coords) - 1)
            else:
                iy = np.clip(np.searchsorted(y_coords, y_v), 0, len(y_coords) - 1)

            y_min, y_max = int(iy.min()), int(iy.max())
            x_min, x_max = int(ix.min()), int(ix.max())

            sub = ds.variables[var_name][y_min:y_max + 1, x_min:x_max + 1]
            arr = np.ma.filled(sub, np.nan).astype(np.float32)
            arr[(arr < 0) | (arr > 500)] = np.nan
            return arr[iy - y_min, ix - x_min]

        raise RuntimeError(f"Proyección no soportada en {os.path.basename(nc_path)}: {list(ds.variables.keys())}")


def renderizar_png_transparente(acum_mm: np.ndarray, out_png: str) -> None:
    """Genera PNG RGBA transparente (norte arriba) usando espectro turbo (Matplotlib 3.9+)."""
    norm = Normalize(vmin=UMBRAL_TRANSPARENCIA_MM, vmax=VMAX_MM, clip=True)
    cmap = matplotlib.colormaps["turbo"]

    rgba = cmap(norm(np.nan_to_num(acum_mm, nan=0.0)))
    sin_lluvia = np.isnan(acum_mm) | (acum_mm < UMBRAL_TRANSPARENCIA_MM)
    rgba[sin_lluvia, 3] = 0.0
    ligera = (~sin_lluvia) & (acum_mm < 2.0)
    rgba[ligera, 3] = 0.65
    fuerte = (~sin_lluvia) & (acum_mm >= 2.0)
    rgba[fuerte, 3] = 0.88

    img_u8 = (np.flipud(rgba) * 255).astype(np.uint8)
    Image.fromarray(img_u8, mode="RGBA").save(out_png, optimize=True)


def _parsear_marca_abi(nombre_archivo: str, prefijo: str) -> datetime | None:
    """Extrae timestamp UTC desde _sYYYYMMDDHHMM... o _eYYYYMMDDHHMM..."""
    m = re.search(rf"_{prefijo}(\d{{4}})(\d{{2}})(\d{{2}})(\d{{2}})(\d{{2}})", nombre_archivo)
    if not m:
        return None
    y, mo, d, hh, mm = map(int, m.groups())
    return datetime(y, mo, d, hh, mm, tzinfo=timezone.utc)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    claves = listar_ultimas_escenas_err(s3, n_escenas=N_ESCENAS)
    print(f"Escenas GOES-19 ERR seleccionadas ({len(claves)}):")
    for c in claves:
        print("  -", c)

    lats = np.arange(LAT_MIN, LAT_MAX + GRID_STEP / 2, GRID_STEP, dtype=np.float64)
    lons = np.arange(LON_MIN, LON_MAX + GRID_STEP / 2, GRID_STEP, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    acum_1h = np.zeros_like(lat_grid, dtype=np.float32)
    factor_10min = 10.0 / 60.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for key in claves:
            local_nc = os.path.join(tmp_dir, os.path.basename(key))
            try:
                s3.download_file(BUCKET_ERR, key, local_nc)
                tasa = leer_tasa_en_malla(local_nc, lat_grid, lon_grid)
                acum_1h += np.nan_to_num(tasa, nan=0.0) * factor_10min
            finally:
                if os.path.exists(local_nc):
                    os.remove(local_nc)

    out_png  = os.path.join(OUT_DIR, "lluvia_sat_1h.png")
    out_json = os.path.join(OUT_DIR, "lluvia_sat_1h.json")

    renderizar_png_transparente(acum_1h, out_png)

    fecha_hlv, fecha_utc = extraer_fecha_escena(os.path.basename(claves[-1]))
    max_mm = float(np.nanmax(acum_1h)) if np.isfinite(acum_1h).any() else 0.0

    tz_hlv = timezone(timedelta(hours=-4))
    dt_ini_utc = _parsear_marca_abi(os.path.basename(claves[0]), "s")
    dt_fin_utc = _parsear_marca_abi(os.path.basename(claves[-1]), "e")
    if dt_fin_utc is None:
        dt_ult_s = _parsear_marca_abi(os.path.basename(claves[-1]), "s")
        if dt_ult_s is not None:
            dt_fin_utc = dt_ult_s + timedelta(minutes=10)

    inicio_str = dt_ini_utc.astimezone(tz_hlv).strftime("%H:%M") if dt_ini_utc else ""
    fin_str    = dt_fin_utc.astimezone(tz_hlv).strftime("%H:%M") if dt_fin_utc else ""

    meta = {
        "fuente": "NOAA Enterprise Rain Rate GOES-19 (Estimación satelital última hora)",
        "bucket": BUCKET_ERR,
        "actualizado_hlv": fecha_hlv,
        "actualizado_utc": fecha_utc,
        "archivos_usados": len(claves),
        "escenas_count": len(claves),
        "ultimo_archivo": os.path.basename(claves[-1]),
        "max_estimado_mm_1h": round(max_mm, 1),
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "aviso": "Estimación satelital de carácter educativo y orientativo (elcompi.net). No sustituye información meteorológica oficial.",
    }

    if inicio_str and fin_str:
        meta["ventana_hlv"] = f"{inicio_str}–{fin_str} HLV"
        meta["hasta_hlv"]   = f"{fin_str} HLV"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"OK -> {out_png} y {out_json} ({fecha_hlv} · máx 1h: {max_mm:.1f} mm)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
