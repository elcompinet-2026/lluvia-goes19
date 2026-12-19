import json
import os
from datetime import datetime, timedelta, timezone

import boto3
import matplotlib.pyplot as plt
import numpy as np
from botocore import UNSIGNED
from botocore.config import Config
from matplotlib.colors import LinearSegmentedColormap
from netCDF4 import Dataset

BUCKET = "noaa-goes19"
PRODUCTO = "ABI-L2-LST2KMF"
LAT_MIN, LAT_MAX = 0.0, 13.0
LON_MIN, LON_MAX = -74.0, -57.0
RES_DEG = 0.02  # ~2 km

os.makedirs("salida", exist_ok=True)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

ahora_utc = datetime.now(timezone.utc)
claves = []
for h_back in range(0, 4):
    dt = ahora_utc - timedelta(hours=h_back)
    pref = f"{PRODUCTO}/{dt.strftime('%Y/%j/%H/')}"
    resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=pref)
    for obj in resp.get("Contents", []):
        if obj["Key"].endswith(".nc"):
            claves.append(obj["Key"])
    if claves:
        break

if not claves:
    raise SystemExit("Sin escenas GOES-19 LST recientes.")

key = sorted(claves)[-1]
raw = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()

with Dataset("inmemory.nc", memory=raw) as ds:
    lst_k = np.ma.filled(ds.variables["LST"][:], np.nan).astype(np.float32)
    dqf = np.asarray(ds.variables["DQF"][:])
    lst_c = np.where((dqf == 0) & np.isfinite(lst_k), lst_k - 273.15, np.nan)

    x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
    y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
    proj = ds.variables["goes_imager_projection"]
    h_sat = float(proj.perspective_point_height)
    r_eq = float(proj.semi_major_axis)
    r_pol = float(proj.semi_minor_axis)
    lon_0 = np.deg2rad(float(proj.longitude_of_projection_origin))

# Malla regular Lat/Lon -> proyección fija GOES-19 (vectorizada)
lats = np.arange(LAT_MAX, LAT_MIN - 1e-6, -RES_DEG)
lons = np.arange(LON_MIN, LON_MAX + 1e-6, RES_DEG)
lon2d, lat2d = np.meshgrid(np.deg2rad(lons), np.deg2rad(lats))

phi_c = np.arctan((r_pol**2 / r_eq**2) * np.tan(lat2d))
e2 = (r_eq**2 - r_pol**2) / (r_eq**2)
r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)

H = h_sat + r_eq
sx = H - r_c * np.cos(phi_c) * np.cos(lon2d - lon_0)
sy = -r_c * np.cos(phi_c) * np.sin(lon2d - lon_0)
sz = r_c * np.sin(phi_c)

y_rad = np.arctan(sz / sx)
x_rad = np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2))

ix = np.round((x_rad - x_arr[0]) / (x_arr[-1] - x_arr[0]) * (len(x_arr) - 1)).astype(int)
iy = np.round((y_rad - y_arr[0]) / (y_arr[-1] - y_arr[0]) * (len(y_arr) - 1)).astype(int)
valid = (ix >= 0) & (ix < len(x_arr)) & (iy >= 0) & (iy < len(y_arr))

grid_c = np.full(lat2d.shape, np.nan, dtype=np.float32)
grid_c[valid] = lst_c[iy[valid], ix[valid]]

cmap = LinearSegmentedColormap.from_list(
    "lst_agro", ["#2563eb", "#22c55e", "#eab308", "#f97316", "#dc2626", "#7f1d1d"]
)
norm = np.clip((grid_c - 15.0) / (45.0 - 15.0), 0.0, 1.0)
rgba = cmap(norm)
rgba[..., 3] = np.where(np.isfinite(grid_c), 0.85, 0.0)

plt.imsave("salida/lst_goes19.png", rgba)

s_part = key.split("_s")[1][:11]
dt_utc = datetime.strptime(s_part, "%Y%j%H%M").replace(tzinfo=timezone.utc)
actualizado_hlv = (dt_utc - timedelta(hours=4)).strftime("%d/%m/%Y %H:%M HLV")
valid_vals = grid_c[np.isfinite(grid_c)]

meta = {
    "actualizado_hlv": actualizado_hlv,
    "escena": os.path.basename(key),
    "min_c": round(float(np.nanmin(valid_vals)), 1) if valid_vals.size else None,
    "max_c": round(float(np.nanmax(valid_vals)), 1) if valid_vals.size else None,
}
with open("salida/lst_goes19.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False)

print(f"OK -> salida/lst_goes19.png ({actualizado_hlv} · máx {meta['max_c']} °C)")