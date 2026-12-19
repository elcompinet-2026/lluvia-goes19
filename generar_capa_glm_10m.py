import io
import json
import os
from datetime import datetime, timedelta, timezone

import boto3
import numpy as np
from botocore import UNSIGNED
from botocore.config import Config
from netCDF4 import Dataset

BUCKET = "noaa-goes19"
PRODUCTO = "GLM-L2-LCFA"
LAT_MIN, LAT_MAX = 0.0, 13.0
LON_MIN, LON_MAX = -74.0, -57.0
VENTANA_MIN = 10
MAX_PUNTOS = 2500

os.makedirs("salida", exist_ok=True)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

ahora_utc = datetime.now(timezone.utc)
horas_buscar = sorted({
    (ahora_utc - timedelta(minutes=VENTANA_MIN + 5)).strftime("%Y/%j/%H/"),
    ahora_utc.strftime("%Y/%j/%H/"),
})

claves = []
for pref in horas_buscar:
    resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{PRODUCTO}/{pref}")
    for obj in resp.get("Contents", []):
        if obj["Key"].endswith(".nc"):
            claves.append(obj["Key"])

# GLM emite 1 archivo cada 20 s (~30 archivos = 10 minutos)
claves = sorted(claves)[-30:]

features = []
for key in claves:
    try:
        raw = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        with Dataset("inmemory.nc", memory=raw) as ds:
            if "flash_lat" not in ds.variables:
                continue
            lats = np.asarray(ds.variables["flash_lat"][:], dtype=float)
            lons = np.asarray(ds.variables["flash_lon"][:], dtype=float)
            energ = np.asarray(ds.variables["flash_energy"][:], dtype=float) * 1e15  # fJ

            mask = (
                np.isfinite(lats) & np.isfinite(lons)
                & (lats >= LAT_MIN) & (lats <= LAT_MAX)
                & (lons >= LON_MIN) & (lons <= LON_MAX)
            )
            if not np.any(mask):
                continue

            # Extraer hora del nombre del archivo (_sYYYYJJJHHMM...)
            s_part = key.split("_s")[1][:11]
            dt_utc = datetime.strptime(s_part, "%Y%j%H%M").replace(tzinfo=timezone.utc)
            hora_hlv = (dt_utc - timedelta(hours=4)).strftime("%d/%m %H:%M HLV")

            for la, lo, en in zip(lats[mask], lons[mask], energ[mask]):
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(float(lo), 4), round(float(la), 4)]},
                    "properties": {
                        "energia_fj": round(float(en), 1) if np.isfinite(en) else 0.0,
                        "hora_hlv": hora_hlv,
                    },
                })
    except Exception:
        continue

if len(features) > MAX_PUNTOS:
    features = features[-MAX_PUNTOS:]

actualizado_hlv = (ahora_utc - timedelta(hours=4)).strftime("%d/%m/%Y %H:%M HLV")
geojson = {
    "type": "FeatureCollection",
    "meta": {
        "actualizado_hlv": actualizado_hlv,
        "ventana_min": VENTANA_MIN,
        "total_descargas": len(features),
    },
    "features": features,
}

with open("salida/rayos_glm.json", "w", encoding="utf-8") as f:
    json.dump(geojson, f, ensure_ascii=False)

print(f"OK -> salida/rayos_glm.json ({len(features)} descargas · {actualizado_hlv})")