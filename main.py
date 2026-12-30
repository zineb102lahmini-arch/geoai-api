from typing import Optional

import numpy as np
import rasterio
from fastapi import FastAPI, File, Form, UploadFile

app = FastAPI(title="GeoAI Raster API")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_raster(
    file: UploadFile = File(...),
    red_band: int = Form(3),
    green_band: int = Form(2),
    nir_band: int = Form(4),
    pixel_area_m2: Optional[float] = Form(None),
):
    raw = await file.read()

    with rasterio.MemoryFile(raw) as memfile:
        with memfile.open() as src:
            count = src.count
            if not all(1 <= b <= count for b in (red_band, green_band, nir_band)):
                return {
                    "filename": file.filename,
                    "bands_count": count,
                    "error": f"Image fiha {count} bands. NDVI/NDWI ma yt7sbouch: band mtlouba ma kaynach (khass NIR).",
                }

            red = src.read(red_band).astype("float32")
            green = src.read(green_band).astype("float32")
            nir = src.read(nir_band).astype("float32")

            nodata = src.nodata
            valid = np.ones_like(red, dtype=bool)
            if nodata is not None:
                valid &= (red != nodata) & (green != nodata) & (nir != nodata)

            eps = 1e-6
            ndvi = np.where(valid, (nir - red) / (nir + red + eps), np.nan)
            ndwi = np.where(valid, (green - nir) / (green + nir + eps), np.nan)

            px_area = None
            if pixel_area_m2 is not None:
                px_area = pixel_area_m2
            elif src.crs is not None and src.crs.is_projected and src.crs.linear_units == "metre":
                px_area = abs(src.transform.a * src.transform.e)

            water = valid & (ndwi >= 0)
            vegetation = valid & (ndvi >= 0.3) & ~water
            other = valid & ~water & ~vegetation

            def surface(mask):
                pixels = int(np.sum(mask))
                km2 = None if px_area is None else round(float(pixels * px_area / 1000000.0), 4)
                return {"pixels": pixels, "km2": km2}

            signature = {}
            for b in range(1, count + 1):
                arr = src.read(b).astype("float32")
                mask = valid if nodata is None else (valid & (arr != nodata))
                signature[f"band_{b}"] = float(np.nanmean(arr[mask])) if np.any(mask) else None

            def stats(arr):
                v = arr[np.isfinite(arr)]
                if v.size == 0:
                    return None
                return {
                    "min": float(np.min(v)),
                    "max": float(np.max(v)),
                    "mean": float(np.mean(v)),
                }

            return {
                "filename": file.filename,
                "bands_count": count,
                "ndvi_stats": stats(ndvi),
                "ndwi_stats": stats(ndwi),
                "pixel_area_m2": px_area,
                "surfaces": {
                    "total": surface(valid),
                    "water": surface(water),
                    "vegetation": surface(vegetation),
                    "other": surface(other),
                },
                "area_note": None if px_area is not None else "CRS machi metri; sift pixel_area_m2.",
                "spectral_signature": signature,
            }
    
