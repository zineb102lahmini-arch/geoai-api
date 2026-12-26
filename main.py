import base64
import io
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
            r_idx = min(max(red_band, 1), count)
            g_idx = min(max(green_band, 1), count)
            n_idx = min(max(nir_band, 1), count)

            red = src.read(r_idx).astype("float32")
            green = src.read(g_idx).astype("float32")
            nir = src.read(n_idx).astype("float32")

            nodata = src.nodata
            valid = np.ones_like(red, dtype=bool)
            if nodata is not None:
                valid &= (red != nodata) & (green != nodata) & (nir != nodata)

            eps = 1e-6
            ndvi = np.where(valid, (nir - red) / (nir + red + eps), np.nan)
            ndwi = np.where(valid, (green - nir) / (green + nir + eps), np.nan)

            area_note = None
            area_ha = None
            if pixel_area_m2 is not None:
                area_ha = float(np.sum(valid) * pixel_area_m2 / 10000.0)
            elif src.crs is not None and src.crs.is_projected and src.crs.linear_units == "metre":
                px_area = abs(src.transform.a * src.transform.e)
                area_ha = float(np.sum(valid) * px_area / 10000.0)
            else:
                area_note = "CRS machi metri; sift pixel_area_m2 bach n7sbo superficie b l-hectare."

            signature = {}
            for b in range(1, count + 1):
                arr = src.read(b).astype("float32")
                mask = valid if nodata is None else (valid & (arr != nodata))
                signature[f"band_{b}"] = float(np.nanmean(arr[mask])) if np.any(mask) else None

            fig, ax = plt.subplots(figsize=(6, 3))
            ndvi_vals = ndvi[np.isfinite(ndvi)]
            if ndvi_vals.size > 0:
                ax.hist(ndvi_vals, bins=30)
            ax.set_title("NDVI Histogram")
            buf = io.BytesIO()
            fig.tight_layout()
            fig.savefig(buf, format="png")
            plt.close(fig)
            hist_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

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
                "area_hectares": area_ha,
                "area_note": area_note,
                "spectral_signature": signature,
                "histogram_png_base64": hist_b64,
            }
