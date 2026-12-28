"""Build the independent East Coast 12-hour NOAA base-reflectivity image cache.

The source observations are NOAA MRMS; the only transformations are geographic
cropping/reprojection to the calibrated GOES-19 EUS grid and color
classification. No precipitation is derived. This cache is independent of QPE.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, quote
from urllib.request import urlopen
import gzip
import json
import math
import time
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "radar-east"
FRAMES = OUT / "frames"
BASE = "https://noaa-mrms-pds.s3.amazonaws.com/"
PRODUCT = "MergedBaseReflectivityQC_00.50"
# Fixed grid shared by the regional basemap, inset, and future standalone viewer.
# The NOAA STAR EUS display registration is calibrated against coastline and
# state boundaries, then snapped to the nominal 2 km ABI fixed grid.
for asset in ("grid.json", "basemap.png", "boundaries.png"):
    if not (OUT / asset).is_file():
        raise FileNotFoundError(f"Required regional radar asset missing: data/radar-east/{asset}")
GRID = json.loads((OUT / "grid.json").read_text(encoding="utf-8"))
GRID_ID = "goes19-eus-2km-calibrated-v1"
if GRID["id"] != GRID_ID:
    raise ValueError("Unexpected East Coast grid")
BOUNDS = GRID["bounds"]
W, H = GRID["width"], GRID["height"]
CRS = GRID["projection"]
STEP = 10 * 60
WINDOW = 12 * 3600
UTC = timezone.utc
KEY_RE = re.compile(r"MRMS_MergedBaseReflectivityQC_00\.50_(\d{8}-\d{6})\.grib2\.gz$")
# Distinct reflectivity bins, not rainfall inches. Low echoes below 5 dBZ are transparent.
COLORS = [(5, (65,180,240)), (15, (0,105,230)), (20, (0,195,90)),
          (30, (20,140,25)), (40, (255,230,0)), (45, (255,150,0)),
          (50, (244,45,25)), (60, (190,0,175)), (70, (240,190,255))]

def fetch(url, timeout=55):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=timeout) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def archive_keys(now):
    dates = sorted({(now - timedelta(hours=13)).date(), now.date()})
    result = []
    for day in dates:
        params = {"list-type": "2", "prefix": f"CONUS/{PRODUCT}/{day:%Y%m%d}/", "max-keys": "1000"}
        while True:
            root = ET.fromstring(fetch(BASE + "?" + urlencode(params)))
            for node in root.findall(".//{*}Key"):
                key = node.text or ""
                match = KEY_RE.search(key)
                if match:
                    stamp = datetime.strptime(match[1], "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
                    if now - timedelta(hours=13) <= stamp <= now + timedelta(minutes=1):
                        result.append((int(stamp.timestamp()), key))
            token = root.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
    return sorted(set(result))

def select_frames(keys):
    if not keys:
        raise RuntimeError("No recent NOAA radar observations found")
    end = keys[-1][0]
    bins = {}
    for t, key in keys:
        if t >= end - WINDOW:
            bins[t // STEP] = (t, key)
    return sorted(bins.values())

def render_frame(record):
    t, key = record
    stamp = datetime.fromtimestamp(t, UTC).strftime("%Y%m%d-%H%M%S")
    name = f"east_v1_{stamp}.png"
    path = FRAMES / name
    if path.is_file():
        try:
            with Image.open(path) as im:
                if im.size != (W, H) or im.mode != "RGBA":
                    raise ValueError("Invalid cached frame")
                im.verify()
            return {"t": t * 1000, "path": "frames/" + name, "source": BASE + key}
        except Exception:
            path.unlink()
    raw = gzip.decompress(fetch(BASE + quote(key, safe="/")))
    with rasterio.MemoryFile(raw) as memory, memory.open() as src:
        tags = src.tags(1)
        if (src.count != 1 or not src.crs or tags.get("GRIB_UNIT") not in ("[dBZ]", "dBZ")
                or tags.get("GRIB_ELEMENT") != "MergedBaseReflectivityQC"
                or int(tags["GRIB_VALID_TIME"].split()[0]) != t):
            raise ValueError(f"Wrong NOAA source metadata for {name}: {tags}")
        values = np.full((H, W), np.nan, dtype=np.float32)
        reproject(rasterio.band(src, 1), values, src_transform=src.transform,
                  src_crs=src.crs, src_nodata=src.nodata, dst_crs=CRS,
                  dst_transform=from_bounds(*BOUNDS, W, H), dst_nodata=np.nan,
                  resampling=Resampling.nearest, num_threads=1)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    # NOAA table: -999 = no coverage; -99 = missing/no return. Keep no coverage
    # distinguishable from the transparent low/no-echo background.
    rgba[(~np.isfinite(values)) | (values <= -999)] = (125, 125, 125, 135)
    for lower, rgb in COLORS:
        rgba[np.isfinite(values) & (values >= lower)] = (*rgb, 218)
    temp = path.with_suffix(".tmp")
    Image.fromarray(rgba, "RGBA").save(temp, format="PNG", optimize=True)
    temp.replace(path)
    return {"t": t * 1000, "path": "frames/" + name, "source": BASE + key}

def main():
    FRAMES.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    selected = select_frames(archive_keys(now))
    frames = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(render_frame, record): record for record in selected}
        for job in as_completed(jobs):
            try:
                frames.append(job.result())
            except Exception as exc:
                print("Radar frame unavailable:", jobs[job][0], str(exc)[:220], flush=True)
    if not frames:
        raise RuntimeError("All radar requests failed; retaining previous manifest")
    frames.sort(key=lambda f: f["t"])
    end = frames[-1]["t"]
    # Do not regress the latest published observation on a failed refresh.
    old_path = OUT / "manifest.json"
    if old_path.exists():
        try:
            old = json.loads(old_path.read_text())
            if old.get("end", 0) > end:
                raise RuntimeError("New radar data older than previous manifest")
            # Retain previously validated observations in this window if a new
            # frame request failed. Limit to one observation per 10-minute bin.
            by_bin = {f["t"] // (STEP * 1000): f for f in frames}
            if old.get("version") == 2 and old.get("gridId") == GRID_ID and old.get("bounds") == BOUNDS:
                for f in old.get("frames", []):
                    if (end - WINDOW * 1000 <= f["t"] <= end
                            and re.fullmatch(r"frames/east_v1_\d{8}-\d{6}\.png", f["path"])
                            and (OUT / f["path"]).is_file()):
                        by_bin.setdefault(f["t"] // (STEP * 1000), f)
            frames = sorted(by_bin.values(), key=lambda f: f["t"])
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    frames = [f for f in frames if end - WINDOW * 1000 <= f["t"] <= end]
    manifest = {"version": 2, "product": "NOAA MRMS MergedBaseReflectivityQC",
                "gridId": GRID_ID, "projection": CRS,
                "bounds": BOUNDS, "width": W, "height": H,
                "windowHours": 12, "sampleMinutes": 10, "end": end,
                "frames": frames}
    temp = OUT / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(old_path)
    keep = {f["path"] for f in frames}
    for path in FRAMES.glob("east_v1_*.png"):
        if "frames/" + path.name not in keep:
            path.unlink()
    print(f"Radar cache: {len(frames)} frames; {datetime.fromtimestamp(frames[0]['t']/1000,UTC)} to {datetime.fromtimestamp(end/1000,UTC)}", flush=True)

if __name__ == "__main__":
    main()
