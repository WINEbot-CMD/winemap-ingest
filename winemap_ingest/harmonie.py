"""The HARMONIE forecast for the Netherlands at 2 km (Jasper, 9 Dec 2026; winemap-nl docs/20). KNMI took its 2 km set
(uwcw_ha43_nl_2km) off the public map service around 8 Dec 2026; the successor `uwcw-ha-det-nl-s1` (2 km, hourly, 60 h
ahead, a new run every hour; CC BY 4.0) comes only as NetCDF files through the Open Data API. This job copies the newest
run into winemap-wx as small COGs that the viewer and the alarms read, every hour.

    harmonie/<run>/temp.tif    2 m temperature (°C); band i = the time steps[i]
    harmonie/<run>/rain.tif    rain (mm) in the hour before steps[i]
    harmonie/index.json        the run shown, its time steps, the files and the grid

The Netherlands with a margin is cut out of KNMI's grid (regular lat/lon, about 0.029° x 0.018° = 2 km). Each file:
float32 (temperature rounded to 0.1, rain to 0.01), NaN = no data, DEFLATE COG in 128 x 128 tiles (one place reads one
small tile per band), EPSG:4326. A new run goes into its own folder; the index moves to it when both files are there;
runs beyond the last KEEP go. Three Open Data API requests per new run (a list, two download links).

    python -m winemap_ingest.harmonie          # in the workflow, every hour
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

import netCDF4
import numpy as np
import rasterio.shutil
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from .knmi import Knmi
from .store import open_store

DATASET = ("uwcw-ha-det-nl-s1", "1.0")
FIELDS = {"temp": "air-temperature-hagl", "rain": "total-precipitation-accumulation-01h-gl"}
ROUND = {"temp": 1, "rain": 2}
BOX = (3.0, 50.6, 7.6, 53.8)  # west, south, east, north (degrees): the Netherlands and a margin
PREFIX = "harmonie/"
INDEX = PREFIX + "index.json"
KEEP = 3
BLOCK = 128  # GDAL's COG driver supports 128 and up
SOURCE = "KNMI, HARMONIE uwcw-ha-det-nl-s1 (CC BY 4.0)"
RUN_RE = re.compile(r"_(\d{8}T\d{2})_")


def run_of(filename: str) -> str | None:
    """The run (YYYYMMDDTHH) in a KNMI file name, e.g. uwcw-ha-det-nl-2km_20261209T13_air-temperature-hagl.nc."""
    m = RUN_RE.search(filename)
    return m.group(1) if m else None


def newest_complete_run(names: list[str]) -> str | None:
    """The newest run for which all FIELDS are in the list."""
    have: dict[str, set[str]] = {}
    for n in names:
        r = run_of(n)
        if r:
            have.setdefault(r, set()).add(n)
    for r in sorted(have, reverse=True):
        if all(file_name(r, f) in have[r] for f in FIELDS.values()):
            return r
    return None


def file_name(run: str, field: str) -> str:
    return f"uwcw-ha-det-nl-2km_{run}_{field}.nc"


def read_field(raw: bytes, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[datetime]]:
    """values (time, lat, lon), latitudes, longitudes, times (UTC) of one KNMI NetCDF file."""
    with netCDF4.Dataset("harmonie.nc", memory=raw) as d:
        v = np.asarray(d.variables[field][:], dtype=np.float32)
        lat = np.asarray(d.variables["latitude"][:], dtype=np.float64)
        lon = np.asarray(d.variables["longitude"][:], dtype=np.float64)
        times = [datetime.fromtimestamp(int(t), UTC) for t in d.variables["time"][:]]
    v = v.reshape(v.shape[0], v.shape[-2], v.shape[-1])  # drop the height / ground-level axis of length 1
    return v, lat, lon, times


def crop(v: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, dict]:
    """The BOX out of a (time, lat, lon) field, north up, and its grid (cell centres -> GeoTIFF corners)."""
    w, s, e, n = BOX
    rows = np.where((lat >= s) & (lat <= n))[0]
    cols = np.where((lon >= w) & (lon <= e))[0]
    sub = v[:, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    la, lo = lat[rows[0] : rows[-1] + 1], lon[cols[0] : cols[-1] + 1]
    if la[0] < la[-1]:  # KNMI's latitudes go up: a GeoTIFF starts at the north
        sub, la = sub[:, ::-1, :], la[::-1]
    dx = float((lo[-1] - lo[0]) / (len(lo) - 1))
    dy = float((la[0] - la[-1]) / (len(la) - 1))
    grid = {
        "crs": "EPSG:4326",
        "west": float(lo[0] - dx / 2),
        "north": float(la[0] + dy / 2),
        "dx": dx,
        "dy": dy,
        "width": int(sub.shape[2]),
        "height": int(sub.shape[1]),
    }
    return sub, grid


def cog(a: np.ndarray, grid: dict, descriptions: list[str]) -> bytes:
    """A (bands, H, W) float32 array as COG bytes in small tiles (via a temporary GTiff: never write into a COG)."""
    profile = dict(
        driver="GTiff",
        width=grid["width"],
        height=grid["height"],
        count=a.shape[0],
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(grid["west"], grid["north"], grid["dx"], grid["dy"]),
        nodata=np.nan,
    )
    with MemoryFile() as tmp:
        with tmp.open(**profile) as ds:
            ds.write(a.astype(np.float32))
            for i, d in enumerate(descriptions):
                ds.set_band_description(i + 1, d)
        with MemoryFile() as out:
            rasterio.shutil.copy(
                tmp.name,
                out.name,
                driver="COG",
                COMPRESS="DEFLATE",
                PREDICTOR="3",
                BLOCKSIZE=str(BLOCK),
                INTERLEAVE="BAND",
                OVERVIEWS="NONE",
            )
            return bytes(out.read())


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def run(store, knmi: Knmi, now: datetime | None = None, log=print) -> str | None:
    """Copies the newest complete run when it is newer than the one in the index. Returns the run copied, or None."""
    now = now or datetime.now(UTC)
    r = newest_complete_run(knmi.list_files_desc(DATASET, limit=60))
    index = json.loads(store.get(INDEX) or b"{}")
    if not r:
        log("no complete run listed")
        return None
    if index.get("id") == r:
        log(f"run {r} is already there")
        return None
    base = f"{PREFIX}{r}/"
    grid: dict = {}
    steps: list[str] = []
    for key, field in FIELDS.items():
        v, lat, lon, times = read_field(knmi.download(DATASET, file_name(r, field)), field)
        sub, grid = crop(v, lat, lon)
        sub = np.round(sub, ROUND[key])
        steps = [iso(t) for t in times]
        store.put(f"{base}{key}.tif", cog(sub, grid, steps), "image/tiff")
    run_time = datetime.strptime(r, "%Y%m%dT%H").replace(tzinfo=UTC)
    store.put(
        INDEX,
        json.dumps(
            {
                "version": 1,
                "id": r,
                "run": iso(run_time),
                "steps": steps,
                "files": {k: f"{r}/{k}.tif" for k in FIELDS},
                "grid": grid,
                "source": SOURCE,
                "updated": iso(now),
            }
        ).encode(),
        "application/json",
    )
    runs = sorted({k[len(PREFIX) :].split("/")[0] for k in store.list(PREFIX) if k.count("/") >= 2})
    for old in runs[:-KEEP]:
        for k in store.list(f"{PREFIX}{old}/"):
            store.delete(k)
    log(f"run {r}: {len(steps)} hours, {grid['width']} x {grid['height']} cells")
    return r


def main() -> None:
    run(open_store(None), Knmi(keep=60))


if __name__ == "__main__":
    main()
