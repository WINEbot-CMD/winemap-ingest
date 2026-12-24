"""Maps of the climate projections for the viewer (Winemap docs/38, Jasper 31 Oct 2026).

In : projections/cckp/eu/<model>/<scenario>.nc   (winemap-climate; projections.py)
     bci/era5land/eu/<BCI>/<year>.tif           (winemap-wx; the measured ERA5-Land seasons, winemap-compute)
Out: bci/cckp/eu/<scenario>/<method>/<model>/   (winemap-wx, /wx/ on the site), the layout of the measured years:
         <BCI>/<year>.tif      the year's value, float32 COG on the ERA5-Land grid (0.1 degrees), NaN = sea
         <BCI>/cum/<year>.tif  running sums from 2025, for the mean of any period
         <BCI>/series.tif      every year as a band (the series at a point)
         <BCI>/series_p10.tif, series_p90.tif   (ensemble only) the 10th / 90th percentile of the 8 models per
                               year: the band of the outlook chart (Jasper, 31 Oct 2026)
         index.json            years, ranges, region means

Only the years from 2026 (Jasper: "no years before 2026 for the projections, so it is clear they are projections").
Two methods, to compare (Jasper: "do both"; docs/38 §8):
    delta  the measured level (ERA5-Land 2019-2025) + the models' change against their own 2019-2025; rain
           (GSP) as a ratio, counts kept at or above 0. Keeps the 0.1 degree detail, no step after the measured years.
    raw    the projections as the models give them (0.25 degrees, drawn as blocks on the 0.1 degree grid).
Models: "ensemble" = the mean of the 8 within the IPCC likely climate sensitivity; "ec-earth3" on its own.

World (Jasper, 24 Dec 2026, winemap-nl docs/66): --region world reads the bands world_n and world_s (and their
historical runs for 2001-2014), the measured bci/era5land/world, and writes bci/cckp/world/: delta only, base 2001-2020,
the ensemble only.

    python -m winemap_ingest.projection_maps [--region world] [--scenario ssp245] [--only EHI] [--spread-only]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path

import netCDF4
import numpy as np
import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from .projections import COMPARE, ENSEMBLE, HISTORICAL, SCENARIOS
from .store import R2Store, open_store

BCIS = ["EHI", "HI", "GST", "GSP", "EFD", "EHD", "TN"]
COUNTS = {"EFD", "EHD", "TN"}  # days: never below 0
RATIO = {"GSP"}  # rain: the change as a ratio
BASE = range(2019, 2026)  # the measured years the delta method starts from
FIRST = 2026  # the first year shown
DECIMALS = {"GST": 2}  # the rest: 1 (as winemap-compute)
COG = dict(compress="DEFLATE", predictor=3, blocksize=256, overview_resampling="nearest", BIGTIFF="NO")
METHODS = ["delta", "raw"]
MODELS = {"ensemble": ENSEMBLE, "ec-earth3": COMPARE}
# region -> its model bands (projections.py regions), the measured years the delta starts from, methods and models.
# The world (Jasper, 24 Dec 2026, winemap-nl docs/66): delta only, base 2001-2020 (the models' 2001-2014 from their
# historical runs), the 8-model mean only (~12 GB). Out: bci/cckp/<region>/... in both cases.
REGIONS = {
    "eu": {"bands": ["eu"], "base": BASE, "methods": METHODS, "models": MODELS},
    "world": {
        "bands": ["world_n", "world_s"],
        "base": range(2001, 2021),
        "methods": ["delta"],
        "models": {"ensemble": ENSEMBLE},
    },  # fmt: skip
}
TITLES = {
    "EHI": ("Huglin index, extended (Apr–Oct)", "°C·d", "sum"),
    "HI": ("Huglin index, standard (Apr–Sep)", "°C·d", "sum"),
    "GST": ("Growing season temperature", "°C", "mean"),
    "GSP": ("Growing season precipitation", "mm", "sum"),
    "EFD": ("Early frost days (15 Apr – 31 May)", "days", "count"),
    "EHD": ("Extreme heat days", "days", "count"),
    "TN": ("Tropical nights", "days", "count"),
}


class Grid:
    def __init__(self, crs, transform, width, height):
        self.crs, self.transform, self.width, self.height = crs, transform, width, height


def cog_bytes(a: np.ndarray, grid: Grid, tags: dict | None = None, count: int = 1, series: bool = False) -> bytes:
    """float32 COG, written in one copy step (the COG driver is copy-only); `series`: all bands in 16 x 16 blocks."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "a.tif", Path(tmp) / "b.tif"
        prof = dict(driver="GTiff", width=grid.width, height=grid.height, count=count, dtype="float32", crs=grid.crs,
                    transform=grid.transform, nodata=np.nan, interleave="pixel")  # fmt: skip
        with rasterio.open(src, "w", **prof) as o:
            o.write(a.astype("float32") if count > 1 else a.astype("float32")[None])
            if tags:
                o.update_tags(**{k: str(v) for k, v in tags.items()})
        if series:
            rio_copy(src, dst, driver="COG", **{**COG, "blocksize": 16, "overviews": "NONE"})
        else:
            rio_copy(src, dst, driver="COG", **COG)
        return dst.read_bytes()


def read_tif(raw: bytes) -> tuple[np.ndarray, Grid]:
    with rasterio.MemoryFile(raw) as m, m.open() as r:
        return r.read(1).astype("f8"), Grid(r.crs.to_string(), r.transform, r.width, r.height)


def model_years(
    store, model: str, scenario: str, bci: str, band: str = "eu", first: int | None = None
) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """(years, lat, lon) of one model run, the years, and its axes (lat south to north). With `first` before the
    scenario's first year (2015), the model's historical run is put in front (projections.py --historical)."""

    def read(name: str) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
        with netCDF4.Dataset("p.nc", memory=store.get(f"projections/cckp/{band}/{model}/{name}.nc")) as d:
            years = [int(y) for y in d["year"][:]]
            a = np.ma.filled(d[bci][:].astype("f8"), np.nan)
            return a, years, d["lat"][:].astype("f8"), d["lon"][:].astype("f8")

    a, years, lat, lon = read(scenario)
    if first is not None and first < years[0]:
        h, hy, _, _ = read(HISTORICAL)
        keep = [i for i, y in enumerate(hy) if first <= y < years[0]]
        a, years = np.concatenate([h[keep], a]), [hy[i] for i in keep] + years
    return a, years, lat, lon


def to_grid_into(out: np.ndarray, a: np.ndarray, lat: np.ndarray, lon: np.ndarray, grid: Grid, how: Resampling):
    """A (n, lat, lon) stack at 0.25 degrees onto the 0.1 degree grid of the measured maps, written into `out`
    (n, height, width) where it has values: several bands (the world's north and south) fill one grid."""
    res = float(lon[1] - lon[0])
    src_t = from_origin(lon[0] - res / 2, lat[-1] + res / 2, res, res)  # north-up: flip the rows
    flat = a.reshape(-1, len(lat), len(lon))[:, ::-1]
    tmp = np.empty((grid.height, grid.width))
    for i in range(flat.shape[0]):
        tmp.fill(np.nan)
        reproject(flat[i], tmp, src_transform=src_t, src_crs="EPSG:4326", dst_transform=grid.transform,
                  dst_crs=grid.crs, resampling=how, src_nodata=np.nan, dst_nodata=np.nan)  # fmt: skip
        np.copyto(out[i], tmp, where=np.isfinite(tmp))


def to_grid(a: np.ndarray, lat: np.ndarray, lon: np.ndarray, grid: Grid, how: Resampling) -> np.ndarray:
    """A (…, lat, lon) stack at 0.25 degrees onto the 0.1 degree grid of the measured maps."""
    out = np.full((int(np.prod(a.shape[:-2])), grid.height, grid.width), np.nan)
    to_grid_into(out, a, lat, lon, grid, how)
    return out.reshape(a.shape[:-2] + (grid.height, grid.width))


def delta(base_meas: np.ndarray, change: np.ndarray, bci: str) -> np.ndarray:
    """The measured level + the models' change (a ratio for rain); counts not below 0."""
    out = base_meas[None] * change if bci in RATIO else base_meas[None] + change
    return np.maximum(out, 0.0) if bci in COUNTS else out


def measured_mean(store_wx, region: str, bci: str, years) -> tuple[np.ndarray, Grid]:
    """The mean of the measured seasons (float32), read one year at a time (the world: 4.6 M cells a map)."""
    total = count = grid = None
    for y in years:
        a, grid = read_tif(store_wx.get(f"bci/era5land/{region}/{bci}/{y}.tif"))
        if total is None:
            total, count = np.zeros_like(a), np.zeros(a.shape, "i2")
        ok = np.isfinite(a)
        total[ok] += a[ok]
        count += ok
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("f4"), grid


def maps_for(store_clim, store_wx, scenario: str, bci: str, log=print, region: str = "eu") -> tuple[dict, dict]:
    """(method, model) -> (years from 2026, lat, lon) on the measured grid; and per method the ensemble's spread
    (p10, p90 of the models per year) on the same grid. A region of several bands (the world) fills one grid."""
    cfg = REGIONS[region]
    base, methods = cfg["base"], cfg["methods"]
    base_meas, grid = measured_mean(store_wx, region, bci, base)
    land = np.isfinite(base_meas)
    dec = DECIMALS.get(bci, 1)

    def finish(v: np.ndarray, as_delta: bool) -> np.ndarray:
        v = delta(base_meas, v, bci).astype("f4") if as_delta else v
        v[:, ~land] = np.nan
        return np.round(v, dec, out=v)

    out, spread = {}, {}
    for name, models in cfg["models"].items():
        grids: dict[str, np.ndarray] = {}  # what -> (years, height, width), filled band by band

        def put(what: str, a: np.ndarray, lat, lon, how: Resampling, grids=grids) -> None:
            if what not in grids:
                grids[what] = np.full((a.shape[0], grid.height, grid.width), np.nan, dtype="f4")
            to_grid_into(grids[what], a, lat, lon, grid, how)

        for band in cfg["bands"]:
            runs = []
            for m in models:
                a, years, lat, lon = model_years(store_clim, m, scenario, bci, band, base[0])
                runs.append(a)
            stack = np.stack(runs)  # (models, years, lat, lon)
            del runs
            yi = [years.index(y) for y in base]
            keep = [i for i, y in enumerate(years) if y >= FIRST]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                base_model = np.nanmean(stack[:, yi], 1, keepdims=True)  # each model's own base years
                fut = stack[:, keep]
                per = fut / np.where(base_model > 0, base_model, np.nan) if bci in RATIO else fut - base_model
                put("change", np.nanmean(per, 0), lat, lon, Resampling.bilinear)
                if "raw" in methods:
                    put("raw", np.nanmean(fut, 0), lat, lon, Resampling.nearest)
                if len(models) > 1:
                    # the band: the 10th and 90th percentile of the models each year (delta: of their change, added
                    # to the measured level as the mean is; raw: of their values)
                    for q in (10, 90):
                        put(f"delta{q}", np.nanpercentile(per, q, 0), lat, lon, Resampling.bilinear)
                        if "raw" in methods:
                            put(f"raw{q}", np.nanpercentile(fut, q, 0), lat, lon, Resampling.nearest)
            del stack, fut, per
            log(f"{scenario} {bci} {name} {band}: {len(keep)} years")
        out[("delta", name)] = (finish(grids.pop("change"), True), grid)
        if "raw" in methods:
            out[("raw", name)] = (finish(grids.pop("raw"), False), grid)
        if len(models) > 1:
            for method in methods:
                spread[method] = tuple(finish(grids.pop(f"{method}{q}"), method == "delta") for q in (10, 90))
    return out, spread


def write(
    store_wx, scenario: str, method: str, model: str, bci: str, maps: np.ndarray, grid: Grid, years: list[int],
    region: str = "eu",
):  # fmt: skip
    """Year files, running sums and the series, like winemap-compute's measured layers. Returns the index entry."""
    base = f"bci/cckp/{region}/{scenario}/{method}/{model}/{bci}"
    cum = np.where(np.isfinite(maps[0]), 0.0, np.nan)
    store_wx.put(f"{base}/cum/{years[0] - 1}.tif", cog_bytes(cum, grid, {"bci": bci}), "image/tiff")
    for i, y in enumerate(years):
        store_wx.put(f"{base}/{y}.tif", cog_bytes(maps[i], grid, {"bci": bci, "year": y}), "image/tiff")
        cum = cum + np.nan_to_num(maps[i])
        store_wx.put(f"{base}/cum/{y}.tif", cog_bytes(cum, grid, {"bci": bci, "sum_to": y}), "image/tiff")
    series = cog_bytes(maps, grid, {"years": ",".join(map(str, years))}, len(years), series=True)
    store_wx.put(f"{base}/series.tif", series, "image/tiff")
    title, unit, kind = TITLES[bci]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "title": title,
            "unit": unit,
            "kind": kind,
            "years": years,
            "range": [round(float(np.nanpercentile(maps, 2)), 2), round(float(np.nanpercentile(maps, 98)), 2)],
            "means": {str(y): round(float(np.nanmean(maps[i])), 2) for i, y in enumerate(years)},
            "counts": False,
        }


def write_spread(
    store_wx, scenario: str, method: str, bci: str, lo: np.ndarray, hi: np.ndarray, grid: Grid, years,
    region: str = "eu",
):  # fmt: skip
    """The band of the outlook chart: the models' 10th and 90th percentile per year, as series (one band a year)."""
    base = f"bci/cckp/{region}/{scenario}/{method}/ensemble/{bci}"
    for name, a in (("series_p10", lo), ("series_p90", hi)):
        raw = cog_bytes(a, grid, {"years": ",".join(map(str, years)), "percentile": name[-3:]}, len(years), series=True)
        store_wx.put(f"{base}/{name}.tif", raw, "image/tiff")


def run(
    store_clim, store_wx, scenarios: list[str], bcis: list[str], log=print, spread_only: bool = False,
    region: str = "eu",
) -> int:  # fmt: skip
    cfg = REGIONS[region]
    n = 0
    for scenario in scenarios:
        index = {(method, model): {} for method in cfg["methods"] for model in cfg["models"]}
        grid = None
        for bci in bcis:
            maps, spread = maps_for(store_clim, store_wx, scenario, bci, log, region)
            for method, (lo, hi) in spread.items():
                years = list(range(FIRST, FIRST + lo.shape[0]))
                grid_e = maps[(method, "ensemble")][1]
                write_spread(store_wx, scenario, method, bci, lo, hi, grid_e, years, region)
            del spread
            if spread_only:
                continue
            for (method, model), (v, grid) in maps.items():
                years = list(range(FIRST, FIRST + v.shape[0]))
                index[(method, model)][bci] = write(store_wx, scenario, method, model, bci, v, grid, years, region)
                n += 1
        if spread_only:
            continue
        for (method, model), entries in index.items():
            doc = {
                "version": 1,
                "source": "cckp",
                "region": region,
                "scenario": scenario,
                "method": method,
                "model": model,
                "models": cfg["models"][model],
                "base": [cfg["base"][0], cfg["base"][-1]],
                "formulas": "winemap-nl docs/12_bci_formulas.md, from monthly values (winemap-ingest projections.py)",
                "period": [2041, 2060],
                "generated": datetime.now(UTC).isoformat(timespec="seconds"),
                "grid": {
                    "crs": grid.crs,
                    "x0": grid.transform.c,
                    "y0": grid.transform.f,
                    "res": grid.transform.a,
                    "width": grid.width,
                    "height": grid.height,
                },  # fmt: skip
                "bcis": entries,
            }
            key = f"bci/cckp/{region}/{scenario}/{method}/{model}/index.json"
            old = json.loads(store_wx.get(key) or b"{}") if set(entries) != set(BCIS) else {}
            doc["bcis"] = {**old.get("bcis", {}), **entries}  # --only: keep the other BCIs
            store_wx.put(key, json.dumps(doc, indent=1, ensure_ascii=False).encode(), "application/json")
    return n


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--scenario", choices=SCENARIOS, help="one scenario (default: both)")
    a.add_argument("--only", choices=BCIS, help="one BCI (default: all)")
    a.add_argument("--spread-only", action="store_true", help="only the models' spread (series_p10 / p90)")
    a.add_argument("--region", default="eu", choices=sorted(REGIONS))
    args = a.parse_args()
    where = os.environ.get("WX_STORE", "r2")  # a folder for a local try-out: both stores in it
    if where != "r2":
        clim = wx = open_store(where)
    else:
        clim, wx = R2Store(bucket="winemap-climate", creds="R2_CLIMATE"), R2Store(bucket="winemap-wx")
    scenarios = [args.scenario] if args.scenario else SCENARIOS
    n = run(clim, wx, scenarios, [args.only] if args.only else BCIS, spread_only=args.spread_only, region=args.region)
    print(f"{n} layers written")


if __name__ == "__main__":
    main()
