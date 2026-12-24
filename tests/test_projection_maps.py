import numpy as np
from rasterio.transform import from_origin

from winemap_ingest import projection_maps as pm


def test_delta_adds_the_change_rain_as_a_ratio_counts_not_below_zero():
    base = np.array([[1500.0, 400.0]])
    assert np.allclose(pm.delta(base, np.array([[[100.0, -50.0]]]), "EHI"), [[[1600.0, 350.0]]])
    assert np.allclose(pm.delta(base, np.array([[[1.1, 0.5]]]), "GSP"), [[[1650.0, 200.0]]])
    assert np.allclose(pm.delta(np.array([[2.0, 0.5]]), np.array([[[-3.0, 1.0]]]), "EHD"), [[[0.0, 1.5]]])


def test_to_grid_puts_the_coarse_cells_on_the_fine_grid_north_up():
    lat = np.array([50.0, 50.25])  # south to north, as the projection files
    lon = np.array([5.0, 5.25])
    a = np.array([[[1.0, 2.0], [3.0, 4.0]]])  # (1, lat, lon): north row = 3, 4
    grid = pm.Grid("EPSG:4326", from_origin(4.9, 50.35, 0.1, 0.1), 5, 5)
    out = pm.to_grid(a, lat, lon, grid, pm.Resampling.nearest)[0]
    assert out[0, 0] == 3 and out[0, -1] == 4  # the top row is the north
    assert out[-1, 0] == 1 and out[-1, -1] == 2


def test_only_the_years_from_2026():
    assert pm.FIRST == 2026 and list(pm.BASE) == list(range(2019, 2026))


def test_world_fills_one_grid_from_both_bands_with_the_historical_base(tmp_path, monkeypatch):
    import json

    from winemap_ingest import projections
    from winemap_ingest.store import LocalStore

    store = LocalStore(tmp_path / "s")
    lon = np.arange(0.5, 4.0)
    bands = {"world_n": np.arange(20.5, 60.0), "world_s": np.arange(-55.5, -8.0)}
    for band, lat in bands.items():
        for m, past, future in (("m1", 1000.0, 1200.0), ("m2", 1000.0, 1400.0)):
            for scen, years in (("historical", range(2001, 2015)), ("ssp245", range(2015, 2031))):
                v = np.array([past if y <= 2020 else future for y in years])[:, None, None] * np.ones((1, len(lat), 4))
                raw = projections.to_nc({b: v for b in projections.BCIS}, lat, lon, m, scen)
                store.put(projections.key(band, m, scen), raw)
    grid = pm.Grid("EPSG:4326", from_origin(0, 60, 1, 1), 4, 116)  # 60 N .. 56 S
    for y in range(2001, 2021):
        store.put(f"bci/era5land/world/EHI/{y}.tif", pm.cog_bytes(np.full((116, 4), 1500.0), grid))
    monkeypatch.setitem(pm.REGIONS["world"], "models", {"ensemble": ["m1", "m2"]})
    assert pm.run(store, store, ["ssp245"], ["EHI"], log=lambda *_: None, region="world") == 1
    a, _ = pm.read_tif(store.get("bci/cckp/world/ssp245/delta/ensemble/EHI/2026.tif"))
    assert np.allclose(a[:40], 1800) and np.allclose(a[68:], 1800)  # 1500 + the mean change (+200, +400)
    assert np.all(np.isnan(a[41:67]))  # between the bands (19 N .. 7 S): no model data
    assert store.get("bci/cckp/world/ssp245/raw/ensemble/EHI/2026.tif") is None  # the world: delta only
    assert store.get("bci/cckp/world/ssp245/delta/ensemble/EHI/series_p90.tif") is not None
    doc = json.loads(store.get("bci/cckp/world/ssp245/delta/ensemble/index.json"))
    assert doc["region"] == "world" and doc["base"] == [2001, 2020] and doc["bcis"]["EHI"]["years"][0] == 2026
