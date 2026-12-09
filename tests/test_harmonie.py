import json
from datetime import UTC, datetime

import netCDF4
import numpy as np
from rasterio.io import MemoryFile

from winemap_ingest import harmonie as h
from winemap_ingest.store import LocalStore

RUN = "20261209T13"


def nc_bytes(tmp_path, field: str, values) -> bytes:
    """A small KNMI-like NetCDF file: (time, 1, lat, lon), latitudes going up, 0.5 degree cells, 2..9 E, 49..56 N."""
    path = tmp_path / f"{field}.nc"
    lat = np.arange(49.0, 56.01, 0.5)
    lon = np.arange(2.0, 9.01, 0.5)
    times = [int(datetime(2026, 12, 9, 14 + i, tzinfo=UTC).timestamp()) for i in range(3)]
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("time", len(times))
        d.createDimension("hagl", 1)
        d.createDimension("latitude", len(lat))
        d.createDimension("longitude", len(lon))
        d.createVariable("time", "i8", ("time",))[:] = times
        d.createVariable("latitude", "f8", ("latitude",))[:] = lat
        d.createVariable("longitude", "f8", ("longitude",))[:] = lon
        v = d.createVariable(field, "f4", ("time", "hagl", "latitude", "longitude"))
        v[:] = values(len(times), len(lat), len(lon))
    return path.read_bytes()


class FakeKnmi:
    def __init__(self, files: dict[str, bytes], names: list[str]):
        self.files, self.names, self.downloads = files, names, 0

    def list_files_desc(self, dataset, limit=1):
        return self.names

    def download(self, dataset, name):
        self.downloads += 1
        return self.files[name]


def test_newest_complete_run_needs_every_field():
    names = [h.file_name("20261209T14", h.FIELDS["temp"])] + [h.file_name(RUN, f) for f in h.FIELDS.values()]
    assert h.run_of(names[0]) == "20261209T14"
    assert h.newest_complete_run(names) == RUN  # 14 UTC has no rain file yet


def test_run_cuts_out_the_netherlands_north_up_and_moves_the_index(tmp_path):
    # temperature = latitude (so north up is easy to see), rain 1.234 mm everywhere
    temp = nc_bytes(tmp_path, h.FIELDS["temp"], lambda t, ny, nx: np.broadcast_to(
        np.arange(49.0, 56.01, 0.5)[None, None, :, None], (t, 1, ny, nx)))  # fmt: skip
    rain = nc_bytes(tmp_path, h.FIELDS["rain"], lambda t, ny, nx: np.full((t, 1, ny, nx), 1.234))
    names = [h.file_name(RUN, h.FIELDS["temp"]), h.file_name(RUN, h.FIELDS["rain"])]
    knmi = FakeKnmi(dict(zip(names, [temp, rain], strict=True)), names)
    store = LocalStore(tmp_path / "store")

    assert h.run(store, knmi, log=lambda *_: None) == RUN
    index = json.loads(store.get(h.INDEX))
    assert index["run"] == "2026-12-09T13:00:00Z"
    assert index["steps"][0] == "2026-12-09T14:00:00Z" and len(index["steps"]) == 3
    with MemoryFile(store.get(f"harmonie/{index['files']['temp']}")) as m, m.open() as ds:
        assert ds.count == 3 and ds.crs.to_epsg() == 4326
        a = ds.read(1)
        assert a[0, 0] > a[-1, 0]  # north at the top
        assert 50.5 <= a[-1, 0] and a[0, 0] <= 54.0  # only the box (50.6 .. 53.8 N, cell centres)
        assert ds.block_shapes[0] == (h.BLOCK, h.BLOCK) or ds.width < h.BLOCK
    with MemoryFile(store.get(f"harmonie/{index['files']['rain']}")) as m, m.open() as ds:
        assert abs(float(ds.read(1)[0, 0]) - 1.23) < 1e-6  # rounded to 0.01 mm

    assert h.run(store, knmi, log=lambda *_: None) is None  # the same run again: nothing to do
    assert knmi.downloads == 2
