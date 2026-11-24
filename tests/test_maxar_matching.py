import importlib.util
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


find = _load("find_maxar_post")
align = _load("align_post_event")


def _box(w, s, e, n):
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _item(dt, clouds, off_nadir, geom, cid):
    return {"type": "Feature", "geometry": geom,
            "properties": {"datetime": dt, "tile:clouds_percent": clouds, "view:off_nadir": off_nadir,
                           "gsd": 0.3, "catalog_id": cid, "visual": f"https://x/{cid}.tif"}}


def test_post_event_filter_and_ranking():
    big = _box(36.0, 37.0, 37.0, 38.0)
    features = [
        _item("2021-02-28T08:10:22Z", 0, 5, big, "pre"),          # before event
        _item("2023-03-11T08:00:00Z", 0, 5, big, "late"),         # after 10-day window
        _item("2023-02-08T08:00:00Z", 0, 25, big, "steep"),
        _item("2023-02-11T08:00:00Z", 0, 10, big, "best"),
        _item("2023-02-07T08:00:00Z", 40, 5, big, "cloudy"),
        _item("2023-02-09T08:00:00Z", 0, 5, _box(30, 30, 31, 31), "elsewhere"),
    ]
    items = find.post_event_items(features, max_days=10)
    assert {it["catalog_id"] for it in items} == {"steep", "best", "cloudy", "elsewhere"}

    tiles = [{"properties": {"tile": "t0"}, "geometry": _box(36.4, 37.4, 36.41, 37.41)},
             {"properties": {"tile": "t1"}, "geometry": _box(10, 10, 10.01, 10.01)}]
    rows, unmatched = find.match_tiles(tiles, items, top=3)
    assert unmatched == 1
    assert [r["catalog_id"] for r in rows] == ["best", "steep", "cloudy"]
    assert rows[0]["rank"] == 0


def _write_tif(path, img, transform):
    with rasterio.open(path, "w", driver="GTiff", height=img.shape[1], width=img.shape[2], count=3,
                       dtype="uint8", crs="EPSG:32637", transform=transform, nodata=0) as dst:
        dst.write(img)


def test_resample_onto_reads_tile_window(tmp_path):
    rng = np.random.default_rng(0)
    scene = (rng.random((3, 200, 200)) * 200 + 20).astype(np.uint8)
    post_tf = from_origin(600000.0, 4200070.0, 0.35, 0.35)
    _write_tif(tmp_path / "post.tif", scene, post_tf)
    # pre tile = 64x64 window starting 50 px right, 40 px down, on the same grid
    pre_tf = from_origin(600000.0 + 50 * 0.35, 4200070.0 - 40 * 0.35, 0.35, 0.35)
    _write_tif(tmp_path / "pre.tif", scene[:, 40:104, 50:114], pre_tf)

    pre_img, post_img, profile = align.resample_onto(tmp_path / "pre.tif", str(tmp_path / "post.tif"))
    assert post_img.shape == (3, 64, 64)
    assert profile["transform"] == pre_tf
    assert np.abs(post_img.astype(int) - pre_img.astype(int)).mean() < 1.0


def test_fetch_and_finalize_consume_matcher_rows(tmp_path):
    """End-to-end contract: rows shaped exactly like find_maxar_post's CSV must work."""
    rng = np.random.default_rng(1)
    from scipy import ndimage
    base = ndimage.gaussian_filter(rng.random((300, 300)), 2)
    scene = np.stack([(base * 200 + 20).astype(np.uint8)] * 3)
    post_tf = from_origin(600000.0, 4200070.0, 0.35, 0.35)
    _write_tif(tmp_path / "post.tif", scene, post_tf)
    pre_tf = from_origin(600000.0 + 60 * 0.35, 4200070.0 - 50 * 0.35, 0.35, 0.35)
    (tmp_path / "pre").mkdir()
    pre_path = tmp_path / "pre" / "t0_pre_disaster.tif"
    _write_tif(pre_path, scene[:, 50:210, 60:220], pre_tf)

    bad = {k: "" for k in find.FIELDS} | {"tile": "t0", "rank": "0", "catalog_id": "A",
                                          "href": str(tmp_path / "missing.tif")}
    good = bad | {"rank": "1", "catalog_id": "B", "href": str(tmp_path / "post.tif")}
    ok, log = align.fetch_tile("t0", pre_path, [good, bad], tmp_path / "raw")
    assert ok
    assert [r["catalog_id"] for r in log] == ["A", "B"]           # rank order, fallback works
    assert log[0]["decision"].startswith("error")
    assert set().union(*log) <= set(align.FETCH_LOG)

    final = align.finalize(tmp_path / "raw", tmp_path / "pre", tmp_path / "out", max_shift=10)
    row = final[0]
    assert row["decision"] == "accepted" and row["source"] == "own"
    assert abs(row["dy"]) < 0.5 and abs(row["dx"]) < 0.5        # same grid: no shift needed
    assert set(row) <= set(align.FINAL_LOG)
    assert (tmp_path / "out" / "t0_post_disaster.tif").exists()


def test_footprint_report_detects_duplicate_origins():
    diag = _load("diagnose_alignment")
    rows = [{"west": "36.9", "north": "37.6", "east": "36.904"},
            {"west": "36.9", "north": "37.6", "east": "36.904"},
            {"west": "36.91", "north": "37.6", "east": "36.914"}]
    rep = diag.footprint_report(rows)
    assert rep["tiles"] == 3 and rep["distinct_origins"] == 2


def test_windowed_phase_recovers_shift_under_brightness_change():
    diag = _load("diagnose_alignment")
    from scipy import ndimage
    rng = np.random.default_rng(3)
    base = ndimage.gaussian_filter(rng.random((256, 256)), 3)
    pre = np.stack([base * 255] * 3)
    post = np.stack([ndimage.shift(base, (4, -6), order=1, mode="nearest") * 120 + 60] * 3)  # darker, shifted
    dy, dx = diag.windowed_phase_shift(pre, post)
    assert dy == pytest.approx(-4, abs=0.5) and dx == pytest.approx(6, abs=0.5)


def test_finalize_resumes_from_cache(tmp_path, monkeypatch):
    """Second run must reuse shift_estimates.csv instead of recomputing."""
    rng = np.random.default_rng(4)
    from scipy import ndimage
    img = np.stack([(ndimage.gaussian_filter(rng.random((200, 200)), 2) * 200 + 20).astype(np.uint8)] * 3)
    tf = from_origin(600000.0, 4200070.0, 0.35, 0.35)
    (tmp_path / "pre").mkdir(); (tmp_path / "raw").mkdir()
    _write_tif(tmp_path / "pre" / "t0_pre_disaster.tif", img, tf)
    with rasterio.open(tmp_path / "raw" / "t0_post_raw.tif", "w", driver="GTiff", height=200, width=200,
                       count=3, dtype="uint8", crs="EPSG:32637", transform=tf, nodata=0) as dst:
        dst.write(img)
        dst.update_tags(catalog_id="S")
    first = align.finalize(tmp_path / "raw", tmp_path / "pre", tmp_path / "out" / "opt", max_shift=10)
    assert (tmp_path / "out" / "shift_estimates.csv").exists()

    def boom(job):
        raise AssertionError("should have used the cache")
    monkeypatch.setattr(align, "_estimate_one", boom)
    second = align.finalize(tmp_path / "raw", tmp_path / "pre", tmp_path / "out" / "opt", max_shift=10)
    assert first[0]["dy"] == second[0]["dy"] and second[0]["source"] == "own"
