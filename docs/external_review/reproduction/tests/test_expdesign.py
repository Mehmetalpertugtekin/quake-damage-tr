import math

import pytest

import expdesign as ex


class FakeTiles:
    def __init__(self, n):
        self.px = {f"t{i:03d}": (0 if i % 3 == 0 else i) for i in range(n)}

    def destroyed_px(self, t):
        return self.px[t]


def test_draw_is_repeatable_and_has_k_distinct_tiles():
    T = FakeTiles(90); pool = sorted(T.px)
    for design in ("random", "stratified"):
        a = ex.sample_tiles(T, pool, 30, 1005, design); b = ex.sample_tiles(T, pool, 30, 1005, design)
        assert a == b and len(a) == len(set(a)) == 30 and set(a) <= set(pool)
        assert ex.sample_tiles(T, pool, 30, 1006, design) != a


def test_stratified_draw_keeps_destroyed_tiles_in_every_draw():
    T = FakeTiles(90); pool = sorted(T.px)
    for seed in range(20):
        d = ex.sample_tiles(T, pool, 30, seed, "stratified")
        assert 15 <= sum(T.px[t] > 0 for t in d) <= 25


def test_utm_distance_agrees_with_the_flat_estimate_within_two_percent():
    pytest.importorskip("rasterio")          # without PROJ the function falls back to the flat estimate and the test would compare it with itself
    a = dict(south=37.0, north=37.001, west=36.60, east=36.601)
    b = dict(south=37.0, north=37.001, west=36.61, east=36.611)
    (x1, y1), (x2, y2) = ex.tile_xy(a), ex.tile_xy(b)
    flat = math.dist(ex.tile_xy_flat(a), ex.tile_xy_flat(b))
    assert abs(math.hypot(x2 - x1, y2 - y1) - flat) / flat < 0.02


def test_buffer_removes_only_tiles_within_600_m():
    xy = {"h": (0.0, 0.0), "near": (599.0, 0.0), "edge": (601.0, 0.0), "far": (5000.0, 0.0)}.__getitem__
    assert ex.outside_buffer(["near", "edge", "far"], ["h"], xy, 600.0) == ["edge", "far"]


def test_append_and_done_tags_round_trip(tmp_path):
    p = tmp_path / "res.csv"
    assert ex.done_tags(p) == set()
    ex.append(p, [dict(tag="a", v=1)]); ex.append(p, [dict(tag="b", v=2)])
    assert ex.done_tags(p) == {"a", "b"}


def test_pick_shards_keeps_the_first_n_of_every_split():
    import xbd_prep
    shards = [f"data/{s}-{i:05d}.parquet" for s in ("train", "tier3", "hold", "test") for i in range(3)]
    assert xbd_prep.pick_shards(shards, None) == shards
    got = xbd_prep.pick_shards(shards, 1)
    assert got == sorted(f"data/{s}-00000.parquet" for s in ("train", "tier3", "hold", "test"))
