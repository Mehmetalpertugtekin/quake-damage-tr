"""A one-tile data set and a tiny ONNX model, so the demo API can be tested without the real data.

    python tests/demo_fixture.py <folder>     # writes <folder>/data, models, results, cache

The tile is 1024 x 1024 px in UTM 37N, like the real tiles, with two reference buildings (one intact, one destroyed). The model
(tests/fixtures/dummy_siamese.onnx, a few hundred bytes) has the demo model's inputs and output (pre, post ->
4-class logits) but is a fixed 1x1 convolution, not a trained network.
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds

TILE = "turkey-earthquake_00000001"
SIZE = 1024
CRS, PIXEL = "EPSG:32637", 0.315                        # UTM 37N and 0.315 m pixels, like the BRIGHT tiles
X0, Y0 = 289_772.0, 4_100_530.0                          # top-left corner (Kahramanmaraş)
GRID = from_bounds(X0, Y0 - SIZE * PIXEL, X0 + SIZE * PIXEL, Y0, SIZE, SIZE)
WEST, SOUTH, EAST, NORTH = transform_bounds(CRS, "EPSG:4326", X0, Y0 - SIZE * PIXEL, X0 + SIZE * PIXEL, Y0)
MODEL = Path(__file__).resolve().parent / "fixtures" / "dummy_siamese.onnx"


def write_tif(path: Path, arr: np.ndarray) -> None:
    arr = arr if arr.ndim == 3 else arr[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=SIZE, height=SIZE, count=arr.shape[0], dtype="uint8",
                       crs=CRS, transform=GRID) as dst:
        dst.write(arr)


def make(root: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    data, models = root / "data", root / "models"
    pre = rng.integers(90, 140, (3, SIZE, SIZE), dtype=np.uint8)
    post = pre.copy()
    target = np.zeros((SIZE, SIZE), np.uint8)
    target[160:360, 160:400] = 1                            # building 1: intact
    target[600:840, 560:880] = 3                         # building 2: destroyed
    post[:, 600:840, 560:880] = 230                      # bright rubble
    write_tif(data / "pre" / f"{TILE}_pre_disaster.tif", pre)
    write_tif(data / "post" / f"{TILE}_post_disaster.tif", post)
    write_tif(data / "target" / f"{TILE}_building_damage.tif", target)
    cols = ["tile", "align_source", "dy", "dx", "ncc", "ambiguity", "catalog_id", "post_date", "off_nadir",
            "clouds_percent", "px_intact", "px_damaged", "px_destroyed", "west", "south", "east", "north"]
    with open(data / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        w.writerow([TILE, "own", 0.5, -1.0, 0.4, 0.01, "TESTSCENE", "2023-02-07", 12.0, 0.0,
                    int((target == 1).sum()), 0, int((target == 3).sum()), WEST, SOUTH, EAST, NORTH])
    models.mkdir(parents=True, exist_ok=True)
    shutil.copy(MODEL, models / "dummy_siamese.onnx")
    for d in ("results", "cache"):
        (root / d).mkdir(exist_ok=True)
    return dict(data=data, models=models, results=root / "results", cache=root / "cache")


def build_model(path: Path = MODEL) -> None:
    """Regenerate the dummy model (needs PyTorch; only the maintainer runs this)."""
    import torch

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Conv2d(3, 4, 1); self.b = torch.nn.Conv2d(3, 4, 1)
            with torch.no_grad():                        # brightness change raises 'destroyed' (class 3)
                for c in (self.a, self.b):
                    c.weight.zero_(); c.bias.zero_()
                self.b.weight[3] = 0.02; self.a.weight[3] = -0.02; self.b.bias[1] = 0.1
                self.b.bias[0] = 0.05

        def forward(self, pre, post):
            return self.a(pre) + self.b(post)

    x = torch.zeros(1, 3, SIZE, SIZE)
    torch.onnx.export(Dummy().eval(), (x, x), str(path), input_names=["pre", "post"], output_names=["logits"],
                      dynamic_axes={"pre": {2: "h", 3: "w"}, "post": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--build-model"]:
        build_model(); print("wrote", MODEL)
    else:
        print({k: str(v) for k, v in make(Path(sys.argv[1])).items()})
