"""The demo's HTTP API on a one-tile fixture (tests/demo_fixture.py): status, tiles, a model run, the
building lookup, GeoJSON export and the offline API docs. Skipped when the demo's packages are missing."""
import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

for mod in ("fastapi", "uvicorn", "httpx", "onnxruntime", "rasterio", "PIL"):
    pytest.importorskip(mod)

from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_fixture  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TILE, MODEL = demo_fixture.TILE, "dummy_siamese"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    paths = demo_fixture.make(tmp_path_factory.mktemp("demo"))
    old = dict(os.environ)
    os.environ.update({f"QD_{k.upper()}": str(v) for k, v in paths.items()})
    spec = importlib.util.spec_from_file_location("demo_app_under_test", ROOT / "demo" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    yield TestClient(app.app)
    os.environ.clear(); os.environ.update(old)


def test_health(client):
    r = client.get("/api/health").json()
    assert r["ok"] and r["tiles"] == 1 and r["models"] == [MODEL]


def test_meta_lists_the_tile(client):
    m = client.get("/api/meta").json()
    t = m["tiles"][0]
    assert t["id"] == TILE and t["band"] == "clear" and t["shift_px"] == 1.1
    assert m["models"] == [MODEL]


def test_images_and_reference(client):
    assert client.get(f"/api/image/{TILE}/pre.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/reference/{TILE}.png").headers["content-type"] == "image/png"
    assert client.get(f"/api/image/{TILE}/during.jpg").status_code == 404
    assert client.get("/api/image/turkey-earthquake_99999999/pre.jpg").status_code == 404


def test_prediction_and_building(client):
    assert client.get(f"/api/prediction/{MODEL}/{TILE}").json() is None
    r = client.post(f"/api/predict/{MODEL}/{TILE}").json()
    assert r["buildings"] == 2 and r["reference"] == [1, 0, 1]
    assert r["destroyed_found"] == 1 and r["false_alarms"] == 0
    b = client.get(f"/api/building/{TILE}", params=dict(x=720 / 1024, y=720 / 1024)).json()
    assert b["reference"] == 2 and b["models"][MODEL][3] == 2          # destroyed, by reference and model
    assert client.get(f"/api/building/{TILE}", params=dict(x=0.99, y=0.01)).json() is None
    assert client.get(f"/api/building/{TILE}", params=dict(x=1.5, y=0.5)).status_code == 422
    assert client.post(f"/api/predict/missing_model/{TILE}").status_code == 404


def test_model_name_cannot_leave_the_cache(client):
    """A model name is a path segment of the cache; `..` or an unknown name must give 404, never a file."""
    planted = Path(os.environ["QD_CACHE"]).parent / f"{TILE}.json"     # one level above the cache
    planted.write_text('{"leak": true}')
    for bad in ("%2e%2e", "..", "no_such_model"):
        assert client.get(f"/api/prediction/{bad}/{TILE}").status_code == 404
        assert client.get(f"/api/overlay/{bad}/{TILE}/pixels.png").status_code == 404
        assert client.get(f"/api/buildings/{bad}/{TILE}.geojson").status_code == 404
        assert client.post(f"/api/predict/{bad}/{TILE}").status_code == 404


def test_geojson(client):
    r = client.get(f"/api/buildings/{MODEL}/{TILE}.geojson")
    assert r.headers["content-type"].startswith("application/geo+json")
    fc = r.json()
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 2
    by = {f["properties"]["reference"]: f for f in fc["features"]}
    d = by["destroyed"]
    assert d["properties"]["verdict"] == "destroyed" and d["properties"]["reliable"]
    xs, ys = zip(*d["geometry"]["coordinates"][0])
    assert demo_fixture.WEST <= min(xs) < max(xs) <= demo_fixture.EAST
    assert demo_fixture.SOUTH <= min(ys) < max(ys) <= demo_fixture.NORTH
    assert 7_500 < d["properties"]["area_m2"] < 7_700                  # 240 x 320 px of 0.315 m


def test_offline_api_docs(client):
    html = client.get("/docs").text
    assert "/static/vendor/swagger-ui/swagger-ui-bundle.js" in html and "cdn" not in html
    assert client.get("/static/vendor/swagger-ui/swagger-ui-bundle.js").status_code == 200
    spec = client.get("/openapi.json").json()
    assert {t["name"] for t in spec["tags"]} == {"status", "tiles", "models", "buildings"}
    assert "/api/buildings/{model}/{tile}.geojson" in spec["paths"]


def test_results_and_figures(client):
    r = client.get("/api/results")
    assert r.status_code == 200 and isinstance(r.json(), dict)       # the fixture has no result files: no blocks
    assert client.get("/api/figure/gradcam.png").status_code == 404
    assert client.get("/api/figure/secret.png").status_code == 404


def test_pages_are_served(client):
    html = client.get("/").text
    for view in ("view-home", "view-map", "view-results", "view-method", "view-about"):
        assert f'id="{view}"' in html
    for js in ("app.js", "pages.js", "i18n.js", "i18n_pages.js"):
        assert client.get(f"/static/{js}").status_code == 200


def test_page_texts_do_not_replace_map_texts():
    """i18n_pages.js is merged over i18n.js. A text function defined in both would silently change its
    arguments (the map tooltip once read "undefined" this way)."""
    static = Path(__file__).resolve().parents[1] / "demo" / "static"
    names = [set(re.findall(r"^ +(\w+): \(", (static / f).read_text(encoding="utf-8"), flags=re.M))
             for f in ("i18n.js", "i18n_pages.js")]
    assert all(names) and not names[0] & names[1]
