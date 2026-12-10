# Demo API

The demo is a FastAPI app (`demo/app.py`). Everything the map does goes through this HTTP API, so the same
data can be used from scripts, QGIS or another front end. It runs offline on the CPU.

- Interactive docs (Swagger UI, served from the demo's own files, no internet needed):
  <http://127.0.0.1:8000/docs>
- Machine-readable description: <http://127.0.0.1:8000/openapi.json>

Tiles are named like `turkey-earthquake_00000918`. Model names are the ONNX files in `models/`
(`d1_xbd_zero_shot`, `d3_turkey_k200_full`, `d4_minor_intact`). Class order is always intact, damaged,
destroyed.

## Endpoints

| Method and path | Returns |
|---|---|
| `GET /api/health` | `ok`, version, number of tiles, models found, ONNX Runtime version |
| `GET /api/meta` | everything the map loads at start: tiles with bounds, scene, viewing angle, snow, split, alignment shift; reliability bands; damage overview per model; team-capacity ranking |
| `GET /api/image/{tile}/{pre or post}.jpg` | the pre- or post-event image (post already aligned) |
| `GET /api/thumb/{tile}/{pre or post}.jpg` | 256 px copy, the offline basemap |
| `GET /api/reference/{tile}.png` | reference labels as a transparent PNG |
| `GET /api/outline/{tile}.png` | building outlines as a transparent PNG |
| `POST /api/predict/{model}/{tile}` | runs the model (a few seconds) or returns the saved run: building confusion matrix against the reference, false alarms, destroyed found, seconds |
| `GET /api/prediction/{model}/{tile}` | the saved run, or `null` |
| `GET /api/overlay/{model}/{tile}/{pixels or buildings}.png` | the model's result as a map layer |
| `GET /api/building/{tile}?x=&y=` | the building at a point (fractions of the tile, 0 to 1): reference class, area in m², each model's probabilities |
| `GET /api/results` | the numbers behind the Results page: model comparison, fine-tuning curve, per-scene false alarms, team capacity, human review, building size, alignment, rule baseline, ROC-AUC, Grad-CAM test (read from `results/`) |
| `GET /api/figure/{gradcam, pipeline or gallery}.png` | a report figure |
| `GET /api/buildings/{model}/{tile}.geojson` | every building as a lon/lat polygon with the model's verdict, probabilities, reference class, area and a `reliable` flag (false on oblique or snowy images) |

## Examples

PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/predict/d3_turkey_k200_full/turkey-earthquake_00000918
Invoke-WebRequest http://127.0.0.1:8000/api/buildings/d3_turkey_k200_full/turkey-earthquake_00000918.geojson -OutFile t918.geojson
```

bash:

```bash
curl -s http://127.0.0.1:8000/api/health
curl -s -X POST http://127.0.0.1:8000/api/predict/d3_turkey_k200_full/turkey-earthquake_00000918
curl -s "http://127.0.0.1:8000/api/building/turkey-earthquake_00000918?x=0.72&y=0.79"
curl -s -o t918.geojson http://127.0.0.1:8000/api/buildings/d3_turkey_k200_full/turkey-earthquake_00000918.geojson
```

Python:

```python
import requests
base = "http://127.0.0.1:8000"
tile, model = "turkey-earthquake_00000918", "d3_turkey_k200_full"
fc = requests.get(f"{base}/api/buildings/{model}/{tile}.geojson").json()
destroyed = [f for f in fc["features"] if f["properties"]["verdict"] == "destroyed"]
print(len(destroyed), "buildings called destroyed")
```

The GeoJSON opens directly in QGIS (Layer > Add Layer > Add Vector Layer) or on geojson.io. Footprints are
traced in the label GeoTIFF's own UTM grid and reprojected to EPSG:4326.

## Notes

- One inference runs at a time; results are cached in `demo/cache/` (or `/cache` in the container).
- The building verdict is the majority vote of the damage classes inside each reference footprint, the same
  rule as in the report.
- Research prototype: a `destroyed` verdict is a reason to check a building, not a final assessment.
- Tests: `tests/test_demo_api.py` runs every endpoint on a one-tile fixture with a dummy model
  (`tests/demo_fixture.py`); the `docker` workflow builds the image and calls the API inside the container.
