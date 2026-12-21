# Offline demo

A local web app for the presentation, dark themed, with five pages in the top bar:

| page | address | what it shows |
|---|---|---|
| Landing | `#/` | the key numbers, a before/after of test tile 918 with each building's verdict, quick links to the seven areas |
| Map | `#/harita` | the working tool described below |
| Results | `#/sonuclar` | interactive charts read from `results/` through `GET /api/results`: model comparison, local data, viewing angle, team capacity, human review, alignment, building size, Grad-CAM |
| Method | `#/yontem` | the five steps from data to building verdict, drawn from real tiles |
| About | `#/hakkinda` | the project, what the tool is not, data licences, QR code and links |

On the map page: pick a tile of the 2023 Kahramanmaraş data on the map, compare
the before/after images with a slider, run the model on the laptop CPU and compare its building verdicts
with the BRIGHT reference labels. Tiles from oblique or snowy post-event images carry a reliability
notice whose numbers come from `results/scene_conditions/scenes.csv`.

The map has three layers (bottom-left): post-event image angle, share of buildings destroyed according
to the reference, and share destroyed according to the model chosen at the top. The damage layers cover
the test half only, so the reference and every model are compared on the same tiles. Zoomed out, nearby
tiles merge into one marker that shows the share; click it to zoom in to the tiles. On a selected tile,
"Compare all models" runs every model in `models/` and shows their verdicts side by side.

- **Where should teams go first?** The intro panel ranks the test tiles with a reliable image (not oblique,
  little snow) by the chosen model's predicted destroyed buildings, with numbered pins on the map, and says
  how many of the reference's destroyed buildings the first 10 tiles hold. Oblique or snowy tiles are listed
  apart as unconfirmed.
- **Team capacity:** under the ranking, a slider sets how many buildings a team can check (50 to 2,000).
  The panel shows how many destroyed buildings it finds if it visits the chosen model's most likely
  destroyed buildings first, against random order and a perfect ranking, and can frame those buildings'
  tiles on the map. Numbers come from `results/operational/capacity_ranking.json`
  (`scripts/operational_analysis.py`); the zero-shot and fine-tuned models have it, D4 does not.
- **Inspector tabs and hover:** a selected tile shows "Image and buildings" (viewer, layers, alignment,
  building card) and "Model result" (counts, confusion matrix, all-model comparison). Hovering a building in
  the viewer outlines it and names the reference and model verdicts.
- **Areas:** the seven areas (Kahramanmaraş, Adıyaman, Malatya, Hatay, Gaziantep, İslahiye, Osmaniye) are
  labelled on the overview map and can be jumped to from the panel or the landing page.
- **Presentation mode:** the "Sunum modu" button in the header starts an 8-step guided tour (overview,
  zero-shot vs fine-tuned map, team capacity, alignment on tile 602, the snow false alarm on tile 619,
  the correct detection on tile 918 with all models compared, conclusion). Arrow keys or a presentation
  clicker (PageUp/PageDown) move between steps, Esc exits. At start the demo runs every model on these
  three tiles in the background so the tour does not wait for the CPU.
- **Alignment on/off:** on a tile, shows the post-event image where it was before our alignment (moved back
  by the tile's shift) over the reference outlines, with a blink button and, for test tiles, the xBD
  model's false alarms with and without alignment from notebook 05 (`results/alignment_ablation/per_tile.csv`).
- **Click a building** in the viewer for each model's intact / damaged / destroyed probabilities (models
  already run on that tile) and the reference class; dragging still moves the before/after divider.
- **Offline satellite basemap:** small copies of the tile images are drawn on the map from zoom 12, so the
  map shows imagery without internet. They are built in the background at first start (a few minutes for
  all 1,113 tiles, cached in `demo/cache/thumbs/`); start the demo once before the presentation.

The interface is in Turkish by default; the TR/EN button in the header switches to English (texts in
`static/i18n.js`).

## Run (Windows, from the repository folder)

```powershell
.venv\Scripts\activate
pip install -r demo/requirements.txt
python demo/app.py            # opens http://127.0.0.1:8000 in the browser
```

No internet is needed (Leaflet, the Public Sans font and Swagger UI are bundled under
`demo/static/vendor`); the OpenStreetMap background only appears when online.

Other options: `--data`, `--models`, `--results`, `--cache` (or the environment variables `QD_DATA`,
`QD_MODELS`, `QD_RESULTS`, `QD_CACHE`), `--host`, `--port`, `--no-browser`, `--no-prewarm`.

## Run in Docker

```powershell
docker compose up --build     # from the repository folder; then open http://localhost:8000
```

The image (`Dockerfile`, Python 3.11 slim, same pinned packages) holds only the code. `docker-compose.yml`
mounts `data/kaggle/quake-damage-tr-turkey`, `models` and `results` read-only and shares `demo/cache` with
the non-Docker demo. The port is bound to this computer only. The container runs as a non-root user and
has a health check on `/api/health`.

## API

Every action of the map is an HTTP call: interactive docs at <http://127.0.0.1:8000/docs> (offline Swagger
UI) and a description with examples in [../docs/API.md](../docs/API.md). For example
`GET /api/buildings/d3_turkey_k200_full/turkey-earthquake_00000918.geojson` returns every building of the
tile with the model's verdict as GeoJSON, ready for QGIS.

## What it needs

| path | from |
|---|---|
| `data/kaggle/quake-damage-tr-turkey/` | `scripts/package_kaggle.py` (tiles.csv + pre/post/target GeoTIFFs) |
| `models/*.onnx` | `python scripts/download_models.py` (release `models-v1`), or `scripts/export_onnx.py <checkpoint.pt> models/<name>.onnx` for your own (every .onnx file appears in the model menu) |
| `results/d1_siamese_r34/turkey_buildings.csv` | notebook 03 (split and the D2 evaluation) |
| `results/d3_finetune/buildings_k200_full_s0.csv` | notebook 04 (map layer for the fine-tuned model) |
| `results/scene_conditions/*.csv` | `scripts/scene_conditions.py` |
| `results/operational/capacity_ranking.json` | `scripts/operational_analysis.py` (team-capacity slider; optional) |

Results are cached in `demo/cache/` (not in git), so a tile already run during rehearsal opens instantly.
Delete that folder to show the live run again.

## How the building verdict is computed

The model gives four probabilities per pixel (background, intact, damaged, destroyed). Inside every
reference building footprint, each pixel votes for the damage class with the highest probability; the
majority wins, ties go to the class with the higher mean probability. This is the same rule as in the
D2/D3 evaluation, so the numbers in the panel match the report.

Third-party code: Leaflet 1.9.4 (BSD-2-Clause), Public Sans (SIL Open Font License 1.1); licence files next to them.
