# Offline demo

A local web app for the presentation: pick a tile of the 2023 Kahramanmaraş data on the map, compare
the before/after images with a slider, run the model on the laptop CPU and compare its building verdicts
with the BRIGHT reference labels. Tiles from oblique or snowy post-event images carry a reliability
notice whose numbers come from `results/scene_conditions/scenes.csv`.

The map has three layers (bottom-left): post-event image angle, share of buildings destroyed according
to the reference, and share destroyed according to the model chosen at the top. The damage layers cover
the test half only, so the reference and every model are compared on the same tiles. Zoomed out, nearby
tiles merge into one marker that shows the share; click it to zoom in to the tiles. On a selected tile,
"Compare all models" runs every model in `models/` and shows their verdicts side by side.

The interface is in Turkish by default; the TR/EN button in the header switches to English (texts in
`static/i18n.js`).

## Run (Windows, from the repository folder)

```powershell
.venv\Scripts\activate
pip install -r demo/requirements.txt
python demo/app.py            # opens http://127.0.0.1:8000 in the browser
```

No internet is needed (Leaflet and the Public Sans font are bundled under `demo/static/vendor`); the
OpenStreetMap background only appears when online.

## What it needs

| path | from |
|---|---|
| `data/kaggle/quake-damage-tr-turkey/` | `scripts/package_kaggle.py` (tiles.csv + pre/post/target GeoTIFFs) |
| `models/*.onnx` | `scripts/export_onnx.py <checkpoint.pt> models/<name>.onnx` (every .onnx file appears in the model menu) |
| `results/d1_siamese_r34/turkey_buildings.csv` | notebook 03 (split and the D2 evaluation) |
| `results/d3_finetune/buildings_k200_full_s0.csv` | notebook 04 (map layer for the fine-tuned model; not in git) |
| `results/scene_conditions/*.csv` | `scripts/scene_conditions.py` |

Results are cached in `demo/cache/` (not in git), so a tile already run during rehearsal opens instantly.
Delete that folder to show the live run again.

## How the building verdict is computed

The model gives four probabilities per pixel (background, intact, damaged, destroyed). Inside every
reference building footprint, each pixel votes for the damage class with the highest probability; the
majority wins, ties go to the class with the higher mean probability. This is the same rule as in the
D2/D3 evaluation, so the numbers in the panel match the report.

Third-party code: Leaflet 1.9.4 (BSD-2-Clause), Public Sans (SIL Open Font License 1.1); licence files next to them.
