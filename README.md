# quake-damage-tr

[![tests](https://github.com/Mehmetalpertugtekin/quake-damage-tr/actions/workflows/tests.yml/badge.svg)](https://github.com/Mehmetalpertugtekin/quake-damage-tr/actions/workflows/tests.yml)

**Building damage from satellite images after the 6 February 2023 Kahramanmaraş earthquake: how well
does a globally trained model transfer to Türkiye, and what does a little local data change?**

CEN 455 Graduation Project · Mehmet Alper TUĞTEKİN (220601066) · supervisor Asst. Prof. Dr. V. Nida KILIÇ

![Five real test buildings: a correct detection, a snow false alarm fixed by fine-tuning, an oblique false alarm, a missed collapse and one lost after fine-tuning](results/figures/fig10_error_gallery.png)

## Questions and answers

| | question | short answer |
|---|---|---|
| **RQ1** | How well does a Siamese U-Net trained on xBD work zero-shot on the 2023 earthquake? | Poorly. 37.7% of intact buildings are called destroyed, against 70% of destroyed buildings found; destroyed precision is 0.024. The 3-class xView2-style score is 0.234, below every single xBD event (0.25–0.70). One training run; an independent repeat gives 20–33% false alarms (below). |
| **RQ2** | How much do a few hundred local labels help? | Fine-tuning on 200 tiles cuts false alarms to 6.7 ± 2.5% and doubles damage F1 (0.066 → 0.143), but destroyed recall drops from 0.70 to 0.53. The false-alarm drop holds in every test scene; the recall figures depend on one scene (below). |
| **RQ3** | Where does it still fail? | Oblique post-event images (above 35°) and snow. Near-vertical images give 2.7% false alarms even zero-shot, but recall there is only 0.46 (61 destroyed buildings). Only 10 post-event scenes exist, so this is an association across scenes, not a proven cause. |

All numbers are building-level on the Türkiye test half (580 tiles, 38,951 buildings), with a geographic
split (0.05° blocks, `results/split/turkey_split.csv`) so fine-tuning and test tiles come from different blocks. Neighbouring
tiles can still meet at block borders, and 3 of the 7 test scenes also have tiles in the fine-tuning pool.

**How buildings are defined and scored.** A building is a 4-connected component of building pixels in the
BRIGHT label raster, and its verdict is a majority vote of the model's pixels inside that footprint. The
reference footprints are given (oracle localisation); footprints that touch in the raster count as one
building, which is why there are fewer buildings than BRIGHT's polygon count. 1,971 test buildings (5.1%) lie
mostly outside the post-event image; the main tables score them as the model sees them. Leaving them out
changes little: zero-shot false alarms 37.7% → 36.0%, fine-tuned 6.7% → 6.6%, destroyed recall 0.70 → 0.69
and 0.53 → 0.55 (`scripts/coverage_sensitivity.py`, `results/coverage_sensitivity/summary.json`).

## Results

| | xBD test | Türkiye zero-shot | Türkiye fine-tuned, k = 200 (3 draws) |
|---|---|---|---|
| xView2-style score, 3 classes (pixel) | 0.821 pooled; single events 0.25–0.70 | 0.234 | 0.376 ± 0.007 |
| damage F1 (buildings) | – | 0.066 | 0.143 ± 0.017 |
| destroyed recall | – | 0.701 | 0.528 ± 0.049 |
| destroyed precision | – | 0.024 | 0.097 ± 0.020 |
| intact called destroyed | – | 37.7% | 6.7 ± 2.5% |

± is the standard deviation over the 3 random draws of the fine-tuning tiles (population formula, n = 3; the
sample formula gives about 1.2 times larger values). The score merges xBD *minor* and *major damage*, so it
is not comparable with the 4-class xView2 leaderboard; the xBD value pools all test events, and the Mexico
earthquake alone scores 0.25. The zero-shot recall reads 0.701 here and 0.703 in `test_turkey.csv`: the
fine-tuning notebook re-scores the zero-shot model and finds one destroyed building fewer (351 vs 352).

**One scene decides the recall.** The test half has only 7 post-event scenes, and the 43.6° scene holds 340 of
the 501 destroyed buildings (`scripts/scene_sensitivity.py`, `results/scene_sensitivity/summary.json`):

| scene angle | intact | destroyed | zero-shot: false alarms / recall | fine-tuned: false alarms / recall |
|---|---|---|---|---|
| 6.0° | 1,692 | 40 | 2.1% / 0.42 | 0.7% / 0.38 |
| 23.1° | 1,324 | 21 | 3.5% / 0.52 | 0.8% / 0.22 |
| 27.8° | 1,089 | 20 | 2.6% / 0.75 | 0.5% / 0.48 |
| 29.2° | 16,598 | 65 | 20.1% / 0.42 | 0.5% / 0.11 |
| 34.0° | 2,126 | 1 | 14.0% / 1.00 | 0.6% / 0.33 |
| 43.6° | 11,783 | 340 | 66.9% / 0.79 | 19.9% / 0.65 |
| 44.2° | 3,217 | 14 | 82.3% / 1.00 | 2.6% / 0.36 |
| **all 7 scenes** | 37,829 | 501 | 37.7% / 0.70 | 6.7% / 0.53 |
| **without the 43.6° scene** | 26,046 | 161 | 24.5% / 0.53 | 0.8% / 0.26 |

Fine-tuning lowers false alarms in all 7 scenes. Without the 43.6° scene fine-tuned recall is only 0.26, so
the 0.53 above is mostly a result about that scene. The intervals quoted in this README resample tiles; with
scenes as the unit, the drop in false alarms from fine-tuning is 31.0 points with a range of 13.9 to 51.0
(7 scenes: a sensitivity range, not a calibrated interval).

**Independent repeat.** An [external review](https://github.com/Mehmetalpertugtekin/quake-damage-tr/pull/1) by GitHub user eata7 rebuilt
the tiles from the public sources (the released models give the same verdict on more than 99% of buildings)
and retrained the models with this recipe on other hardware. These are the reviewer's runs, not ours:

- D1, 5 training seeds: 20–33% zero-shot false alarms and recall 0.49–0.72, against 37.7% and 0.70 here. Our
  zero-shot figures are one run at the high end; the xBD score barely moves (0.80–0.83).
- D4, 4 seeds: 29–44% false alarms. The drop to 16.2% reported below was not reproduced.
- Fine-tuning with each of the 10 scenes held out in turn, on two base models: mean false alarms fall in every
  scene the model never saw (pooled 23% to 7%), least in the 43.6° scene (29% to 26%).

Other findings:

- **A rule baseline** (pixel difference and structure inside each footprint, thresholds tuned on the pool
  half) finds 32–38% of destroyed buildings at 24–28% false alarms. The two are not at the same operating
  point; in near-vertical images (below 25°), where the comparison is cleanest, the network raises 2.7% false
  alarms against 11.5–14.9% for the rules.
- **Registration matters.** One fixed model, six versions of the post-event image (37,714 buildings with
  image cover, `results/alignment_ablation*/`). Every version except ours is resampled once more, which
  smooths it; a half-pixel control shows that smoothing alone lowers false alarms by 3.4 points. At equal
  smoothing, our per-tile alignment has 9.2 points fewer false alarms than no alignment and 1.7 points
  fewer than one shift per scene (paired bootstrap, 95% CIs [8.4, 9.9] and [1.3, 2.0]). In the raw run,
  where only the other versions are smoothed, the figures are none 41.7%, scene median 34.2%, ours 35.9%.
  Leave-one-out on 670 tiles: predicting a tile's shift from its neighbours errs by 2.2 px (median), from
  the scene median by 3.3 px. On 7 fixed control points our shifts leave a median error of 3.0 px (scene
  median 6.0, no shift 13.1), but a mean of 9.0 px (8.6 and 12.8): on the 3 points in tiles aligned from
  distant neighbours ours is worse than the scene median (median 23.2 vs 16.5 px). Seven points support the
  direction of the result, not precise values. The search window ends at ±32.5 px, and 214 of the 1,113 tiles
  end up at that limit, 155 of them in the 43.6° scene, so their true shift may be larger.
- **Fine-tuning is not just a stricter threshold.** Ranking buildings by the predicted probability of
  *destroyed*, ROC-AUC rises from 0.72 (zero-shot) to 0.86–0.88 after fine-tuning (paired bootstrap
  +0.14 [0.12, 0.17]). At the fine-tuned model's false-alarm rate (10.2%, draw 0), even a threshold chosen
  on the test half itself lets the zero-shot model find only 28% of destroyed buildings, against 59%
  (`results/calibration/summary.json`, figure 12).
- **Counting minor damage as intact (D4) helped in our run, but this was not reproduced.** Training xBD
  *minor damage* as intact cut zero-shot false alarms from 37.7% to 16.2% without any Turkish label
  (paired bootstrap −21.6 points [−23.2, −19.9]); destroyed recall falls from 0.70 to 0.54. At the same
  false-alarm rate the stricter D1 model finds only 38% of destroyed buildings, so in this
  pair D4 is not just more cautious (`results/d4_minor_intact/comparison.json`). Each arm is one training run,
  and four retrained copies in the external review gave 29–44%, so the difference may be training variation.
  D4 is an experiment, not the BRIGHT rule: BRIGHT turns only *possibly damaged* labels into intact, while
  visible cracks and missing roof parts count as damaged there too.
- **False alarms follow the image angle.** Zero-shot false alarms are 2.7% below 25°, 18.4% at 25–35° and
  70.2% above 35° off-nadir (`results/scene_conditions/scenes.csv`). The angle groups hold 1–4 scenes each,
  each with its own date, area and snow, and one 43.6° scene holds 340 of the 501 destroyed test buildings,
  so this is an association across few scenes; the confidence intervals resample tiles, not scenes. A review
  rule that defers every tile above 28° would defer 420 of the 501 destroyed buildings, so it is not a
  substitute for fine-tuning.
- **What a field team gets.** Checking buildings in order of the predicted probability of *destroyed*,
  the first 500 hold 141 destroyed buildings with the fine-tuned model (draw 0), against 18 zero-shot and 6.4
  in random order. If people check the 20% of buildings the fine-tuned model is least sure of, false alarms
  fall to 3.9% and 80% of destroyed buildings are found (an upper bound: reviewers assumed right). False
  alarms are highest on buildings under 100 m² (47.3% zero-shot, 8.8% fine-tuned)
  (`scripts/operational_analysis.py`, `results/operational/`, figures 13–15).
- **Grad-CAM is exploratory.** For buildings the xBD model calls destroyed in a
  snow-free 43.6° scene, the centre of its attention is offset from the footprint in one common direction
  (mean resultant length 0.37, Rayleigh p = 4 × 10⁻¹⁰, 22% of attention inside the footprint); in a 6.0°
  scene no common direction is detected (0.12, p = 0.56), but that sample is small (38 against 150
  buildings), so the test has little power there. The offset also has a measurement problem: the first 15 buildings per
  tile are taken in raster order, and the attention window is cut at the crop edge, which can by itself
  produce a common direction. So this does not show why oblique images fail
  (`scripts/explain_gradcam.py`, `results/explain/`, figure 16).

![D3: fine-tuning with k local tiles](results/figures/fig8_d3_finetuning.png)

## Try the demo (offline, laptop CPU)

The demo needs the Türkiye tile package, which is not in this repository (the imagery is non-commercial and
too large), and the ONNX models, which `python scripts/download_models.py` downloads from the GitHub release
`models-v1` (CC BY-NC-SA 4.0); see [demo/README.md](demo/README.md). The API tests run without either on a
synthetic tile.

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python demo/app.py            # opens http://127.0.0.1:8000
```

Map of all tiles coloured by image angle or by the share of buildings destroyed (reference or model);
pick a tile to compare before/after with a slider, run either model (1.0 s per tile on an Intel Core
i5-12450H laptop, 3.0 s on a 2-core cloud CPU; `results/benchmark/`) and
compare the verdicts with the reference. A team-capacity slider and an 8-step presentation mode
("Sunum modu", arrow keys) are built in.

Or in a container (Docker Desktop on Windows; data, models and results are mounted, not copied):

```powershell
docker compose up --build     # http://localhost:8000
```

**API.** Everything the map does is an HTTP call, documented at <http://127.0.0.1:8000/docs> (Swagger UI,
works offline) and in [docs/API.md](docs/API.md). `GET /api/buildings/{model}/{tile}.geojson` gives every
building of a tile with the model's verdict as GeoJSON for QGIS.

A Turkish project page with the main results is linked from the QR codes in [docs/qr/](docs/qr/).

## Reproduce

| step | where | output |
|---|---|---|
| download BRIGHT Türkiye, match Maxar post-event scenes | `scripts/fetch_bright_turkey.py`, `scripts/find_maxar_post.py` | `data/raw/` |
| register post-event images | `scripts/align_post_event.py` | `data/processed/turkey_optical/` |
| package for Colab/Kaggle | `scripts/package_kaggle.py` | `data/kaggle/` |
| D1: train on xBD | `notebooks/02_baseline_xbd.ipynb` (GPU) | `results/d1_siamese_r34/` |
| D2: zero-shot on Türkiye, split | `notebooks/03_evaluate_d1_d2.ipynb` (GPU) | `results/d1_siamese_r34/test_turkey.csv` |
| D3: fine-tune with k = 10, 50, 200 | `notebooks/04_finetune_turkey_d3.ipynb` (GPU) | `results/d3_finetune/` |
| registration ablation | `notebooks/05_alignment_ablation.ipynb` (GPU) | `results/alignment_ablation/` |
| calibration control (re-thresholding vs fine-tuning) | `notebooks/06_calibration_control.ipynb` (GPU) | `results/calibration/` |
| baseline, scene conditions, statistics | `scripts/rule_baseline.py`, `scene_conditions.py`, `alignment_stats*.py`, `consensus_check.py`, `review_rules.py`, `d3_analysis.py`, `coverage_sensitivity.py`, `scene_sensitivity.py` | `results/` |
| control points | `scripts/fixed_control_points.py` | `results/control_points/` |
| figures 1–9, figure 10 | `scripts/make_figures.py`, `scripts/error_gallery.py` | `results/figures/` |
| operational analysis (capacity, size, review), Grad-CAM | `scripts/operational_analysis.py`, `scripts/explain_gradcam.py` | `results/operational/`, `results/explain/`, figures 13–16 |
| demo image (CI builds it and calls the API) | `Dockerfile`, `docker-compose.yml`, `.github/workflows/docker.yml` | – |
| ONNX export, CPU speed | `scripts/export_onnx.py`, `scripts/benchmark_inference.py` | `models/`, `results/benchmark/` |

Every number in the report comes from a file in `results/`. The train/test split and the tile table
(bounds, post-event scene, shift, angle) are in `results/split/`. Every model's verdict for every
building is in the per-building tables (`results/*/turkey_buildings.csv`, `results/d3_finetune/buildings_*.csv`,
`results/calibration/buildings_*.csv`, `results/rule_baseline/building_features.csv`; 54 MB), so every
building-level number can be recomputed on a CPU without the images or the models.
`tests/test_published_numbers.py` recomputes the figures quoted in this README and the model card from those
tables: the result tables cell by cell, the other figures by searching for the text. The three ONNX models are on the GitHub release
`models-v1` (`scripts/download_models.py`, CC BY-NC-SA 4.0, see [MODEL_CARD.md](MODEL_CARD.md)).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # CPU: analysis, demo, tests (pinned versions)
pip install -r requirements-train.txt               # only for training / ONNX export (GPU)
pip install -e .
pytest                                              # 46 tests (25 unit + 10 API and demo + 11 checks of the quoted numbers), also run on GitHub Actions
```

## Repository layout

```
configs/      reference settings (YAML, documentation only: each notebook sets its values in its first cell)
data/         raw / interim / processed / kaggle  (not in git)
demo/         offline web demo (FastAPI + Leaflet, ONNX Runtime); Dockerfile at the root
docs/         API reference and QR codes
models/       ONNX models (not in git; scripts/download_models.py fetches them from the release)
notebooks/    GPU experiments (Colab)
results/      result tables and figures used in the report
scripts/      command-line data and analysis tools
src/quakedmg/ library code: labels, metrics, registration, model
tests/        unit tests (pytest)
```

## Label scheme (follows BRIGHT)

| code | class | xBD source classes |
|---|---|---|
| 0 | background | background |
| 1 | intact | no-damage |
| 2 | damaged | minor-damage + major-damage |
| 3 | destroyed | destroyed |

## Model, data and licences

- What the models are for and where they fail: [MODEL_CARD.md](MODEL_CARD.md).
- Data sources, licences and the credit lines for figures: [DATA_LICENSES.md](DATA_LICENSES.md).
  All imagery is non-commercial (xBD CC BY-NC-SA 4.0; BRIGHT and Maxar CC BY-NC 4.0).
- Code: MIT ([LICENSE](LICENSE)).

Imagery in the figures: Maxar Open Data (CC BY-NC 4.0); labels: BRIGHT (Chen et al., 2025).
