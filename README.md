# quake-damage-tr

[![tests](https://github.com/Mehmetalpertugtekin/quake-damage-tr/actions/workflows/tests.yml/badge.svg)](https://github.com/Mehmetalpertugtekin/quake-damage-tr/actions/workflows/tests.yml)

**Building damage from satellite images after the 6 February 2023 Kahramanmaraş earthquake: how well
does a globally trained model transfer to Türkiye, and what does a little local data change?**

CEN 455 Graduation Project · Mehmet Alper TUĞTEKİN (220601066) · supervisor Asst. Prof. Dr. V. Nida KILIÇ

![Five real test buildings: a correct detection, a snow false alarm fixed by fine-tuning, an oblique false alarm, a missed collapse and one lost after fine-tuning](results/figures/fig10_error_gallery.png)

## Questions and answers

| | question | short answer |
|---|---|---|
| **RQ1** | How well does a Siamese U-Net trained on xBD work zero-shot on the 2023 earthquake? | Poorly. xView2 score falls from 0.821 (xBD test) to 0.234; 37.7% of intact buildings are called destroyed. |
| **RQ2** | How much do a few hundred local labels help? | Fine-tuning on 200 tiles cuts false alarms to 6.7 ± 2.5% and doubles damage F1 (0.066 → 0.143), but destroyed recall drops from 0.70 to 0.53. |
| **RQ3** | Where does it still fail? | Oblique post-event images (above 35°) and snow. Near-vertical images give 2.7% false alarms even zero-shot. |

All numbers are building-level on the Türkiye test half (580 tiles, 38,951 buildings), with a geographic
split (0.05° blocks) so no test building's neighbourhood was seen in fine-tuning.

## Results

| | xBD test | Türkiye zero-shot | Türkiye fine-tuned, k = 200 (3 draws) |
|---|---|---|---|
| xView2 score (pixel) | 0.821 | 0.234 | 0.376 ± 0.007 |
| damage F1 (buildings) | – | 0.066 | 0.143 ± 0.017 |
| destroyed recall | – | 0.701 | 0.528 ± 0.050 |
| destroyed precision | – | 0.024 | 0.097 ± 0.020 |
| intact called destroyed | – | 37.7% | 6.7 ± 2.5% |

Other findings:

- **A rule baseline** (pixel difference and structure inside each footprint, thresholds tuned on the pool
  half) finds only 32–38% of destroyed buildings: the network is not beaten by simple change detection.
- **Registration matters.** Without shifting the post-event image onto the pre-event grid, false alarms
  are 41.7%; with our neighbour-based shifts 35.9% (paired bootstrap difference −5.8 points, 95% CI
  −6.5 to −5.2). Leave-one-out: predicting a tile's shift from its neighbours errs by 2.2 px, from the
  scene median by 3.3 px. On 7 fixed control points our shifts leave a median error of 3.0 px (scene
  median 6.0, no shift 13.1).
- **Fine-tuning is not just a stricter threshold.** Ranking buildings by the predicted probability of
  *destroyed*, ROC-AUC rises from 0.72 (zero-shot) to 0.86–0.88 after fine-tuning (paired bootstrap
  +0.14 [0.12, 0.17]). At the fine-tuned model's false-alarm rate (10.2%), even a threshold chosen on the
  test half itself lets the zero-shot model find only 28% of destroyed buildings, against 59%
  (`results/calibration/summary.json`, figure 12).
- **The label convention explains part of the gap (D4).** Training xBD *minor damage* as intact, as
  BRIGHT labels light damage, cuts zero-shot false alarms from 37.7% to 16.2% without any Turkish label
  (paired bootstrap −21.6 points [−23.2, −19.9]); destroyed recall falls from 0.70 to 0.54. At the same
  false-alarm rate the stricter D1 model finds only 38% of destroyed buildings, so D4 is not just more
  cautious (`results/d4_minor_intact/comparison.json`).
- **Image angle explains most errors.** Zero-shot false alarms are 2.7% below 25°, 18.4% at 25–35° and
  70.2% above 35° off-nadir. A review rule that defers every tile above 28° would defer 420 of the 501
  destroyed buildings, so it is not a substitute for fine-tuning.
- **What a field team gets.** Checking buildings in order of the predicted probability of *destroyed*,
  the first 500 hold 141 destroyed buildings with the fine-tuned model, against 18 zero-shot and 6.4 in
  random order. If people check the 20% of buildings the fine-tuned model is least sure of, false alarms
  fall to 3.9% and 80% of destroyed buildings are found (an upper bound: reviewers assumed right). False
  alarms are highest on buildings under 100 m² (47.3% zero-shot, 8.8% fine-tuned)
  (`scripts/operational_analysis.py`, `results/operational/`, figures 13–15).
- **Grad-CAM supports the oblique-view explanation.** For buildings the xBD model calls destroyed in a
  snow-free 43.6° scene, the centre of its attention is offset from the footprint in one common direction
  (mean resultant length 0.37, Rayleigh p = 4 × 10⁻¹⁰, 22% of attention inside the footprint); in a 6.0°
  scene there is no common direction (0.13, p = 0.56). Supporting evidence from one scene per angle, not
  proof (`scripts/explain_gradcam.py`, `results/explain/`, figure 16).

![D3: fine-tuning with k local tiles](results/figures/fig8_d3_finetuning.png)

## Try the demo (offline, laptop CPU)

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python demo/app.py            # opens http://127.0.0.1:8000
```

Map of all tiles coloured by image angle or by the share of buildings destroyed (reference or model);
pick a tile to compare before/after with a slider, run either model (about 3 s per tile on the CPU) and
compare the verdicts with the reference. A team-capacity slider and an 8-step presentation mode
("Sunum modu", arrow keys) are built in. Needs the Türkiye tile package and the ONNX models; see
[demo/README.md](demo/README.md).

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
| baseline, scene conditions, statistics | `scripts/rule_baseline.py`, `scene_conditions.py`, `alignment_stats*.py`, `consensus_check.py`, `review_rules.py`, `d3_analysis.py` | `results/` |
| control points | `scripts/fixed_control_points.py` | `results/control_points/` |
| figures 1–9, figure 10 | `scripts/make_figures.py`, `scripts/error_gallery.py` | `results/figures/` |
| operational analysis (capacity, size, review), Grad-CAM | `scripts/operational_analysis.py`, `scripts/explain_gradcam.py` | `results/operational/`, `results/explain/`, figures 13–16 |
| demo image (CI builds it and calls the API) | `Dockerfile`, `docker-compose.yml`, `.github/workflows/docker.yml` | – |
| ONNX export, CPU speed | `scripts/export_onnx.py`, `scripts/benchmark_inference.py` | `models/`, `results/benchmark/` |

Every number in the report comes from a file in `results/`. Large per-building tables and model weights
are not in git (see `.gitignore`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # CPU: analysis, demo, tests (pinned versions)
pip install -r requirements-train.txt               # only for training / ONNX export (GPU)
pip install -e .
pytest                                              # 27 tests (21 unit + 6 API), also run on GitHub Actions
```

## Repository layout

```
configs/      experiment settings (YAML)
data/         raw / interim / processed / kaggle  (not in git)
demo/         offline web demo (FastAPI + Leaflet, ONNX Runtime); Dockerfile at the root
docs/         notes and assignment material
models/       ONNX and PyTorch weights (not in git)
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
