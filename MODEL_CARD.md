# Model card: Siamese U-Net for building damage after the 2023 Kahramanmaraş earthquake

Three models were trained in this project. They are published as ONNX files on the GitHub release
`models-v1`; `python scripts/download_models.py` puts them in `models/` and checks their SHA-256. They are
derived from non-commercial data (xBD is CC BY-NC-SA 4.0, the Maxar images CC BY-NC 4.0), so they are
released under **CC BY-NC-SA 4.0**: research and teaching only, with attribution, and adaptations under the
same terms.

| file | what it is |
|---|---|
| `d1_xbd_zero_shot.onnx` | trained on xBD only (D1); used zero-shot on Türkiye (D2) |
| `d3_turkey_k200_full.onnx` | the D1 model fine-tuned on 200 local Türkiye tiles, all layers (D3, draw 0) |
| `d4_minor_intact.onnx` | trained on xBD only, with xBD *minor damage* as intact (D4, one training run); zero-shot false alarms 16.2%, not reproduced in an independent repeat |

## Model

- **Architecture:** Siamese U-Net. One ResNet-34 encoder is shared by the pre- and post-event image; at
  every encoder level the two feature maps are concatenated and fused by a 1×1 convolution; a U-Net
  decoder predicts 4 classes per pixel (background, intact, damaged, destroyed). Code: `src/quakedmg/model.py`.
- **Input:** a pre-event and a post-event RGB image of the same area, uint8, normalised with ImageNet
  mean and standard deviation; any size divisible by 32 (tiles are 1024 × 1024 px).
- **Output:** per-pixel logits for the 4 classes. A building's verdict is a majority vote inside its
  footprint over the three damage classes (probabilities rescaled to sum to 1; ties go to the class with
  the higher mean probability).
- **Training (D1):** xBD train + tier3 (6,177 image pairs), 20 epochs, 512 px crops, AdamW, learning rate
  1e-4, weight decay 0.005, seed 42; model selection on the xBD hold split (200 pairs). xBD *minor* and
  *major damage* are merged into *damaged*, the BRIGHT label scheme. Settings: `results/d1_siamese_r34/config.json`.
- **Fine-tuning (D3):** k = 200 tiles drawn from the Türkiye pool half (geographic split, 0.05° blocks,
  seed 42), all layers trained. Notebook `notebooks/04_finetune_turkey_d3.ipynb`.
- **Size and speed:** about 101 MB per ONNX file; per 1024 px tile 1.0 s on an Intel Core i5-12450H laptop
  and 3.0 s on a 2-core cloud CPU (`results/benchmark/`), so the whole study area (1,113 tiles, 120 km²)
  takes about 19 minutes on the laptop and about an hour on the cloud CPU, without a GPU.

## Intended use

- Research and teaching: how far a globally trained damage model transfers to a Turkish earthquake and
  what a small amount of local labelling changes.
- A *first look* that helps decide where to send people or order better imagery, always checked by a person.

**Not intended for:** official damage declarations, insurance or compensation decisions, or any decision
about a single building without a field inspection. The models have not been validated by engineers.

## Evaluation

Test data: the Türkiye test half, 580 tiles and 38,951 reference buildings (BRIGHT labels, Maxar
post-event images taken within 10 days of the earthquake). Building-level scores; false-alarm rate is the
share of intact buildings called destroyed. D3 values are mean ± standard deviation (population formula)
over 3 random draws of the 200 tiles. A building is a 4-connected component of the BRIGHT label raster and
the reference footprints are given; 1,971 test buildings lie mostly outside the post-event image and are
scored as the model sees them (leaving them out: `results/coverage_sensitivity/summary.json`).

| | xBD test (D1) | Türkiye, zero-shot (D2) | Türkiye, fine-tuned k = 200 (D3) |
|---|---|---|---|
| xView2-style score, 3 classes (pixel level) | 0.821 (pooled; single events 0.25–0.70) | 0.234 | 0.376 ± 0.007 |
| damage F1 (buildings) | – | 0.066 | 0.143 ± 0.017 |
| destroyed recall | – | 0.701 | 0.528 ± 0.049 |
| destroyed precision | – | 0.024 | 0.097 ± 0.020 |
| false-alarm rate | – | 37.7% | 6.7 ± 2.5% |

False-alarm rate by post-event image angle (off-nadir):

| | below 25° | 25–35° | above 35° |
|---|---|---|---|
| zero-shot | 2.7% | 18.4% | 70.2% |
| fine-tuned k = 200 | 0.8 ± 0.3% | 0.5 ± 0.2% | 16.2 ± 6.0% |

By post-event scene (7 in the test half; D3 is the mean of the 3 draws):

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

The released D3 file is draw 0, whose false-alarm rate is 10.2%, the highest of the three draws.

Sources: `results/scene_sensitivity/summary.json`, `results/d1_siamese_r34/test_xbd.csv`, `results/d1_siamese_r34/test_turkey.csv`,
`results/d3_finetune/summary.csv`.

## Known limitations

- **One training run.** D1 and D4 were each trained once. In an independent repeat ([external review](https://github.com/Mehmetalpertugtekin/quake-damage-tr/pull/1)),
  five D1 runs gave 20–33% zero-shot false alarms (37.7% here) and four D4 runs 29–44% (16.2% here).
- **Recall rests on one scene.** Without the 43.6° scene, recall is 0.53 zero-shot and 0.26 fine-tuned.
- **Image angle and snow dominate the errors.** Above 35° off-nadir, and on the snowy 10 February scene,
  the zero-shot model calls most intact buildings destroyed. Fine-tuning removes most of these false
  alarms but not all (figure 10, row 3).
- **Fine-tuning trades recall for precision.** Destroyed recall falls from 0.70 to 0.53: the fine-tuned
  model misses collapses the zero-shot model found (figure 10, row 5).
- **Precision stays low.** Even after fine-tuning fewer than 1 in 10 *destroyed* calls is correct, because
  destroyed buildings are rare (501 of 38,951 in the test half). Use the output to rank areas, not to
  label buildings.
- **Reference footprints are needed.** Verdicts are computed inside BRIGHT building outlines; new or
  unmapped buildings get no verdict.
- **Registration.** Post-event images were shifted onto the pre-event grid by an automatic method
  (median error 3.0 px but mean 9.0 px on 7 fixed control points; the 3 points in tiles aligned from
  distant neighbours are off by up to 27 px, worse than one shift per scene); remaining shifts add errors on
  small buildings. 214 of 1,113 tiles, 155 of them in the 43.6° scene, end at the ±32.5 px search limit, so
  their true shift may be larger.
- **One event, one region, ten scenes.** Results hold for this earthquake, these scenes and the BRIGHT
  labelling rules; they are not a guarantee for other cities or sensors. The angle effect is an association
  across ten post-event scenes, one of which holds 340 of the 501 destroyed test buildings.
- **xBD contains little earthquake damage.** Its only earthquake in the test split (Mexico 2017, 38 pairs)
  gets a damage F1 of 0.0, against 0.81 over all xBD test pairs; the model has learnt mostly from wind,
  flood and fire damage, which is part of why zero-shot transfer is weak.

## Ethical considerations

Wrong *destroyed* calls can send help to the wrong place, and wrong *intact* calls can hide people in
need. The demo therefore shows a reliability notice on oblique or snowy tiles and the report recommends
human review of every destroyed call. The imagery is non-commercial (CC BY-NC 4.0), so the models and
outputs may only be used non-commercially. No personal data is used; images show buildings on a grid of
about 0.3 m (several scenes were taken at a coarser native resolution), not people.

## Data and licences

See [DATA_LICENSES.md](DATA_LICENSES.md).

## Citation

Tuğtekin, M. A. (2026). *Post-earthquake building damage assessment adapted to Türkiye* (CEN 455
Graduation Project). Department of Computer Engineering.
