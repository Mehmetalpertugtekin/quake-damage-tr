# Data, models and licences

The code in this repository is MIT-licensed (see `LICENSE`). The data it uses is **not**: each source
keeps its own licence, and all three image sources are **non-commercial**. No image or label raster from
these datasets is stored in git; the scripts download or read them locally.

| Source | Used for | Licence | Attribution |
|---|---|---|---|
| **xBD** (xView2 challenge), via the Hugging Face mirror `hannan022/xview2-xbd` | training the D1 model (train + tier3), model selection (hold), xBD test | CC BY-NC-SA 4.0 | Gupta, R., Goodman, B., Patel, N., Hosfelt, R., Sajeev, S., Heim, E., Doshi, J., Lucas, K., Choset, H., & Gaston, M. (2019). *Creating xBD: A dataset for assessing building damage from satellite imagery.* CVPR Workshops. https://xview2.org |
| **BRIGHT**, Turkey-earthquake-2023 subset | pre-event images and building damage labels for Türkiye (1,114 tiles) | label data follow the licence of the optical images: CC BY-NC 4.0 for Maxar images | Chen, H., Song, J., Dietrich, O., Broni-Bediako, C., Xuan, W., Wang, J., Shao, X., Wei, Y., Xia, J., Lan, C., Schindler, K., & Yokoya, N. (2025). BRIGHT: A globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response. *Earth System Science Data, 17*, 6217–6253. https://doi.org/10.5194/essd-17-6217-2025 · data: https://zenodo.org/records/14619797 |
| **Maxar Open Data Program**, Kahramanmaraş earthquake 2023 | post-event images (10 scenes, 7–13 February 2023) | CC BY-NC 4.0 | Imagery © Maxar Technologies, provided through the Maxar Open Data Program. https://www.maxar.com/open-data/turkey-earthquake-2023 · scene index: opengeos/maxar-open-data |
| **OpenStreetMap** (demo background map, only when online) | map context in the demo | ODbL 1.0 | © OpenStreetMap contributors |

## What this means for the outputs

- The trained models (`models/*.onnx`) and every figure that shows imagery are derived from these
  datasets, so they may be shared for **research and teaching only**, not commercially. Because xBD is
  share-alike (SA), a redistributed model trained on it should carry the same CC BY-NC-SA 4.0 terms. The three ONNX
  models are published on the GitHub release `models-v1` under exactly these terms.
- Figures in the report and poster that show satellite images carry the credit
  "Imagery: Maxar Open Data (CC BY-NC 4.0); labels: BRIGHT (Chen et al., 2025)".
- The per-building result tables in `results/` and the tile table in `results/split/` contain only counts,
  classes, tile names, bounds and shifts, no imagery. Their reference classes come from the BRIGHT labels, so
  they are shared under the same terms (CC BY-NC 4.0, credit Chen et al., 2025).

## Third-party code bundled with the demo

| | licence |
|---|---|
| Leaflet 1.9.4 (`demo/static/vendor/leaflet`) | BSD-2-Clause |
| Public Sans font (`demo/static/vendor/fonts`) | SIL Open Font License 1.1 |
| Swagger UI 5.17.14 (`demo/static/vendor/swagger-ui`) | Apache-2.0 |
| Natural Earth country and province outlines (`demo/static/vendor/basemap`) | public domain |

The licence texts are next to the files.
