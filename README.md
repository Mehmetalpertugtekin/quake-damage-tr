# quake-damage-tr

**Post-earthquake building damage assessment from satellite imagery, adapted to Türkiye's building stock.**

CEN 455 Graduation Project — Mehmet Alper TUĞTEKİN (220601066)

## Research questions

- **RQ1** – How well does a model trained on the global xBD dataset perform, zero-shot, on the 6 February 2023 Kahramanmaraş earthquake when measured with the *same* label definition?
- **RQ2** – How much does fine-tuning with a small number of local (Türkiye) labels improve that performance?
- **RQ3** – Which damage types are still missed after adaptation?

## Data

| Source | Role | Link |
| --- | --- | --- |
| xBD (xView2) | Training data, pre/post optical, 4 damage levels | https://xview2.org |
| BRIGHT – Turkey-EQ-2023 | Türkiye labels + pre-event Maxar optical tiles (1,114 tiles, 135,033 buildings) | https://zenodo.org/records/14619797 |
| Maxar Open Data – Kahramanmaras 2023 | Post-event optical imagery (CC BY-NC 4.0) | https://maxar.com/open-data/turkey-earthquake-2023 |

### Common label scheme (3 classes, follows BRIGHT)

| Code | Class | xBD source classes |
| --- | --- | --- |
| 0 | background | background |
| 1 | intact | no-damage |
| 2 | damaged | minor-damage + major-damage |
| 3 | destroyed | destroyed |

An ablation will also test mapping xBD *minor-damage → intact*, because BRIGHT conservatively labels ambiguous cases as intact.

## Pipeline

1. Download BRIGHT Turkey tiles (pre-event optical + labels, GeoTIFF).
2. For each tile, find Maxar post-event optical scenes covering its footprint (index: opengeos/maxar-open-data; 1,065 post-event scenes within 10 days, same CRS as BRIGHT: EPSG:32637).
3. Resample the post-event image onto the tile grid; per tile, find the shift that maximises the NCC of gradient images and how ambiguous that peak is.
4. Reliability is judged by peak sharpness, not absolute NCC (dense urban tiles have low NCC at steep angles). Reliable tiles keep their own shift; others take the median of reliable neighbours within 600 m, or 1200 m ("neighbours_far"). Test results are reported per source as a robustness check.
5. Train a Siamese change-detection model on xBD (3-class), evaluate zero-shot on Türkiye, then fine-tune with k local tiles.

## Repository layout

```
configs/      experiment settings (YAML)
data/         raw / interim / processed  (git-ignored)
docs/         notes, assignment material
notebooks/    exploration
scripts/      command-line data tools
src/quakedmg/ library code (labels, metrics, registration)
tests/        unit tests (pytest)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Status

- [x] Repository skeleton, label mapping, metrics, registration utilities
- [x] Download BRIGHT Turkey subset and inspect tiles (1,114 tiles, EPSG:32637, 0.35 m; building pixels: intact 93.0%, damaged 4.1%, destroyed 2.9%)
- [x] Match Maxar post-event imagery to BRIGHT tiles (1,114/1,114 tiles have a candidate)
- [x] Align all tiles: 673 own, 283 neighbours, 157 neighbours_far, 1 rejected; class shares of accepted tiles match the full set (destroyed 2.9%). Limitation: median off-nadir of the post-event scenes is 34 deg; only ~10% of tiles have a scene steeper than 25 deg within 10 days.
- [ ] Baseline model on xBD
- [ ] Zero-shot and fine-tuning experiments on Türkiye

## License & attribution

Code: MIT. Maxar imagery is CC BY-NC 4.0 (non-commercial, academic use only). BRIGHT: see its repository.
