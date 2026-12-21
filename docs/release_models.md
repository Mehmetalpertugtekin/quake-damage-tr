Trained models for **quake-damage-tr** (CEN 455 Graduation Project, Mehmet Alper TUĞTEKİN, 2026).

Three Siamese U-Net models (ResNet-34 encoder) exported to ONNX for CPU inference with ONNX Runtime. Put them
in `models/` with `python scripts/download_models.py`, which also checks the SHA-256 below. What each model
is, how it was evaluated and where it fails: [MODEL_CARD.md](https://github.com/Mehmetalpertugtekin/quake-damage-tr/blob/main/MODEL_CARD.md).

| file | model | SHA-256 |
|---|---|---|
| `d1_xbd_zero_shot.onnx` | D1: trained on xBD only; used zero-shot on Türkiye (D2) | `b6209e2285149d03ed7cd586b7730dde8027c77be3ab8ac016fd7149ffa39b3f` |
| `d3_turkey_k200_full.onnx` | D3: D1 fine-tuned on 200 Türkiye tiles, all layers (draw 0) | `93ac7d4e8008b0ed8aae4213c70edaceb272379a018cb18fa0d0d0eb13008378` |
| `d4_minor_intact.onnx` | D4: trained on xBD with *minor damage* counted as intact | `47a90bda6e436669ca2101b422f6595807f3fbfac58eda99a425f7c376a7a25c` |

**Licence: CC BY-NC-SA 4.0** (https://creativecommons.org/licenses/by-nc-sa/4.0/). The models are trained on
xBD (CC BY-NC-SA 4.0) and BRIGHT / Maxar Open Data (CC BY-NC 4.0), so they may be used for research and
teaching only, not commercially; credit this repository and the datasets (see DATA_LICENSES.md), and share
adaptations under the same terms.

**Not for unsupervised field use.** On the 2023 Kahramanmaraş test half the zero-shot model calls 37.7% of
intact buildings destroyed; the fine-tuned model 6.7%, but finds only about half of the destroyed buildings.
Use the output to rank areas for human review, not to decide whether a building is safe.
