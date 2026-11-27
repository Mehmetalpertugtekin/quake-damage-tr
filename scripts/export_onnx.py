"""Export a trained Siamese U-Net checkpoint to ONNX for the CPU demo (onnxruntime, no PyTorch needed).

Usage:
    python scripts/export_onnx.py models/d1_best.pt models/d1_xbd_zero_shot.onnx
    python scripts/export_onnx.py models/model_k200_full_s0.pt models/d3_turkey_k200_full.onnx

The ONNX graph takes two normalised float32 tensors `pre` and `post` of shape (1, 3, H, W)
(H and W multiples of 32) and returns `logits` (1, 4, H, W). After export the script runs both
PyTorch and onnxruntime on the same random input and reports the largest difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quakedmg.model import SiameseUNet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=512, help="trace size; H and W stay dynamic")
    a = ap.parse_args()

    model = SiameseUNet().eval()
    state = torch.load(a.checkpoint, map_location="cpu")
    model.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    x = torch.randn(1, 3, a.size, a.size), torch.randn(1, 3, a.size, a.size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, x, a.out, input_names=["pre", "post"], output_names=["logits"], opset_version=17,
                      dynamic_axes={n: {2: "H", 3: "W"} for n in ("pre", "post", "logits")}, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    x2 = torch.randn(1, 3, 1024, 1024), torch.randn(1, 3, 1024, 1024)          # check at another size
    with torch.no_grad():
        ref = model(*x2).numpy()
    got = sess.run(None, {"pre": x2[0].numpy(), "post": x2[1].numpy()})[0]
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.0f} MB) | max |torch - onnx| = {np.abs(ref - got).max():.2e}"
          f" | same argmax on {np.mean(ref.argmax(1) == got.argmax(1)):.4%} of pixels")


if __name__ == "__main__":
    main()
