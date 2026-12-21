"""Download the trained ONNX models from the GitHub release into models/ and check their SHA-256.

    python scripts/download_models.py              # all three models
    python scripts/download_models.py d3_turkey_k200_full.onnx

The models are derived from non-commercial data (xBD is CC BY-NC-SA 4.0, Maxar CC BY-NC 4.0), so they are
released under CC BY-NC-SA 4.0 for research and teaching only; see DATA_LICENSES.md and MODEL_CARD.md.
A file that is already present with the right checksum is not downloaded again; a download whose checksum
does not match is deleted and reported.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "Mehmetalpertugtekin/quake-damage-tr"
TAG = "models-v1"
URL = f"https://github.com/{REPO}/releases/download/{TAG}/"
MODELS = {
    "d1_xbd_zero_shot.onnx": "b6209e2285149d03ed7cd586b7730dde8027c77be3ab8ac016fd7149ffa39b3f",
    "d3_turkey_k200_full.onnx": "93ac7d4e8008b0ed8aae4213c70edaceb272379a018cb18fa0d0d0eb13008378",
    "d4_minor_intact.onnx": "47a90bda6e436669ca2101b422f6595807f3fbfac58eda99a425f7c376a7a25c",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, folder, url=URL):
    """Downloads one model into folder unless it is already there; returns its path."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name}; choose from {', '.join(MODELS)}")
    dest = Path(folder) / name
    if dest.exists() and sha256(dest) == MODELS[name]:
        print(f"{name}: already present")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"{name}: downloading from {url}{name}")
    with urllib.request.urlopen(url + name) as r, open(part, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if sha256(part) != MODELS[name]:
        part.unlink()
        raise RuntimeError(f"{name}: checksum mismatch, download deleted")
    part.replace(dest)
    return dest


def main():
    folder = Path(__file__).resolve().parents[1] / "models"
    for name in sys.argv[1:] or MODELS:
        fetch(name, folder)
    print(f"models in {folder}")


if __name__ == "__main__":
    main()
