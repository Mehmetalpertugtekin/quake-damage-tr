"""The model download checks every file against its checksum and lists the same models as the model card."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("download_models", ROOT / "scripts" / "download_models.py")
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)


def test_model_card_lists_the_released_models():
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `([\w.]+\.onnx)` \|", card, flags=re.M))
    assert listed == set(dm.MODELS)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in dm.MODELS.values())
    assert dm.TAG in card


def serve(tmp_path, body):
    src = tmp_path / "release"
    src.mkdir()
    (src / "d1_xbd_zero_shot.onnx").write_bytes(body)
    return src.as_uri() + "/"


def test_wrong_checksum_is_rejected_and_deleted(tmp_path):
    url = serve(tmp_path, b"not the model")
    with pytest.raises(RuntimeError, match="checksum"):
        dm.fetch("d1_xbd_zero_shot.onnx", tmp_path / "models", url=url)
    assert not any((tmp_path / "models").iterdir())


def test_matching_file_is_kept(tmp_path, monkeypatch):
    url = serve(tmp_path, b"stand-in model")
    monkeypatch.setitem(dm.MODELS, "d1_xbd_zero_shot.onnx", dm.sha256(tmp_path / "release" / "d1_xbd_zero_shot.onnx"))
    path = dm.fetch("d1_xbd_zero_shot.onnx", tmp_path / "models", url=url)
    assert path.read_bytes() == b"stand-in model"
    assert dm.fetch("d1_xbd_zero_shot.onnx", tmp_path / "models", url="file:///nowhere/") == path


def test_unknown_model_name():
    with pytest.raises(ValueError):
        dm.fetch("../best.pt", "models")
