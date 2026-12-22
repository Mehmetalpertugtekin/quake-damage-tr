import pickle

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
import qdlib  # noqa: E402


class Evil:
    def __reduce__(self):
        return (print, ("this must not run",))


def test_plain_state_dict_loads(tmp_path):
    p = tmp_path / "a.pt"; torch.save({"w": torch.zeros(2)}, p)
    assert qdlib.load_checkpoint(p, "cpu")["w"].shape == (2,)


def test_pickled_object_is_refused_unless_the_user_trusts_it(tmp_path, monkeypatch):
    p = tmp_path / "b.pt"; torch.save({"x": Evil()}, p)
    monkeypatch.delenv("QD_TRUST_CHECKPOINTS", raising=False)
    with pytest.raises(RuntimeError):
        qdlib.load_checkpoint(p, "cpu")
