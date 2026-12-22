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


def test_last_pt_of_train_d1_survives_a_round_trip_with_the_restricted_loader(tmp_path):
    """The resume file holds model, optimizer, scheduler, scaler, epoch and best. `best` must be a plain float."""
    import numpy as np
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    opt.step(); sched.step()
    best = np.float64(0.42)                                    # pixel_scores gives numpy floats
    p = tmp_path / "last.pt"
    qdlib.save_atomic(dict(model=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=3, best=float(best)), p)
    ck = qdlib.load_checkpoint(p, "cpu")
    assert ck["epoch"] == 3 and ck["best"] == 0.42 and not list(tmp_path.glob("*.tmp"))
    m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
