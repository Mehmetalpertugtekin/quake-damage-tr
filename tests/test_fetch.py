import importlib.util
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fetch_bright_turkey", Path(__file__).parents[1] / "scripts" / "fetch_bright_turkey.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def test_event_prefix():
    assert fetch.event_prefix("turkey-earthquake_00000012_pre_disaster.tif") == "turkey-earthquake"


def test_select_members_filters_event_and_type(tmp_path):
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for name in ["pre-event/", "pre-event/turkey-earthquake_00000001_pre_disaster.tif",
                     "pre-event/turkey-earthquake_00000000_pre_disaster.tif",
                     "pre-event/noto-earthquake_00000000_pre_disaster.tif",
                     "pre-event/turkey-earthquake_readme.txt"]:
            z.writestr(name, b"x")
    with zipfile.ZipFile(zpath) as z:
        chosen = fetch.select_members(z.infolist(), "turkey-earthquake")
        assert [Path(i.filename).name for i in chosen] == [
            "turkey-earthquake_00000000_pre_disaster.tif",
            "turkey-earthquake_00000001_pre_disaster.tif"]
        assert len(fetch.select_members(z.infolist(), "turkey-earthquake", limit=1)) == 1
