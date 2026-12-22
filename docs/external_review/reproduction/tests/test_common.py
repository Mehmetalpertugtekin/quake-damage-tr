import common


def write(p, text):
    p.write_text(text, encoding="utf-8")


def test_partial_rows_of_an_unfinished_tile_are_dropped(tmp_path):
    p = tmp_path / "pairs.csv"
    write(p, "tile,model,v\nt1,a,1\nt1,b,2\nt2,a,3\n")
    assert common.keep_rows_of_tiles(p, {"t1"}) == 1
    assert p.read_text().splitlines() == ["tile,model,v", "t1,a,1", "t1,b,2"]


def test_nothing_is_lost_when_all_tiles_are_done_or_the_file_is_missing(tmp_path):
    p = tmp_path / "pairs.csv"
    assert common.keep_rows_of_tiles(p, set()) == 0 and not p.exists()
    write(p, "tile,v\nt1,1\n")
    assert common.keep_rows_of_tiles(p, {"t1"}) == 0 and p.read_text() == "tile,v\nt1,1\n"


def test_no_tile_is_done_keeps_the_header_so_that_the_file_stays_valid(tmp_path):
    p = tmp_path / "pairs.csv"
    write(p, "tile,v\nt1,1\n")
    assert common.keep_rows_of_tiles(p, set()) == 1 and p.read_text() == "tile,v\n"


def test_write_csv_leaves_no_temporary_file(tmp_path):
    p = tmp_path / "a" / "x.csv"
    common.write_csv(p, [dict(a=1, b=2)])
    assert p.read_text().splitlines() == ["a,b", "1,2"] and [f.name for f in p.parent.iterdir()] == ["x.csv"]
