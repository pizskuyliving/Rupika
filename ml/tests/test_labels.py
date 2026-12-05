from rupika_ml.labels import parse_line, read_label_file


def test_bbox_kept():
    box, poly = parse_line("3 0.5 0.5 0.2 0.4")
    assert not poly and box.cls == 3
    assert (round(box.cx, 6), round(box.cy, 6), round(box.w, 6), round(box.h, 6)) == (0.5, 0.5, 0.2, 0.4)


def test_polygon_to_bbox():
    box, poly = parse_line("1 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6")
    assert poly
    assert round(box.cx, 6) == 0.3 and round(box.cy, 6) == 0.4
    assert round(box.w, 6) == 0.4 and round(box.h, 6) == 0.4


def test_clip_out_of_frame():
    box, _ = parse_line("0 0.95 0.5 0.2 0.2")  # keluar kanan
    assert round(box.cx + box.w / 2, 6) == 1.0


def test_invalid_lines():
    assert parse_line("0 0.5 0.5")[0] is None
    assert parse_line("0 0.1 0.1 0.2 0.2 0.3")[0] is None  # koordinat ganjil
    assert parse_line("0 0.5 0.5 0 0.3")[0] is None  # lebar nol
    assert parse_line("x 0.5 0.5 0.1 0.1")[0] is None


def test_read_file(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.2 0.2\n\n1 0.1 0.1 0.3 0.1 0.3 0.3\nrusak\n")
    res = read_label_file(p)
    assert len(res.boxes) == 2 and res.polygons_converted == 1 and res.invalid == 1
    assert read_label_file(tmp_path / "tidak-ada.txt").boxes == []
