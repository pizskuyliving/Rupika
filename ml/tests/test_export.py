"""Uji bagian ONNX (FP16, INT8 dengan head dikecualikan) pada model mainan bernama node ala YOLO."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxconverter_common")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from rupika_ml.export import export_fp16, export_int8, head_nodes, letterbox  # noqa: E402


def _toy_model(path):
    rng = np.random.default_rng(0)
    w0 = numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w0")
    w1 = numpy_helper.from_array(rng.standard_normal((4, 4, 3, 3)).astype(np.float32), "w1")
    w2 = numpy_helper.from_array(rng.standard_normal((11, 4, 1, 1)).astype(np.float32), "w2")
    nodes = [
        helper.make_node("Conv", ["images", "w0"], ["a"], name="/model.0/conv/Conv", pads=[1, 1, 1, 1], strides=[2, 2]),
        helper.make_node("Relu", ["a"], ["b"], name="/model.0/act/Relu"),
        helper.make_node("Conv", ["b", "w1"], ["c"], name="/model.1/conv/Conv", pads=[1, 1, 1, 1], strides=[2, 2]),
        helper.make_node("Conv", ["c", "w2"], ["d"], name="/model.23/cv2/Conv"),
        helper.make_node("Flatten", ["d"], ["output0"], name="/model.23/Flatten", axis=2),
    ]
    g = helper.make_graph(
        nodes, "toy",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, None)],
        [w0, w1, w2],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.metadata_props.add(key="names", value="{0: '1000'}")
    onnx.save(m, str(path))
    return m


def test_head_nodes_picks_last_block(tmp_path):
    m = _toy_model(tmp_path / "m.onnx")
    assert head_nodes(m) == ["/model.23/cv2/Conv", "/model.23/Flatten"]


def test_letterbox_shape(tmp_path):
    p = tmp_path / "x.jpg"
    Image.new("RGB", (200, 100), (255, 0, 0)).save(p)
    a = letterbox(p, 64)
    assert a.shape == (1, 3, 64, 64) and a.dtype == np.float32
    assert abs(a[0, 0, 0, 0] - 114 / 255) < 1e-6  # padding atas
    assert a[0, 0, 32, 32] > 0.95  # isi merah


def test_fp16_and_int8(tmp_path):
    fp32 = tmp_path / "toy_fp32.onnx"
    _toy_model(fp32)
    imgs = []
    for i in range(4):
        p = tmp_path / f"c{i}.jpg"
        Image.fromarray((np.random.default_rng(i).random((80, 80, 3)) * 255).astype(np.uint8)).save(p)
        imgs.append(p)

    export_fp16(fp32, tmp_path / "toy_fp16.onnx")
    n = export_int8(fp32, tmp_path, "toy", imgs, 64, naive=True)
    assert n == 2
    assert not (tmp_path / "toy_prep.onnx").exists()

    x = letterbox(imgs[0], 64)
    ref = ort.InferenceSession(str(fp32)).run(None, {"images": x})[0]
    for name in ("toy_fp16", "toy_int8", "toy_int8_naive"):
        m = onnx.load(str(tmp_path / f"{name}.onnx"))
        assert {p.key for p in m.metadata_props} == {"names"}
        out = ort.InferenceSession(str(tmp_path / f"{name}.onnx")).run(None, {"images": x})[0]
        assert out.shape == ref.shape and out.dtype == np.float32
        assert np.corrcoef(out.ravel(), ref.ravel())[0, 1] > 0.9

    q = onnx.load(str(tmp_path / "toy_int8.onnx"))
    # body terkuantisasi; bobot Conv head tetap float pada int8, terkuantisasi pada int8_naive
    def weight_is_quantized(model, node_name):
        node = [nd for nd in model.graph.node if nd.name == node_name][0]
        prod = {o: nd for nd in model.graph.node for o in nd.output}
        return node.input[1] in prod and prod[node.input[1]].op_type == "DequantizeLinear"

    assert weight_is_quantized(q, "/model.1/conv/Conv")
    assert not weight_is_quantized(q, "/model.23/cv2/Conv")
    naive = onnx.load(str(tmp_path / "toy_int8_naive.onnx"))
    assert weight_is_quantized(naive, "/model.23/cv2/Conv")


@pytest.mark.parametrize("method", ["minmax", "entropy", "percentile"])
def test_int8_tune_methods(tmp_path, method):
    from rupika_ml import int8_tune

    fp32 = tmp_path / "toy_fp32.onnx"
    _toy_model(fp32)
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for i in range(6):
        arr = (np.random.default_rng(i).random((80, 80, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / f"c{i}.jpg")
        (lbl_dir / f"c{i}.txt").write_text(f"{i % 3} 0.5 0.5 0.2 0.2\n")
    int8_tune.main(["--fp32", str(fp32), "--out", str(tmp_path / "out"), "--tag", method, "--method", method,
                    "--calib-dir", str(img_dir), "--calib-images", "6", "--stratified",
                    "--keep-float", "/model.1/", "--imgsz", "64"])
    dst = tmp_path / "out" / f"toy_int8_{method}.onnx"
    q = onnx.load(str(dst))
    # node /model.1/ dan head tetap float: bobot w1 dan w2 tidak dikuantisasi
    qinits = {i.name for i in q.graph.initializer}
    assert not any(n.startswith("w1_quantized") or n.startswith("w2_quantized") for n in qinits)
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"images": np.zeros((1, 3, 64, 64), np.float32)})[0]
    assert np.isfinite(out).all() and 11 in out.shape


def test_pick_calibration_stratified(tmp_path):
    from rupika_ml.int8_tune import pick_calibration

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for i in range(30):
        Image.new("RGB", (8, 8)).save(img_dir / f"x{i}.jpg")
        cls = 0 if i < 24 else 1  # kelas 0 jauh lebih banyak
        (lbl_dir / f"x{i}.txt").write_text(f"{cls} 0.5 0.5 0.2 0.2\n")
    chosen = pick_calibration(img_dir, 8, 0, stratified=True)
    n1 = sum(int(p.stem[1:]) >= 24 for p in chosen)
    assert len(chosen) == 8 and n1 == 4


def test_int8_sensitivity_ranks_blocks(tmp_path, monkeypatch):
    from rupika_ml import int8_sensitivity, int8_tune

    fp32 = tmp_path / "toy_fp32.onnx"
    _toy_model(fp32)
    img_dir = tmp_path / "images" / "val"
    lbl_dir = tmp_path / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for i in range(5):
        arr = (np.random.default_rng(i).random((80, 80, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / f"v{i}.jpg")
        (lbl_dir / f"v{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")
    int8_tune.main(["--fp32", str(fp32), "--out", str(tmp_path / "q"), "--tag", "mm", "--calib-dir", str(img_dir),
                    "--calib-images", "5", "--imgsz", "64"])
    out = tmp_path / "sens.json"
    from onnxruntime.quantization import qdq_loss_debug

    real = qdq_loss_debug.modify_model_output_intermediate_tensors
    sources = []

    def spy(src, dst, *a, **k):
        sources.append(Path(src))
        return real(src, dst, *a, **k)

    monkeypatch.setattr(qdq_loss_debug, "modify_model_output_intermediate_tensors", spy)
    int8_sensitivity.main(["--fp32", str(fp32), "--qdq", str(tmp_path / "q" / "toy_int8_mm.onnx"),
                           "--img-dir", str(img_dir), "--images", "3", "--imgsz", "64", "--out", str(out)])
    import json

    rows = json.loads(out.read_text())
    blocks = [r["block"] for r in rows]
    assert "/model.23/" not in blocks  # head float: tidak ada pasangan QDQ
    assert set(blocks) <= {"/model.0/", "/model.1/"} and blocks
    assert rows == sorted(rows, key=lambda r: r["qdq_sqnr_min"])
    # ORT menulis file *-inferred.onnx di samping model: jangan di folder input (hanya-baca di Kaggle)
    assert sources and all(p.parent not in (fp32.parent, tmp_path / "q") for p in sources)


def test_histogram_calibration_is_chunked(tmp_path, monkeypatch):
    """Entropy/percentile: ORT mengabaikan CalibMaxIntermediateOutputs, jadi kita potong sendiri."""
    from onnxruntime.quantization import calibrate

    from rupika_ml import int8_tune

    seen = []
    original = calibrate.HistogramCalibrater.collect_data

    def spy(self, reader):
        n = 0
        items = []
        while (x := reader.get_next()):
            items.append(x)
            n += 1
        seen.append(n)

        class R(calibrate.CalibrationDataReader):
            def __init__(self):
                self._it = iter(items)

            def get_next(self):
                return next(self._it, None)

        return original(self, R())

    monkeypatch.setattr(calibrate.HistogramCalibrater, "collect_data", spy)
    fp32 = tmp_path / "toy_fp32.onnx"
    _toy_model(fp32)
    img_dir = tmp_path / "images" / "train"
    img_dir.mkdir(parents=True)
    for i in range(5):
        arr = (np.random.default_rng(i).random((80, 80, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / f"c{i}.jpg")
    int8_tune.main(["--fp32", str(fp32), "--out", str(tmp_path / "out"), "--tag", "p", "--method", "percentile",
                    "--calib-dir", str(img_dir), "--calib-images", "5", "--chunk", "2", "--imgsz", "64"])
    assert seen == [2, 2, 1]
    assert calibrate.HistogramCalibrater.collect_data is spy  # dipulihkan setelah kuantisasi
    assert (tmp_path / "out" / "toy_int8_p.onnx").exists()
