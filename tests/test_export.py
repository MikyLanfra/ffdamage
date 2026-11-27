import json

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from ffdamage.checkpoint import save_full  # noqa: E402
from ffdamage.decode import decode_points  # noqa: E402
from ffdamage.export import export_onnx, main  # noqa: E402
from ffdamage.lora import merge_lora  # noqa: E402
from ffdamage.model import build_model, tiny_backbone_dir  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    p = tiny_backbone_dir(tmp_path_factory.mktemp("bb"))
    torch.manual_seed(1)
    m = build_model({"out": 32, "lora_rank": 4, "topk": 40}, p)
    for n, q in m.named_parameters():
        if "lora_B" in n:
            q.data.normal_(0, 0.05)
    return m.eval()


@pytest.fixture(scope="module")
def onnx_path(tiny, tmp_path_factory):
    return export_onnx(tiny, str(tmp_path_factory.mktemp("o") / "m.onnx"), tile=64)


def _run(path, x):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return s.run(None, {"image": x.numpy()})


def test_io_names_and_dynamic_axes(onnx_path):
    g = onnx.load(onnx_path).graph
    assert [i.name for i in g.input] == ["image"] and [o.name for o in g.output] == ["heat", "offset", "damage"]
    dims = lambda v: [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
    assert [bool(isinstance(d, str)) for d in dims(g.input[0])] == [True, False, True, True]


@pytest.mark.parametrize("shape", [(1, 64, 64), (2, 96, 160), (1, 32, 128)])
def test_parity_with_torch(tiny, onnx_path, shape):
    x = torch.rand(shape[0], 3, shape[1], shape[2])
    out = _run(onnx_path, x)
    with torch.no_grad():
        ref = tiny.raw(x)
    for a, b in zip(out, ref):
        assert a.shape == tuple(b.shape)
        assert np.abs(a - b.numpy()).max() < 1e-4


def test_lora_merged_not_in_graph_and_input_untouched(tiny, onnx_path):
    names = {i.name for i in onnx.load(onnx_path).graph.initializer}
    assert not any("lora_" in n for n in names)
    assert any("lora_A" in n for n in tiny.state_dict())  # original model not merged in place


def test_end_to_end_decode_parity(tiny, onnx_path):
    x = torch.rand(1, 3, 96, 128)
    h, o, d = _run(onnx_path, x)
    with torch.no_grad():
        ref = tiny(list(x))[0]
    out = decode_points(h[0], o[0], d[0], topk=40, size_hw=(96, 128))
    pos = ref["score"].numpy() > 0
    oa, orr = np.argsort(-out["score"], kind="stable"), np.argsort(-ref["score"].numpy(), kind="stable")
    np.testing.assert_allclose(out["score"][oa], ref["score"].numpy()[orr], atol=1e-4)
    for k in ("px", "py", "p_damaged"):
        np.testing.assert_allclose(out[k][oa][pos[orr]], ref[k].numpy()[orr][pos[orr]], atol=1e-2 if k != "p_damaged" else 1e-4)


def test_cli(tiny, tmp_path):
    m = merge_lora(__import__("copy").deepcopy(tiny))
    save_full(m, str(tmp_path / "full.pt"), {"gsd_m": 0.5, "score_threshold": 0.2, "source_run": "t"})
    main(["--checkpoint", str(tmp_path / "full.pt"), "--out", str(tmp_path / "model.onnx"), "--tile", "64", "--fp32"])
    meta = json.load(open(tmp_path / "meta.json"))
    assert meta["gsd_m"] == 0.5 and meta["stride"] == 8 and len(meta["mean"]) == 3
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        ref = tiny.raw(x)
    for a, b in zip(_run(str(tmp_path / "model.onnx"), x), ref):
        assert np.abs(a - b.numpy()).max() < 1e-4
    # default = int8mm: smaller file, same outputs/shapes, loose tolerance (quantized weights)
    main(["--checkpoint", str(tmp_path / "full.pt"), "--out", str(tmp_path / "q.onnx"), "--tile", "64"])
    assert json.load(open(tmp_path / "meta.json"))["onnx_precision"] == "int8mm"
    assert not (tmp_path / "q.onnx.fp32.onnx").exists()
    for a, b in zip(_run(str(tmp_path / "q.onnx"), x), ref):
        assert a.shape == tuple(b.shape) and np.abs(a - b.numpy()).max() < 0.1
