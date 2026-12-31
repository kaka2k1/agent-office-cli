"""Diagrams of model architectures: the library, the readers of model files, the chat's decision and the CLI/MCP tool."""
from __future__ import annotations

import json
import random
import struct
import xml.etree.ElementTree as ET

import pytest

from orchestrator import arch_library, arch_read, arch_tool, archdraw
from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool, relevant_tool_names


# ---------------------------------------------------------------- a small ONNX file, written by hand
def _v(n: int) -> bytes:
    out = b""
    while True:
        out += bytes([(n & 127) | (128 if n > 127 else 0)])
        n >>= 7
        if not n:
            return out


def _f(no: int, value) -> bytes:
    if isinstance(value, int):
        return _v(no << 3) + _v(value)
    value = value.encode() if isinstance(value, str) else value
    return _v(no << 3 | 2) + _v(len(value)) + value


def _info(name: str, *dims) -> bytes:
    shape = b"".join(_f(1, _f(1, d) if isinstance(d, int) else _f(2, d)) for d in dims)
    return _f(1, name) + _f(2, _f(1, _f(1, 1) + _f(2, shape)))


def _op(op: str, ins: list[str], outs: list[str], name: str = "", **attrs) -> bytes:
    return b"".join(_f(1, i) for i in ins) + b"".join(_f(2, o) for o in outs) + _f(3, name) + _f(4, op) + b"".join(_f(5, _f(1, k) + b"".join(_f(8, x) for x in v)) for k, v in attrs.items())


def _model() -> bytes:
    weight = b"".join(_f(1, d) for d in (16, 3, 3, 3)) + _f(8, "w") + _f(9, struct.pack("<4f", 1, 2, 3, 4))
    graph = b"".join(_f(1, n) for n in (
        _op("Conv", ["x", "w"], ["a"], "/c1/Conv", kernel_shape=[3, 3], strides=[2, 2]), _op("BatchNormalization", ["a"], ["b"]), _op("Relu", ["b"], ["c"]),
        _op("Conv", ["c", "w"], ["d"], "/c2/Conv", kernel_shape=[1, 1]), _op("Add", ["c", "d"], ["e"]), _op("GlobalAveragePool", ["e"], ["y"])))
    return _f(1, 8) + _f(7, graph + _f(2, "torch_jit") + _f(5, weight) + _f(11, _info("x", "batch", 3, 32, 32)) + _f(12, _info("y", "batch", 16)) + _f(13, _info("c", "batch", 16, 16, 16)))


def _draw(spec: dict) -> dict:
    spec = archdraw.clean(spec)
    done = archdraw.layout(spec)
    assert len(done["paths"]) == len(done["edges"]), spec["title"]          # every arrow found its way
    boxes = [(n["x"], n["y"], n["w"], n["h"]) for n in done["nodes"]]
    for i, (x, y, w, h) in enumerate(boxes):
        assert x >= 0 and y >= 0 and x + w <= done["w"] and y + h <= done["h"]
        assert not any(x < X + W and X < x + w and y < Y + H and Y < y + h for X, Y, W, H in boxes[i + 1:]), spec["title"]
    return spec


@pytest.mark.parametrize("name", ["yolo", "yolov1", "yolov3", "yolov5s", "yolov8x", "yolo11n", "resnet18", "resnet152", "vgg16", "lenet", "alexnet", "mobilenetv2", "efficientnet", "densenet",
                                  "inception", "unet", "mask r-cnn", "faster r-cnn", "detr", "transformer", "bert", "gpt-2", "llama", "vit", "swin", "clip", "stable diffusion", "vae",
                                  "autoencoder", "gan", "lstm", "seq2seq", "cnn", "yolov9", "yolov10x", "yolo12m", "whisper large", "t5", "mamba", "convnext", "qwen3", "mistral", "mixtral"])
def test_every_known_model_is_drawn_with_all_its_arrows(name):
    hit = arch_library.find(f"vẽ kiến trúc {name} cho tôi")
    assert hit and hit[1], name
    spec = _draw(hit[1])
    assert ET.fromstring(archdraw.svg(spec)).tag.endswith("svg")


def test_the_sizes_of_yolo_are_those_of_the_real_network():
    rows = [(n["name"], n["out"]) for n in arch_library.yolo("8", "n")["nodes"]]
    assert ("SPPF", "20×20×256") in rows and rows[1][1] == "320×320×16"
    assert arch_library.yolo("8", "x")["nodes"][1]["out"] == "320×320×80"
    assert arch_library.find("vẽ yolov13")[1] is None and arch_library.find("vẽ yolov8b")[1] is None                        # not on file: said so, never drawn as another version


def test_png_is_a_picture_and_hostile_text_stays_text():
    spec = archdraw.clean({"title": "<script>alert(1)</script>", "nodes": [{"id": "a", "kind": "zzz", "name": "\"><img src=x onerror=1>" * 9}, {"id": "b", "kind": "conv", "name": "B&B"}], "edges": [["a", "b"], ["b", "a"], ["a", "zz"], ["a", "a"]]})
    svg = archdraw.svg(spec)
    assert "<script" not in svg and "<img" not in svg and ET.fromstring(svg) is not None
    assert archdraw.png(spec).startswith(b"\x89PNG")
    for bad in ({}, {"nodes": "x"}, {"nodes": [{"id": "a"}, {"id": "a"}]}, {"nodes": [{"id": str(i), "name": "x"} for i in range(500)]}):
        with pytest.raises(archdraw.ArchError):
            archdraw.clean(bad)


def test_onnx_is_read_without_the_onnx_package():
    d = _draw(arch_read.onnx(_model(), "mang"))
    assert d["title"] == "mang" and [n["name"] for n in d["nodes"]] == ["x", "Conv", "Conv", "Add", "GlobalAveragePool", "y"]
    first = d["nodes"][1]
    assert "3×3" in first["sub"] and "16" in first["sub"] and "bước 2" in first["sub"] and "BN" in first["sub"] and "ReLU" in first["sub"] and first["out"] == "batch×16×16×16"
    ids = {n["id"]: n["name"] + str(i) for i, n in enumerate(d["nodes"])}
    assert len([e for e in d["edges"] if ids[e[1]] == "Add3"]) == 2          # the shortcut is there


def test_damaged_onnx_files_are_refused_and_never_crash():
    good, rnd = _model(), random.Random(7)
    for _ in range(1500):
        data = bytearray(good[:rnd.randrange(len(good) + 1)] if rnd.random() < .3 else good)
        for _ in range(rnd.randrange(6)):
            if data:
                data[rnd.randrange(len(data))] = rnd.randrange(256)
        try:
            archdraw.clean(arch_read.onnx(bytes(data)))
        except archdraw.ArchError:
            pass


PRINTED = """Net(
  (stem): Sequential(
    (0): Conv2d(3, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
    (1): ReLU()
  )
  (layers): ModuleList(
    (0-3): 4 x Block(
      (attn): MultiheadAttention(
        (out_proj): NonDynamicallyQuantizableLinear(in_features=32, out_features=32, bias=True)
      )
      (fc): Linear(in_features=32, out_features=64, bias=True)
    )
  )
  (head): Linear(in_features=32, out_features=10, bias=True)
)"""


def test_configs_and_printed_models_are_recognised():
    d = _draw(arch_read.read_text("mô hình của tôi:\n\n" + PRINTED))
    names = [n["name"] for n in d["nodes"]]
    assert names == ["Conv2d", "ReLU", "Block ×4", "Linear"] and "32 → 10" in d["nodes"][-1]["sub"]
    llm = _draw(arch_read.read_text(json.dumps({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "hidden_size": 2048, "num_hidden_layers": 48, "num_attention_heads": 32, "num_key_value_heads": 4,
                                                "num_experts": 128, "num_experts_per_tok": 8, "vocab_size": 151936, "rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1e6})))
    said = json.dumps(llm, ensure_ascii=False)
    assert all(x in said for x in ("Qwen3MoeForCausalLM", "×48", "32 đầu", "4 đầu K/V", "128 chuyên gia, chọn 8", "151.936", "RoPE", "RMSNorm"))
    yaml_text = "nc: 3\nscales:\n  n: [0.33, 0.25, 1024]\nbackbone:\n  - [-1, 1, Conv, [64, 3, 2]]\n  - [-1, 3, C2f, [128, True]]\nhead:\n  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]\n  - [[-1, 0], 1, Concat, [1]]\n  - [[3], 1, Detect, [nc]]\n"
    assert "Concat" in [n["name"] for n in _draw(arch_read.read_text(yaml_text, "cua-toi"))["nodes"]]
    keras = {"class_name": "Sequential", "config": {"name": "s", "layers": [{"class_name": "InputLayer", "config": {"batch_input_shape": [None, 8]}}, {"class_name": "Dense", "config": {"units": 4, "activation": "relu"}}]}}
    assert len(_draw(arch_read.read_text(json.dumps(keras)))["edges"]) == 1
    for other in ("xin chào", "print(a)\n(b): c(", '{"a": 1, "layers": [1, 2]}', '{"hidden_size": "x"}', "[" * 5000, "{" * 5000):
        assert arch_read.read_text(other) is None


def test_the_tool_writes_new_files_inside_the_repo_only(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    st = ToolSessionState(repo=repo)
    a, b = (dispatch_cli_tool(st, "draw_architecture", {"model": "resnet50"}) for _ in range(2))
    assert a["ok"] and b["ok"] and a["files"] != b["files"] and all((repo / f).stat().st_size > 1000 for f in a["files"] + b["files"])
    (repo / "m.onnx").write_bytes(_model())
    out = dispatch_cli_tool(st, "draw_architecture", {"file": "m.onnx", "out": "docs/net.png"})
    assert out["ok"] and out["files"] == ["docs/net.png", "docs/net.svg"]
    mine = dispatch_cli_tool(st, "draw_architecture", {"diagram": json.dumps({"title": "T", "nodes": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}], "edges": [["a", "b"]]})})
    assert mine["ok"] and mine["arrows"] == 1
    before = sorted(p.name for p in tmp_path.rglob("*"))
    (tmp_path / "secret.json").write_text('{"hidden_size": 8, "num_hidden_layers": 2}')
    for bad in ({}, {"model": "yolo", "file": "m.onnx"}, {"file": "../secret.json"}, {"model": "yolo", "out": "../x.png"}, {"model": "không có"}, {"file": "nope.onnx"}, {"model": "yolo", "out": ".git/hooks/x"}):
        try:
            got = dispatch_cli_tool(st, "draw_architecture", bad)
        except ValueError:
            continue
        assert not got["ok"], bad
    st.plan_mode = True
    assert dispatch_cli_tool(st, "draw_architecture", {"model": "yolo"})["blocked"]
    assert sorted(p.name for p in tmp_path.rglob("*")) == sorted(before + ["secret.json"])


def test_weights_are_never_opened(tmp_path, capsys):
    (tmp_path / "a.pt").write_bytes(b"x")
    assert arch_tool.command(["--file", "a.pt"], tmp_path) == 1 and "mã chạy được" in capsys.readouterr().out
    assert arch_tool.command(["lenet", "--out", "so do.png"], tmp_path) == 0 and (tmp_path / "so do.svg").is_file()
    assert arch_tool.command([], tmp_path) == 2 and arch_tool.command(["--list"], tmp_path) == 0 and arch_tool.command(["--zzz"], tmp_path) == 2


def test_the_schema_is_sent_only_when_a_model_is_to_be_drawn(tmp_path):
    assert "draw_architecture" in relevant_tool_names(tmp_path, "vẽ kiến trúc mô hình trong model.py")
    for t in ("sửa lỗi trong app.py", "vẽ biểu đồ doanh thu", "train the model again"):
        assert "draw_architecture" not in relevant_tool_names(tmp_path, t), t


def test_the_mcp_server_offers_only_the_drawing(tmp_path):
    import io
    from orchestrator import cli_mcp_server as srv
    ask = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
           {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "draw_architecture", "arguments": {"model": "lenet"}}},
           {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "bash", "arguments": {"command": "id"}}}]
    out = io.StringIO()
    assert srv.serve(tmp_path, stdin=io.StringIO("\n".join(map(json.dumps, ask))), stdout=out) == 0
    got = {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}
    assert [x["name"] for x in got[2]["result"]["tools"]] == ["draw_architecture"] and got[3]["result"]["isError"] is False and "error" in got[4]
    assert len(list(tmp_path.glob("*.png"))) == 1 and srv.main(["--tools", "bash"]) == 2
