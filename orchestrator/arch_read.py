"""Read the architecture out of a model file or text the person gives: nothing in it is ever run or unpickled.

Known: ONNX, Hugging Face config.json, Ultralytics YAML, Keras model JSON, the text of print(model) in PyTorch, or a diagram in the form of archdraw.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from .arch_library import B, _num, block_model, from_yaml_model, kind_of
from .archdraw import ArchError

BLOCKS = 46          # about what stays readable
SUFFIXES = (".onnx", ".json", ".yaml", ".yml", ".txt", ".md", ".log")
_REFUSED = {".pt": "PyTorch", ".pth": "PyTorch", ".ckpt": "PyTorch", ".bin": "PyTorch", ".pkl": "pickle", ".h5": "Keras", ".keras": "Keras", ".safetensors": "safetensors", ".pb": "TensorFlow", ".gguf": "GGUF"}


def read_file(path: Path) -> dict:
    """The diagram of a local file; ArchError says what to give instead."""
    ext = path.suffix.lower()
    if ext in _REFUSED:
        raise ArchError(f"Tệp {ext} ({_REFUSED[ext]}) chỉ chứa trọng số hoặc có thể chứa mã chạy được, nên không mở. Hãy dùng ONNX, config.json, model.to_json() hoặc lưu kết quả print(model) ra tệp .txt.")
    if not path.is_file():
        raise ArchError(f"Không thấy tệp {path.name}.")
    if ext == ".onnx":
        import mmap
        with path.open("rb") as f:
            if not path.stat().st_size:
                raise ArchError("Tệp rỗng.")
            return onnx(memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)), path.stem)     # weights are skipped, not read
    if path.stat().st_size > 8_000_000:
        raise ArchError("Tệp chữ quá lớn (tối đa 8 MB).")
    got = read_text(path.read_text(encoding="utf-8", errors="replace"), path.stem)
    if got is None:
        raise ArchError("Chưa nhận ra kiến trúc trong tệp. Dùng được: ONNX, config.json của Hugging Face, YAML của YOLO, JSON của Keras, kết quả print(model) của PyTorch.")
    return got


def read_text(text: str, name: str = "") -> dict | None:
    """The diagram written in a text, or None when the text is something else."""
    t = text.strip()
    if m := re.search(r"```[\w-]*\n(.+?)```", t, re.S):
        got = read_text(m[1], name)
        if got:
            return got
    start = t.find("{")
    if start >= 0:
        try:
            d, _ = json.JSONDecoder().raw_decode(t[start:])
        except (ValueError, RecursionError):
            d = None
        if isinstance(d, dict):
            if isinstance(d.get("nodes"), list) and d["nodes"]:
                return d
            got = keras(d, name) or hf_config(d, name)
            if got:
                return got
    if re.search(r"(?m)^\s*backbone\s*:", t) and re.search(r"(?m)^\s*head\s*:", t):
        try:
            import yaml
            cfg = yaml.safe_load(t[re.search(r"(?m)^\s*(?:nc|scales|backbone|depth_multiple|#)[^\n]*", t).start():])
        except Exception:  # noqa: BLE001 - not YAML after all, or no reader for it
            cfg = None
        if isinstance(cfg, dict):
            scale = (re.search(r"(?i)yolo\w*?\d+([nsmlx])\b", name) or [None, ""])[1]
            return from_yaml_model(cfg, name or "Mô hình", scale, note="Vẽ từ tệp cấu hình; kích thước tính cho ảnh 640×640.")
    return torch_print(t, name)


# ------------------------------------------------------------ Hugging Face
def _first(d: dict, *keys: str) -> Any:
    return next((d[k] for k in keys if isinstance(d.get(k), (int, float, str)) and not isinstance(d.get(k), bool)), None)


def hf_config(d: dict, name: str = "") -> dict | None:
    kind = str(d.get("model_type") or "")
    inner = d.get("text_config") or d.get("llm_config")
    if isinstance(inner, dict) and not _first(d, "hidden_size", "d_model", "n_embd"):
        d = {**inner, "architectures": d.get("architectures"), "_vision": isinstance(d.get("vision_config"), dict)}
    width = _first(d, "hidden_size", "d_model", "n_embd", "dim")
    layers = _first(d, "num_hidden_layers", "n_layer", "num_layers", "n_layers", "encoder_layers", "depth")
    if not isinstance(width, int) or not isinstance(layers, int) or not 0 < layers < 10_000 or not 0 < width < 10**7:
        return None
    arch = d.get("architectures")
    title = str(arch[0]) if isinstance(arch, list) and arch else name if name and name != "config" else kind or "Mô hình Transformer"
    heads, kv = _first(d, "num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"), _first(d, "num_key_value_heads", "multi_query_group_num")
    ffn = _first(d, "intermediate_size", "n_inner", "d_ff", "ffn_dim", "encoder_ffn_dim", "hidden_dim") or width * 4
    act = str(_first(d, "hidden_act", "activation_function", "hidden_activation", "feed_forward_proj") or "gelu")
    rms = "rms_norm_eps" in d or kind in ("t5", "mt5")
    act = "SwiGLU" if act in ("silu", "swish") and rms else {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU", "gelu_new": "GELU", "quick_gelu": "QuickGELU"}.get(act.lower(), act)
    vocab, longest = _first(d, "vocab_size"), _first(d, "max_position_embeddings", "n_positions", "n_ctx")
    experts, top = _first(d, "num_local_experts", "num_experts", "n_routed_experts"), _first(d, "num_experts_per_tok", "num_selects")
    moe = f"{experts} chuyên gia" + (f", chọn {top}" if top else "") if isinstance(experts, int) and experts > 1 else ""
    norm = "RMSNorm" if rms else "LayerNorm"
    note = "Vẽ từ config.json." + (f" Cửa sổ ngữ cảnh {_num(longest)} token." if isinstance(longest, int) else "") + (" Phần xử lý ảnh không vẽ ở đây." if d.get("_vision") else "")
    if isinstance(d.get("patch_size"), int) and isinstance(d.get("image_size"), int) and not vocab:
        p, s = d["patch_size"], d["image_size"]
        n = (s // max(1, p)) ** 2
        labels = d.get("id2label")
        return block_model(title, start=[("input", "Ảnh đầu vào", "", f"{s}×{s}×{d.get('num_channels', 3)}"), ("conv", f"Cắt mảnh {p}×{p}", f"Conv {p}×{p}, bước {p}", f"{n}×{width}"), ("embed", "Thêm vị trí", "", f"{n + 1}×{width}")],
                           layers=layers, width=width, heads=heads, ffn=ffn, act=act, norm=norm, seq=str(n + 1), end=[("output", "Head", "", f"{len(labels)} lớp" if isinstance(labels, dict) and labels else "")], note="Vẽ từ config.json.")
    if d.get("is_encoder_decoder"):
        b = B(title, note)
        dec = _first(d, "num_decoder_layers", "decoder_layers") or layers
        x = None
        for col, (side, n) in enumerate((("Encoder", layers), ("Decoder", dec))):
            b("input", "Chuỗi nguồn" if not col else "Chuỗi đích (dịch phải 1)", "token", "n" if not col else "m", (col, 0), "", None)
            b("embed", "Embedding", f"từ vựng {_num(vocab)}" if vocab else "", f"{'nm'[col]}×{_num(width)}", (col, 1))
            g = f"{side} ×{n}"
            b("attn", "Self-Attention" + (", che tương lai" if col else ""), f"{heads} đầu" if heads else "", "", (col, 2), g)
            if col:
                b("attn", "Cross-Attention", "K, V từ encoder", "", (1, 4), g, [b.last, x])
            y = b("fc", "MLP", f"{_num(width)} → {_num(ffn)} → {_num(width)}, {act}", f"{'nm'[col]}×{_num(width)}", (col, 5 if col else 3), g)
            x = x or y
        b("output", "LM head", "", f"m×{_num(vocab)}" if vocab else "", (1, 6))
        return b.d
    two_way = bool(re.search(r"bert|electra|deberta|esm|mpnet", kind + title.lower())) and not d.get("is_decoder")
    return block_model(title, start=[("input", "Token", "", "n"), ("embed", "Embedding", f"từ vựng {_num(vocab)}" if vocab else "", f"n×{_num(width)}")], layers=layers, width=width, heads=heads, kv=kv, ffn=ffn, act=act,
                       norm=norm, pre=not two_way, mask=not two_way, moe=moe, pos="RoPE" if "rope_theta" in d or "rope_scaling" in d or "rope_parameters" in d else "",
                       end=[("output", "Đầu ra theo tác vụ" if two_way else "LM head", "", "" if two_way or not vocab else f"n×{_num(vocab)}")], note=note)


# ------------------------------------------------------------ Keras
def keras(d: dict, name: str = "") -> dict | None:
    c = d.get("config") if isinstance(d.get("config"), dict) else d
    layers = c.get("layers") if isinstance(c, dict) else None
    if not isinstance(layers, list) or not layers or not all(isinstance(x, dict) and x.get("class_name") for x in layers):
        return None
    names = {str((x.get("config") or {}).get("name") or x.get("name") or i): i for i, x in enumerate(layers)}

    def sources(v: Any) -> Iterator[str]:
        if isinstance(v, dict):
            h = v.get("keras_history")
            if isinstance(h, list) and h:
                yield str(h[0])
            for x in v.values():
                yield from sources(x)
        elif isinstance(v, list):
            if len(v) >= 3 and isinstance(v[0], str) and isinstance(v[1], int):
                yield v[0]
            else:
                for x in v:
                    yield from sources(x)
    nodes, edges = [], []
    linked = any(x.get("inbound_nodes") for x in layers)
    for i, (nid, x) in enumerate(zip(names, layers)):
        k, cls = x.get("config") or {}, str(x["class_name"])
        size = k.get("batch_input_shape") or k.get("batch_shape")
        sub = [f"{k[a]}" for a in ("filters", "units", "output_dim", "rate") if isinstance(k.get(a), (int, float))]
        if isinstance(k.get("kernel_size") or k.get("pool_size"), (list, tuple)):
            sub.append("×".join(map(str, k.get("kernel_size") or k.get("pool_size"))))
        if isinstance(k.get("strides"), (list, tuple)) and any(s != 1 for s in k["strides"]):
            sub.append(f"bước {k['strides'][0]}")
        if isinstance(k.get("activation"), str) and k["activation"] != "linear":
            sub.append(k["activation"])
        kind = "input" if cls == "InputLayer" else "fc" if cls in ("Dense", "Flatten") else "norm" if "Normalization" in cls else "merge" if cls in ("Add", "Concatenate", "Multiply", "Average", "Subtract") else kind_of(cls)
        nodes.append({"id": nid, "kind": kind, "name": cls, "sub": ", ".join(sub), "out": "×".join("?" if s is None else str(s) for s in size[1:]) if isinstance(size, (list, tuple)) and len(size) > 1 else ""})
        if linked:
            edges += [[a, nid] for a in dict.fromkeys(sources(x.get("inbound_nodes") or [])) if a in names and a != nid]
        elif i:
            edges.append([nodes[i - 1]["id"], nid])
    return _shrink({"title": str(c.get("name") or name or "Mô hình Keras"), "note": "Vẽ từ JSON của Keras.", "nodes": nodes, "edges": edges})


# ------------------------------------------------------------ print(model) of PyTorch
_ROW = re.compile(r"^(?P<pad>\s*)(?:\((?P<name>[^()\s]+)\): )?(?:(?P<n>\d+) x )?(?P<cls>[A-Za-z_]\w*)\((?P<args>.*)$")


def torch_print(text: str, name: str = "") -> dict | None:
    rows = [m for line in text.splitlines() if (m := _ROW.match(line.rstrip())) and not line.lstrip().startswith(("#", "def ", "class "))]
    if sum(1 for m in rows if m["name"]) < 2 or not any(not m["name"] and m["args"] == "" for m in rows):
        return None
    root: dict = {"cls": "", "name": "", "args": "", "n": 1, "kids": []}
    stack: list[tuple[int, dict]] = []
    for m in rows:
        if not m["name"] and stack:
            break                                      # a second model in the same text
        node = {"cls": m["cls"], "name": m["name"] or "", "args": m["args"][:-1] if m["args"].endswith(")") else "", "n": int(m["n"] or 1), "kids": []}
        while stack and stack[-1][0] >= len(m["pad"]):
            stack.pop()
        (stack[-1][1]["kids"] if stack else root["kids"]).append(node)
        stack.append((len(m["pad"]), node))
    top = root["kids"][0] if root["kids"] else None
    if not top or not top["kids"]:
        return None

    def same(a: dict, b: dict) -> bool:
        return a["cls"] == b["cls"] and a["args"] == b["args"] and len(a["kids"]) == len(b["kids"]) and all(same(x, y) for x, y in zip(a["kids"], b["kids"]))

    def folded(kids: list[dict]) -> list[dict]:
        out: list[dict] = []
        for k in kids:
            if out and k["kids"] and same(out[-1], k):
                out[-1] = {**out[-1], "n": out[-1]["n"] + k["n"], "name": out[-1]["name"].split("…")[0] + "…" + k["name"]}
            else:
                out.append(dict(k))
        return out

    def leaves(k: dict) -> list[str]:
        return [k["cls"]] if not k["kids"] else [x for c in k["kids"] for x in leaves(c)] * min(k["n"], 200)
    open_: list[tuple[dict, str]] = [(k, "") for k in folded(top["kids"])]
    while True:                                          # open the containers that fit, the outermost first
        fits = [(i, folded(k["kids"])) for i, (k, _) in enumerate(open_) if k["kids"] and k["n"] == 1]
        fits = [(i, kids) for i, kids in fits if len(open_) - 1 + len(kids) <= BLOCKS - 4]
        if not fits:
            break
        i, kids = min(fits, key=lambda x: len(x[1]))
        k, g = open_[i]
        path = (g + "." if g else "") + k["name"]
        open_[i:i + 1] = [(c, path) for c in kids]
    b = B(name if name and not re.match(r"(?i)^(?:model|tin nhắn|output|print)", name) else top["cls"], "Vẽ từ print(model): mũi tên theo thứ tự khai báo, vì văn bản này không cho biết đường tắt và nhánh.")
    for k, g in open_:
        if k["cls"] in ("Identity", "Dropout"):
            continue
        nums = re.findall(r"(?<![\w=.])\d+(?![\w.])", re.split(r"\w+=", k["args"])[0])
        ks = re.search(r"kernel_size=\(?(\d+)(?:, (\d+))?", k["args"])
        st = re.search(r"stride=\(?(\d+)", k["args"])
        nums = nums or [m for key in (r"in_(?:features|channels)", r"out_(?:features|channels)") for m in re.findall(key + r"=(\d+)", k["args"])[:1]]
        sub = " → ".join(nums[:2]) if len(nums) > 1 and not k["cls"].startswith("LayerNorm") else ", ".join(nums[:1])
        sub += (", " if sub and ks else "") + (f"{ks[1]}×{ks[2] or ks[1]}" if ks else "") + (f", bước {st[1]}" if st and st[1] != "1" else "")
        if k["kids"]:
            sub = ", ".join(f"{c}" + (f" ×{n}" if n > 1 else "") for c, n in Counter(leaves({**k, "n": 1})).most_common(3))
        kind = "embed" if "Embedding" in k["cls"] else "norm" if re.search("Norm", k["cls"]) else kind_of(k["cls"]) if kind_of(k["cls"]) != "output" else "fc"
        kind = "other" if re.search(r"ReLU|SiLU|GELU|Sigmoid|Tanh|Softmax|Swish|Mish", k["cls"]) and not k["kids"] else kind
        b(kind, k["cls"] + (f" ×{k['n']}" if k["n"] > 1 else ""), sub, k["name"] if not k["name"].isdigit() else "", None, g)
    return b.d if len(b.d["nodes"]) > 1 else None


# ------------------------------------------------------------ ONNX (protobuf, read by hand: no package, no code from the file)
def _fields(v: memoryview) -> Iterator[tuple[int, Any]]:
    """(field number, value): int for numbers, a memoryview for everything with a length."""
    i, end = 0, len(v)

    def varint(i: int) -> tuple[int, int]:
        x = shift = 0
        while True:
            if i >= end or shift > 63:
                raise ArchError("Tệp ONNX bị hỏng.")
            c = v[i]
            i += 1
            x |= (c & 127) << shift
            if c < 128:
                return x, i
            shift += 7
    while i < end:
        key, i = varint(i)
        no, wire = key >> 3, key & 7
        if wire == 0:
            x, i = varint(i)
            yield no, x - (1 << 64) if x >> 63 else x
        elif wire == 2:
            n, i = varint(i)
            if n > end - i:
                raise ArchError("Tệp ONNX bị hỏng.")
            yield no, v[i:i + n]
            i += n
        elif wire in (1, 5):
            i += 8 if wire == 1 else 4
        else:
            raise ArchError("Đây không phải tệp ONNX.")


def _str(v: Any) -> str:
    return bytes(v[:300]).decode("utf-8", "replace") if not isinstance(v, int) else ""


def _ints(v: memoryview, no: int) -> list[int]:
    out: list[int] = []
    for k, x in _fields(v):
        if k == no and isinstance(x, int):
            out.append(x)
        elif k == no:                                    # packed
            n = shift = 0
            for c in x:
                n |= (c & 127) << shift
                shift += 7
                if c < 128:
                    out.append(n - (1 << 64) if n >> 63 else n)
                    n = shift = 0
    return out


def _value(v: memoryview) -> tuple[str, str]:
    name, dims = "", []
    for k, x in _fields(v):
        if k == 1:
            name = _str(x)
        elif k == 2 and not isinstance(x, int):
            for k2, t in _fields(x):
                if k2 == 1 and not isinstance(t, int):
                    for k3, s in _fields(t):
                        if k3 == 2 and not isinstance(s, int):
                            for k4, dim in _fields(s):
                                if k4 == 1 and not isinstance(dim, int):
                                    got = dict(_fields(dim))
                                    dims.append(str(got[1]) if isinstance(got.get(1), int) and got[1] > 0 else _str(got[2]) if 2 in got and not isinstance(got[2], int) else "?")
    return name, "×".join(dims[:6])


_QUIET = {"Constant", "Identity", "Shape", "Gather", "Unsqueeze", "Squeeze", "Cast", "Slice", "Reshape", "Transpose", "Expand", "Floor", "ConstantOfShape", "Range", "Where", "Equal", "Dropout", "Relu", "Sigmoid", "HardSigmoid",
          "HardSwish", "LeakyRelu", "Clip", "Tanh", "Gelu", "PRelu", "Elu", "Erf", "Sqrt", "Pow", "Div", "BatchNormalization", "Pad", "Exp", "Neg", "Ceil", "Mod", "ScatterND", "QuantizeLinear", "DequantizeLinear", "CastLike"}
_ONNX_KIND = {"MaxPool": "pool", "AveragePool": "pool", "GlobalAveragePool": "pool", "ReduceMean": "pool", "Concat": "merge", "Add": "merge", "Sum": "merge", "Mul": "merge", "Gemm": "fc", "MatMul": "fc", "Flatten": "fc", "Conv": "conv",
              "ConvTranspose": "up", "Resize": "up", "Upsample": "up", "LayerNormalization": "norm", "InstanceNormalization": "norm", "Attention": "attn", "MultiHeadAttention": "attn", "LSTM": "block", "GRU": "block", "Softmax": "other"}


def onnx(data: memoryview | bytes, name: str = "") -> dict:
    v = memoryview(data)
    graph = next((x for k, x in _fields(v) if k == 7 and not isinstance(x, int)), None)
    if graph is None:
        raise ArchError("Đây không phải tệp ONNX, hoặc tệp không có đồ thị.")
    ops, weights, params, ins, outs, shapes, title = [], {}, 0, [], [], {}, ""
    for k, x in _fields(graph):
        if isinstance(x, int):
            continue
        if k == 1:
            if len(ops) >= 60_000:
                raise ArchError("Mô hình ONNX quá lớn để vẽ.")
            o: dict[str, Any] = {"in": [], "out": [], "name": "", "op": "", "at": {}}
            for k2, y in _fields(x):
                if k2 in (1, 2):
                    o["in" if k2 == 1 else "out"].append(_str(y))
                elif k2 in (3, 4):
                    o["name" if k2 == 3 else "op"] = _str(y)
                elif k2 == 5 and not isinstance(y, int):
                    a = next((_str(z) for k3, z in _fields(y) if k3 == 1), "")
                    if a in ("kernel_shape", "strides", "group"):
                        o["at"][a] = _ints(y, 8) or _ints(y, 3)
            ops.append(o)
        elif k == 2:
            title = _str(x)
        elif k == 5:
            w = next((_str(y) for k2, y in _fields(x) if k2 == 8), "")
            weights[w] = _ints(x, 1)
            params += math.prod(weights[w]) if weights[w] else 1
        elif k in (11, 12, 13):
            n, s = _value(x)
            shapes[n] = s
            (ins if k == 11 else outs if k == 12 else []).append(n)
    if not ops:
        raise ArchError("Tệp ONNX không có phép tính nào.")
    nodes, edges = [], []
    made: dict[str, str] = {}
    for n in (i for i in ins if i not in weights):
        nid = f"in:{n}"
        nodes.append({"id": nid, "kind": "input", "name": n, "sub": "", "out": shapes.get(n, ""), "scope": ()})
        made[n] = nid
    for i, o in enumerate(ops):
        src = list(dict.fromkeys(made[a] for a in o["in"] if a in made))
        w = next((weights[a] for a in o["in"][1:] if len(weights.get(a, ())) > 1), None)
        if (o["op"] in _QUIET and len(src) <= 1) or (o["op"] == "Mul" and len(src) <= 1):
            if src:                                      # folded into the block before it
                made.update({a: src[0] for a in o["out"]})
                last = next(n for n in reversed(nodes) if n["id"] == src[0])
                if last["kind"] != "input":
                    last["out"] = shapes.get(o["out"][0] if o["out"] else "", "") or last["out"]
                    tag = {"BatchNormalization": "BN", "Relu": "ReLU", "Sigmoid": "SiLU" if o["op"] == "Sigmoid" else "", "LeakyRelu": "LeakyReLU", "Clip": "ReLU6", "HardSwish": "HardSwish", "Gelu": "GELU", "Tanh": "Tanh"}.get(o["op"])
                    if tag and tag not in last["sub"] and last["kind"] in ("conv", "fc", "merge", "up"):
                        last["sub"] += (", " if last["sub"] else "") + tag
            continue
        ks, st = o["at"].get("kernel_shape"), o["at"].get("strides")
        sub = ("×".join(map(str, ks)) if ks else "") + (f", {w[0]}" if w and o["op"] == "Conv" else f"{w[0]} → {w[1]}" if w and len(w) == 2 and o["op"] in ("MatMul", "Gemm") else "") + (f", bước {st[0]}" if st and st[0] != 1 else "")
        if (o["at"].get("group") or [1])[0] > 1:
            sub += f", nhóm {o['at']['group'][0]}"
        nid = f"n{i}"
        scope = tuple(p for p in o["name"].strip("/").split("/")[:-1] if p)
        nodes.append({"id": nid, "kind": _ONNX_KIND.get(o["op"], "other"), "name": o["op"], "sub": sub.strip(", "), "out": shapes.get(o["out"][0] if o["out"] else "", ""), "scope": scope})
        edges += [[a, nid] for a in src]
        made.update({a: nid for a in o["out"]})
    for n in outs:
        if n in made:
            nodes.append({"id": f"out:{n}", "kind": "output", "name": n, "sub": "", "out": shapes.get(n, ""), "scope": ()})
            edges.append([made[n], f"out:{n}"])
    size = f"{params / 1e9:.2f} tỷ" if params >= 1e9 else f"{params / 1e6:.2f} triệu" if params >= 1e6 else f"{params / 1e3:.1f} nghìn"
    size = f", {size.replace('.', ',')} tham số" if params >= 1000 else ""
    good = title if title and not re.match(r"(?i)^(?:main_graph|torch[_-]jit.*|graph|g|model|model from .*)$", title) else name
    return _shrink({"title": good or "Mô hình ONNX", "note": f"Vẽ từ tệp ONNX: {len(ops)} phép tính{size}. BN, hàm kích hoạt và các phép đổi hình được gộp vào khối đứng trước.", "nodes": nodes, "edges": edges})


def _shrink(d: dict) -> dict:
    """Few enough blocks to read: join blocks by module name first, then runs of blocks that simply follow each other."""
    nodes, edges = d["nodes"], [tuple(e) for e in d["edges"]]
    joined = False
    scoped = [n for n in nodes if n.get("scope")]
    if len(nodes) > BLOCKS and len(scoped) > len(nodes) // 2:
        deep = max(len(n["scope"]) for n in scoped)
        for cut in range(deep, 0, -1):
            key = {n["id"]: "/".join(n["scope"][:cut]) if n.get("scope") else n["id"] for n in nodes}
            if len(set(key.values())) <= BLOCKS or cut == 1:
                break
        nodes, edges = _merge(nodes, edges, key, named=True)
        joined = True
    if len(nodes) > BLOCKS:
        after, before = Counter(a for a, _ in edges), Counter(b for _, b in edges)
        nxt = {a: b for a, b in edges if after[a] == 1 and before[b] == 1}
        kind = {n["id"]: n["kind"] for n in nodes}
        want, key, seen = max(2, math.ceil(len(nodes) / (BLOCKS * 0.8))), {}, set()
        for n in nodes:
            i, run = n["id"], []
            while i not in seen:
                seen.add(i)
                run.append(i)
                i = nxt.get(i)
                if i is None or kind[i] in ("input", "output"):
                    break
            for j, r in enumerate(run):
                key[r] = r if kind[r] in ("input", "output") else run[max(j - j % want, 1 if kind[run[0]] in ("input", "output") else 0)]
        nodes, edges = _merge(nodes, edges, key, named=False)
        joined = True
    if len(nodes) > BLOCKS * 1.9:
        raise ArchError(f"Mô hình còn {len(nodes)} khối sau khi gộp, quá nhiều để vẽ rõ. Hãy cho config.json hoặc print(model) của mô hình.")
    return {"title": d["title"], "note": d["note"] + (" Mô hình lớn nên nhiều phép tính được gộp thành một khối." if joined else ""), "nodes": [{k: v for k, v in n.items() if k != "scope"} for n in nodes], "edges": [list(e) for e in edges]}


def _merge(nodes: list[dict], edges: list[tuple], key: dict[str, str], named: bool) -> tuple[list[dict], list[tuple]]:
    parts: dict[str, list[dict]] = {}
    for n in nodes:
        parts.setdefault(key[n["id"]], []).append(n)
    out = []
    for k, m in parts.items():
        if len(m) == 1:
            out.append({**m[0], "id": k})
            continue
        c = Counter(n["name"] for n in m)
        kinds = Counter(n["kind"] for n in m)
        main = next((x for x in ("attn", "conv", "fc", "up", "pool") if kinds[x]), m[0]["kind"])
        out.append({"id": k, "kind": "block" if len(m) > 2 else main, "name": k.rsplit("/", 1)[-1] if named else " + ".join(list(c)[:2]) if len(c) > 1 else f"{next(iter(c))} ×{len(m)}",
                    "sub": "" if len(c) == 1 and not named else ", ".join(f"{a} ×{b}" if b > 1 else a for a, b in c.most_common(3)), "out": next((n["out"] for n in reversed(m) if n["out"]), "")})
    order = {n["id"]: i for i, n in enumerate(out)}
    new = list(dict.fromkeys((key[a], key[b]) for a, b in edges if key[a] != key[b]))
    return out, [e for e in new if order[e[0]] < order[e[1]]]
