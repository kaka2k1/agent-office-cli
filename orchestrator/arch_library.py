"""Well-known model architectures, written down from their papers and reference code. find() reads a name out of a question."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable


class B:
    """Collects blocks; a new block follows the one before it unless ``src`` says otherwise."""

    def __init__(self, title: str, note: str = ""):
        self.d: dict[str, Any] = {"title": title, "note": note, "nodes": [], "edges": []}
        self.last: str | None = None

    def __call__(self, kind: str, name: str, sub: str = "", out: str = "", at: tuple[int, int] | None = None, group: str = "", src: Any = "") -> str:
        i = f"n{len(self.d['nodes'])}"
        self.d["nodes"].append({"id": i, "kind": kind, "name": name, "sub": sub, "out": out, "group": group, **({"at": list(at)} if at else {})})
        for a in ([self.last] if src == "" else [src] if isinstance(src, str) else src or []):
            if a:
                self.d["edges"].append([a, i])
        self.last = i
        return i

    def link(self, a: str, b: str) -> None:
        self.d["edges"].append([a, b])


# ------------------------------------------------------------ YOLO: the reference model files of Ultralytics, one reader for all
_UP = [-1, 1, "Upsample", [None, 2, "nearest"]]
_V8_HEAD = [_UP, [[-1, 6], 1, "Concat", [1]], [-1, 3, "C2f", [512]], _UP, [[-1, 4], 1, "Concat", [1]], [-1, 3, "C2f", [256]],
            [-1, 1, "Conv", [256, 3, 2]], [[-1, 12], 1, "Concat", [1]], [-1, 3, "C2f", [512]], [-1, 1, "Conv", [512, 3, 2]], [[-1, 9], 1, "Concat", [1]],
            [-1, 3, "C2f", [1024]], [[15, 18, 21], 1, "Detect", ["nc"]]]
YOLO: dict[str, dict] = {
    "3": {"nc": 80, "backbone": [
        [-1, 1, "Conv", [32, 3, 1]], [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Bottleneck", [64]], [-1, 1, "Conv", [128, 3, 2]], [-1, 2, "Bottleneck", [128]],
        [-1, 1, "Conv", [256, 3, 2]], [-1, 8, "Bottleneck", [256]], [-1, 1, "Conv", [512, 3, 2]], [-1, 8, "Bottleneck", [512]], [-1, 1, "Conv", [1024, 3, 2]],
        [-1, 4, "Bottleneck", [1024]]],
        "head": [[-1, 1, "Bottleneck", [1024, False]], [-1, 1, "Conv", [512, 1, 1]], [-1, 1, "Conv", [1024, 3, 1]], [-1, 1, "Conv", [512, 1, 1]],
                 [-1, 1, "Conv", [1024, 3, 1]], [-2, 1, "Conv", [256, 1, 1]], _UP, [[-1, 8], 1, "Concat", [1]], [-1, 1, "Bottleneck", [512, False]],
                 [-1, 1, "Bottleneck", [512, False]], [-1, 1, "Conv", [256, 1, 1]], [-1, 1, "Conv", [512, 3, 1]], [-2, 1, "Conv", [128, 1, 1]], _UP,
                 [[-1, 6], 1, "Concat", [1]], [-1, 1, "Bottleneck", [256, False]], [-1, 2, "Bottleneck", [256, False]], [[27, 22, 15], 1, "Detect", ["nc"]]]},
    "5": {"nc": 80, "scales": {"n": [0.33, 0.25, 1024], "s": [0.33, 0.5, 1024], "m": [0.67, 0.75, 1024], "l": [1.0, 1.0, 1024], "x": [1.33, 1.25, 1024]}, "backbone": [
        [-1, 1, "Conv", [64, 6, 2, 2]], [-1, 1, "Conv", [128, 3, 2]], [-1, 3, "C3", [128]], [-1, 1, "Conv", [256, 3, 2]], [-1, 6, "C3", [256]],
        [-1, 1, "Conv", [512, 3, 2]], [-1, 9, "C3", [512]], [-1, 1, "Conv", [1024, 3, 2]], [-1, 3, "C3", [1024]], [-1, 1, "SPPF", [1024, 5]]],
        "head": [[-1, 1, "Conv", [512, 1, 1]], _UP, [[-1, 6], 1, "Concat", [1]], [-1, 3, "C3", [512, False]], [-1, 1, "Conv", [256, 1, 1]], _UP,
                 [[-1, 4], 1, "Concat", [1]], [-1, 3, "C3", [256, False]], [-1, 1, "Conv", [256, 3, 2]], [[-1, 14], 1, "Concat", [1]], [-1, 3, "C3", [512, False]],
                 [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]], [-1, 3, "C3", [1024, False]], [[17, 20, 23], 1, "Detect", ["nc"]]]},
    "8": {"nc": 80, "scales": {"n": [0.33, 0.25, 1024], "s": [0.33, 0.5, 1024], "m": [0.67, 0.75, 768], "l": [1.0, 1.0, 512], "x": [1.0, 1.25, 512]}, "backbone": [
        [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]], [-1, 3, "C2f", [128, True]], [-1, 1, "Conv", [256, 3, 2]], [-1, 6, "C2f", [256, True]],
        [-1, 1, "Conv", [512, 3, 2]], [-1, 6, "C2f", [512, True]], [-1, 1, "Conv", [1024, 3, 2]], [-1, 3, "C2f", [1024, True]], [-1, 1, "SPPF", [1024, 5]]],
        "head": _V8_HEAD},
    "11": {"nc": 80, "scales": {"n": [0.5, 0.25, 1024], "s": [0.5, 0.5, 1024], "m": [0.5, 1.0, 512], "l": [1.0, 1.0, 512], "x": [1.0, 1.5, 512]}, "backbone": [
        [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]], [-1, 2, "C3k2", [256, False, 0.25]], [-1, 1, "Conv", [256, 3, 2]], [-1, 2, "C3k2", [512, False, 0.25]],
        [-1, 1, "Conv", [512, 3, 2]], [-1, 2, "C3k2", [512, True]], [-1, 1, "Conv", [1024, 3, 2]], [-1, 2, "C3k2", [1024, True]], [-1, 1, "SPPF", [1024, 5]],
        [-1, 2, "C2PSA", [1024]]],
        "head": [_UP, [[-1, 6], 1, "Concat", [1]], [-1, 2, "C3k2", [512, False]], _UP, [[-1, 4], 1, "Concat", [1]], [-1, 2, "C3k2", [256, False]],
                 [-1, 1, "Conv", [256, 3, 2]], [[-1, 13], 1, "Concat", [1]], [-1, 2, "C3k2", [512, False]], [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]],
                 [-1, 2, "C3k2", [1024, True]], [[16, 19, 22], 1, "Detect", ["nc"]]]},
}
_KIND = [("detect|segment|pose|obb|classify|head", "output"), ("upsample|transpose", "up"), ("concat|^add|shortcut", "merge"), ("psa|attn|attention|transformer|aifi|a2c2f", "attn"),
         ("spp|pool", "pool"), ("linear|flatten", "fc"), ("batchnorm|layernorm", "norm"), (r"^(?:conv|dwconv|ghostconv|focus|scdown|adown|repconv|hgstem)", "conv")]


def kind_of(module: str) -> str:
    m = module.rsplit(".", 1)[-1].lower()
    return next((k for rx, k in _KIND if re.search(rx, m)), "block")


def _halves(row: Any) -> bool:
    """Does this row of the model file halve the picture?"""
    module, args = str(row[2]).rsplit(".", 1)[-1], row[3]
    return module in ("ADown", "AConv") or (module in ("Conv", "DWConv", "GhostConv", "SCDown") and len(args) > 2 and args[2] == 2)


def from_yaml_model(cfg: dict, title: str, scale: str = "", size: int = 640, note: str = "") -> dict:
    """A model file in the Ultralytics form (backbone/head rows of [from, repeats, module, args]) as a diagram with real sizes."""
    from .archdraw import ArchError

    rows = [("Backbone", r) for r in cfg.get("backbone") or []] + [("Neck + Head", r) for r in cfg.get("head") or []]
    if not rows or len(rows) > 80 or not all(isinstance(r, (list, tuple)) and len(r) == 4 and isinstance(r[3], (list, tuple)) for _, r in rows):
        raise ArchError("Tệp cấu hình không đúng dạng [from, repeats, module, args].")
    scales = cfg.get("scales") if isinstance(cfg.get("scales"), dict) else {}
    row = scales.get(scale) or (next(iter(scales.values())) if scales else None)
    depth, wide, most = (float(row[0]), float(row[1]), float(row[2])) if row and len(row) > 2 else (float(cfg.get("depth_multiple") or 1), float(cfg.get("width_multiple") or 1), 1e9)
    nc = cfg.get("nc") if isinstance(cfg.get("nc"), int) else 80
    to8 = lambda c: max(8, int(c + 4) // 8 * 8) if int(c + 4) // 8 * 8 >= 0.9 * c else int(c + 4) // 8 * 8 + 8
    b = B(title, note)
    b("input", "Ảnh đầu vào", "", f"{size}×{size}×3", (0, 0), "")
    ids: list[str] = []
    made: list[tuple[int, int]] = []     # channels, stride of every row
    back = len(cfg.get("backbone") or [])
    down_at = next((i for i in range(back, len(rows)) if _halves(rows[i][1])), None)
    last_up = max((i for i in range(back, len(rows)) if "psample" in str(rows[i][1][2])), default=back)
    for i, (part, (src, n, module, args)) in enumerate(rows):
        module = str(module).rsplit(".", 1)[-1]
        srcs = [src] if isinstance(src, int) else list(src)
        srcs = [i + s if s < 0 else s for s in srcs]
        if any(not isinstance(s, int) or not -1 <= s < i for s in srcs):
            raise ArchError(f"Dòng {i} lấy đầu vào từ một dòng không có.")
        c_in, st = made[srcs[0]] if srcs[0] >= 0 else (3, 1)
        n = max(round(n * depth), 1) if isinstance(n, int) and n > 1 else 1
        nums = [a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)]
        kind, sub, c = kind_of(module), "", c_in
        if kind == "output":
            sizes = [f"{size // made[s][1]}×{size // made[s][1]}" for s in srcs if s >= 0]
            c, out = nc, " · ".join(sizes) if module.endswith("Detect") else ""
            sub = f"{nc} lớp, {len(srcs)} thang" if module.endswith("Detect") else module
        elif kind == "merge":
            c = sum(made[s][0] for s in srcs if s >= 0)
        elif kind == "up":
            st = max(1, st // 2) if len(args) < 2 or args[1] == 2 else st
            sub = "×2, nearest"
        elif nums:
            c = to8(min(nums[0], most) * wide)
            if module in ("ADown", "AConv"):
                st, sub = st * 2, "bước 2"
            elif module in ("Conv", "DWConv", "GhostConv", "SCDown"):
                k, s = int(nums[1]) if len(nums) > 1 else 1, int(nums[2]) if len(nums) > 2 else 1
                st, sub = st * s, f"{k}×{k}, bước {s}"
        if kind != "output":
            out = f"{size // st}×{size // st}×{c}"
        made.append((c, st))
        if i < back:
            at = (0, i + 1)
        elif kind == "output":
            at = (4, 0)
        elif down_at is None or i < down_at:
            at = (1, back + 1 - (i - back)) if down_at is not None else (1 + (i - back) // (back + 1), (i - back) % (back + 1))
        else:
            at = (2, i - down_at)
        ids.append(b(kind, module + (f" ×{n}" if n > 1 else ""), sub, out, at, part if i < back else "Head" if kind == "output" else "Neck", [ids[s] if s >= 0 else "n0" for s in srcs]))
    nodes = b.d["nodes"]
    if down_at is not None:             # the way up starts at the foot of the backbone, the way down where it ended
        low = min(n["at"][1] for n in nodes if n["at"][0] == 1)
        if low < 1:
            for n in nodes:
                if n["at"][0] == 1:
                    n["at"][1] += 1 - low
            low = 1
        for n in nodes:
            if n["at"][0] == 2:
                n["at"][1] += low
    if down_at is None and last_up > back:   # no way down (YOLOv3): each scale is a column of its own
        col, r = 1, 0
        for i in range(back, len(rows)):
            n = nodes[i + 1]
            if n["kind"] == "output":
                continue
            if i > back and rows[i][1][0] == -2:
                col, r = col + 1, 0
            n["at"], r = [col, r], r + 1
    end = max(n["at"][0] for n in nodes if n["kind"] != "output") + 1
    outs = [n for n in nodes if n["kind"] == "output"]
    for k, n in enumerate(outs):
        n["at"] = [end, max(m["at"][1] for m in nodes if m["at"][0] == end - 1) // 2 + 2 * k]
    return b.d


def _pan(blocks: list[list], detect: str = "Detect", down: tuple[list, list] = ([-1, 1, "Conv", [256, 3, 2]], [-1, 1, "Conv", [512, 3, 2]]), foot: int = 10) -> list[list]:
    """Neck and head shared by the newer versions: up twice, down twice, one detection on each of the three sizes. ``foot`` = last row of the backbone."""
    a, b, c, d = blocks
    return [_UP, [[-1, 6], 1, "Concat", [1]], a, _UP, [[-1, 4], 1, "Concat", [1]], b, down[0], [[-1, foot + 3], 1, "Concat", [1]], c, down[1], [[-1, foot], 1, "Concat", [1]], d,
            [[foot + 6, foot + 9, foot + 12], 1, detect, ["nc"]]]


def _yolo10(scale: str) -> dict:
    """Wang and others 2024: every size has compact inverted blocks (C2fCIB) in other rows."""
    cib = {"n": {22}, "s": {8, 22}, "m": {8, 19, 22}, "b": {8, 13, 19, 22}, "l": {8, 13, 19, 22}, "x": {6, 8, 13, 19, 22}}[scale]
    row = lambda i, n, c: [-1, n, "C2fCIB" if i in cib else "C2f", [c]]
    sizes = {"n": [0.33, 0.25, 1024], "s": [0.33, 0.5, 1024], "m": [0.67, 0.75, 768], "b": [0.67, 1.0, 512], "l": [1.0, 1.0, 512], "x": [1.0, 1.25, 512]}
    return {"nc": 80, "scales": sizes, "backbone": [
        [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]], row(2, 3, 128), [-1, 1, "Conv", [256, 3, 2]], row(4, 6, 256), [-1, 1, "SCDown", [512, 3, 2]], row(6, 6, 512),
        [-1, 1, "SCDown", [1024, 3, 2]], row(8, 3, 1024), [-1, 1, "SPPF", [1024, 5]], [-1, 1, "PSA", [1024]]],
        "head": _pan([row(13, 3, 512), row(16, 3, 256), row(19, 3, 512), row(22, 3, 1024)], detect="v10Detect", down=([-1, 1, "Conv", [256, 3, 2]], [-1, 1, "SCDown", [512, 3, 2]]))}


_ELAN = lambda c, m, k: [-1, 1, "RepNCSPELAN4", [c, m, k, 1]]
_ADOWN = lambda c: [-1, 1, "ADown", [c]]
YOLO["9"] = {"nc": 80, "scales": {"c": [1.0, 1.0, 1024]}, "backbone": [
    [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]], _ELAN(256, 128, 64), _ADOWN(256), _ELAN(512, 256, 128), _ADOWN(512), _ELAN(512, 512, 256), _ADOWN(512), _ELAN(512, 512, 256), [-1, 1, "SPPELAN", [512, 256]]],
    "head": _pan([_ELAN(512, 512, 256), _ELAN(256, 256, 128), _ELAN(512, 512, 256), _ELAN(512, 512, 256)], down=(_ADOWN(256), _ADOWN(512)), foot=9)}
YOLO["10"] = _yolo10("n")
YOLO["12"] = {"nc": 80, "scales": {"n": [0.5, 0.25, 1024], "s": [0.5, 0.5, 1024], "m": [0.5, 1.0, 512], "l": [1.0, 1.0, 512], "x": [1.0, 1.5, 512]}, "backbone": [
    [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]], [-1, 2, "C3k2", [256]], [-1, 1, "Conv", [256, 3, 2]], [-1, 2, "C3k2", [512]], [-1, 1, "Conv", [512, 3, 2]], [-1, 4, "A2C2f", [512]],
    [-1, 1, "Conv", [1024, 3, 2]], [-1, 4, "A2C2f", [1024]]],
    "head": _pan([[-1, 2, "A2C2f", [512]], [-1, 2, "A2C2f", [256]], [-1, 2, "A2C2f", [512]], [-1, 2, "C3k2", [1024]]], foot=8)}


def yolo(version: str, scale: str = "") -> dict:
    cfg = YOLO[version]
    scale = scale if scale in cfg.get("scales", {}) else next(iter(cfg.get("scales", {})), "")
    if version == "10":
        cfg = _yolo10(scale)
    names = {"3": "Darknet-53 + FPN, 3 thang; mỗi thang dùng 3 anchor", "5": "CSPDarknet (C3) + SPPF + PAN; đầu ra dùng anchor", "8": "Backbone C2f + SPPF + PAN; đầu ra không dùng anchor, tách nhánh hộp và lớp",
             "9": "Khối GELAN (RepNCSPELAN4) và SPPELAN; lúc huấn luyện có thêm nhánh phụ PGI, không vẽ ở đây", "10": "Không cần NMS: đầu ra huấn luyện hai nhánh, khi chạy chỉ dùng nhánh một-một. Có SCDown, C2fCIB và PSA",
             "12": "Khối A2C2f dùng attention theo vùng, bỏ SPPF; đầu ra không dùng anchor", "11": "Khối C3k2, thêm C2PSA sau SPPF; đầu ra không dùng anchor"}
    more = f" Các cỡ khác: {', '.join(k for k in cfg.get('scales', {}) if k != scale)}." if cfg.get("scales") else ""
    return from_yaml_model(cfg, f"YOLOv{version}{scale}".replace("v11", "11").replace("v12", "12"), scale, 640, f"{names[version]}. Kích thước tính cho ảnh 640×640, 80 lớp (COCO).{more}")


def yolo1() -> dict:
    b = B("YOLOv1", "24 lớp tích chập và 2 lớp kết nối đầy đủ. Lưới 7×7, mỗi ô đoán 2 hộp (5 số mỗi hộp) và 20 lớp VOC: 7×7×30.")
    b("input", "Ảnh đầu vào", "", "448×448×3")
    for name, sub, out in (("Conv 7×7, 64, bước 2", "MaxPool 2×2", "112×112×64"), ("Conv 3×3, 192", "MaxPool 2×2", "56×56×192"),
                           ("Conv ×4", "1×1 và 3×3, MaxPool 2×2", "28×28×512"), ("Conv ×10", "(1×1, 256; 3×3, 512) ×4 + 2 lớp, MaxPool", "14×14×1024"),
                           ("Conv ×6", "(1×1, 512; 3×3, 1024) ×2 + 2 lớp, bước 2", "7×7×1024"), ("Conv 3×3, 1024 ×2", "", "7×7×1024")):
        b("conv", name, sub, out)
    b("fc", "FC", "LeakyReLU, dropout 0,5", "4096")
    b("fc", "FC", "", "1470")
    b("output", "Dự đoán", "2 hộp + 20 lớp mỗi ô", "7×7×30")
    return b.d


# ------------------------------------------------------------ convolutional classifiers
def lenet() -> dict:
    b = B("LeNet-5", "LeCun và cộng sự, 1998. Nhận dạng chữ số viết tay.")
    for x in (("input", "Ảnh xám", "", "32×32×1"), ("conv", "C1: Conv 5×5", "6 bộ lọc", "28×28×6"), ("pool", "S2: AvgPool 2×2", "", "14×14×6"), ("conv", "C3: Conv 5×5", "16 bộ lọc", "10×10×16"),
              ("pool", "S4: AvgPool 2×2", "", "5×5×16"), ("conv", "C5: Conv 5×5", "120 bộ lọc", "120"), ("fc", "F6: FC", "tanh", "84"), ("output", "Đầu ra", "10 chữ số", "10")):
        b(*x)
    return b.d


def alexnet() -> dict:
    b = B("AlexNet", "Krizhevsky và cộng sự, 2012. Sau mỗi lớp tích chập và FC là ReLU; dropout 0,5 ở hai lớp FC đầu.")
    for x in (("input", "Ảnh đầu vào", "", "227×227×3"), ("conv", "Conv 11×11, 96", "bước 4", "55×55×96"), ("pool", "MaxPool 3×3", "bước 2", "27×27×96"), ("conv", "Conv 5×5, 256", "đệm 2", "27×27×256"),
              ("pool", "MaxPool 3×3", "bước 2", "13×13×256"), ("conv", "Conv 3×3, 384", "đệm 1", "13×13×384"), ("conv", "Conv 3×3, 384", "đệm 1", "13×13×384"), ("conv", "Conv 3×3, 256", "đệm 1", "13×13×256"),
              ("pool", "MaxPool 3×3", "bước 2", "6×6×256"), ("fc", "FC", "ReLU, dropout", "4096"), ("fc", "FC", "ReLU, dropout", "4096"), ("output", "FC + Softmax", "ImageNet", "1000 lớp")):
        b(*x)
    return b.d


def vgg(depth: int = 16) -> dict:
    reps = {11: (1, 1, 2, 2, 2), 13: (2, 2, 2, 2, 2), 16: (2, 2, 3, 3, 3), 19: (2, 2, 4, 4, 4)}[depth]
    b = B(f"VGG-{depth}", f"{sum(reps)} lớp tích chập 3×3 và 3 lớp FC. Mỗi giai đoạn kết thúc bằng MaxPool 2×2, bước 2.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    size = 224
    for i, (n, c) in enumerate(zip(reps, (64, 128, 256, 512, 512)), 1):
        b("conv", f"Conv 3×3, {c}" + (f" ×{n}" if n > 1 else ""), "ReLU", f"{size}×{size}×{c}", group=f"Giai đoạn {i}")
        size //= 2
        b("pool", "MaxPool 2×2", "bước 2", f"{size}×{size}×{c}", group=f"Giai đoạn {i}")
    b("fc", "FC ×2", "ReLU, dropout", "4096")
    b("output", "FC + Softmax", "ImageNet", "1000 lớp")
    return b.d


def resnet(depth: int = 50) -> dict:
    reps = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3), 50: (3, 4, 6, 3), 101: (3, 4, 23, 3), 152: (3, 8, 36, 3)}[depth]
    big = depth >= 50
    b = B(f"ResNet-{depth}", "Mỗi khối cộng đầu vào với đầu ra (đường tắt). Khối đầu của giai đoạn 3, 4, 5 giảm kích thước một nửa và dùng Conv 1×1 trên đường tắt.")
    b("input", "Ảnh đầu vào", "", "224×224×3", (0, 0))
    b("conv", "Conv 7×7, 64", "bước 2, BN, ReLU", "112×112×64", (0, 1))
    b("pool", "MaxPool 3×3", "bước 2", "56×56×64", (0, 2))
    size = 56
    for i, (n, c) in enumerate(zip(reps, (64, 128, 256, 512))):
        out = c * 4 if big else c
        b("block", f"Giai đoạn {i + 2}: khối ×{n}", f"1×1, {c} → 3×3, {c} → 1×1, {out}" if big else f"3×3, {c} → 3×3, {c}", f"{size}×{size}×{out}", (0, 3 + i), "Các giai đoạn khối dư")
        size //= 2
    b("pool", "AvgPool toàn cục", "", f"1×1×{2048 if big else 512}", (0, 7))
    b("output", "FC + Softmax", "ImageNet", "1000 lớp", (0, 8))
    g = "Bên trong một khối " + ("bottleneck" if big else "cơ bản")
    a = b("other", "x", "đầu vào của khối", "", (1, 1), g, None)
    steps = (("Conv 1×1", "BN, ReLU"), ("Conv 3×3", "BN, ReLU"), ("Conv 1×1", "BN")) if big else (("Conv 3×3", "BN, ReLU"), ("Conv 3×3", "BN"))
    for k, (name, sub) in enumerate(steps):
        b("conv", name, sub, "", (1, 2 + k), g)
    add = b("merge", "+", "", "", (1, 2 + len(steps)), g)
    b.link(a, add)
    b("other", "ReLU", "đầu ra của khối", "", (1, 3 + len(steps)), g)
    return b.d


def mobilenet() -> dict:
    b = B("MobileNetV2", "Khối inverted residual: 1×1 mở rộng ×t → depthwise 3×3 → 1×1 thu hẹp (không kích hoạt). Có đường tắt khi bước 1 và số kênh không đổi.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    b("conv", "Conv 3×3, 32", "bước 2, ReLU6", "112×112×32")
    size = 112
    for t, c, n, s in ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)):
        size //= s
        b("block", "Inverted residual" + (f" ×{n}" if n > 1 else ""), f"mở rộng ×{t}, bước {s}", f"{size}×{size}×{c}")
    b("conv", "Conv 1×1, 1280", "ReLU6", "7×7×1280")
    b("pool", "AvgPool toàn cục", "", "1×1×1280")
    b("output", "FC", "ImageNet", "1000 lớp")
    return b.d


def efficientnet() -> dict:
    b = B("EfficientNet-B0", "Khối MBConv có Squeeze-and-Excitation, kích hoạt SiLU. B1–B7 phóng to đồng thời độ sâu, độ rộng và độ phân giải.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    b("conv", "Conv 3×3, 32", "bước 2", "112×112×32")
    size = 112
    for t, k, c, n, s in ((1, 3, 16, 1, 1), (6, 3, 24, 2, 2), (6, 5, 40, 2, 2), (6, 3, 80, 3, 2), (6, 5, 112, 3, 1), (6, 5, 192, 4, 2), (6, 3, 320, 1, 1)):
        size //= s
        b("block", f"MBConv{t} {k}×{k}" + (f" ×{n}" if n > 1 else ""), f"SE, bước {s}", f"{size}×{size}×{c}")
    b("conv", "Conv 1×1, 1280", "", "7×7×1280")
    b("pool", "AvgPool toàn cục", "", "1280")
    b("output", "FC", "ImageNet", "1000 lớp")
    return b.d


def densenet() -> dict:
    b = B("DenseNet-121", "Trong một Dense block, mỗi lớp nhận bản đồ đặc trưng của mọi lớp trước nó; mỗi lớp thêm k = 32 kênh.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    b("conv", "Conv 7×7, 64", "bước 2", "112×112×64")
    b("pool", "MaxPool 3×3", "bước 2", "56×56×64")
    c, size = 64, 56
    for i, n in enumerate((6, 12, 24, 16), 1):
        c += 32 * n
        b("block", f"Dense block {i}: ×{n}", "1×1 → 3×3, ghép kênh", f"{size}×{size}×{c}")
        if i < 4:
            c, size = c // 2, size // 2
            b("pool", f"Transition {i}", "Conv 1×1, AvgPool 2×2", f"{size}×{size}×{c}")
    b("pool", "AvgPool toàn cục", "", "1024")
    b("output", "FC + Softmax", "ImageNet", "1000 lớp")
    return b.d


def inception() -> dict:
    b = B("Khối Inception (GoogLeNet)", "Khối Inception 3a: bốn nhánh chạy song song rồi ghép theo kênh. GoogLeNet xếp 9 khối như vậy.")
    x = b("input", "Đầu vào của khối", "", "28×28×192", (1, 0), "", None)
    ends = [b("conv", "Conv 1×1, 64", "", "28×28×64", (0, 2), "", x)]
    for col, (first, a, second, out) in enumerate((("Conv 1×1, 96", "conv", "Conv 3×3, 128", 128), ("Conv 1×1, 16", "conv", "Conv 5×5, 32", 32), ("MaxPool 3×3", "pool", "Conv 1×1, 32", 32)), 1):
        b(a, first, "", "", (col, 1), "", x)
        ends.append(b("conv", second, "", f"28×28×{out}", (col, 2)))
    b("merge", "Ghép kênh", "64 + 128 + 32 + 32", "28×28×256", (1, 3), "", ends)
    return b.d


# ------------------------------------------------------------ images to images, detectors
def unet() -> dict:
    b = B("U-Net", "Ronneberger và cộng sự, 2015 (tích chập không đệm). Mũi tên ngang: bản đồ đặc trưng bên trái được cắt rồi ghép sang bên phải.")
    left, size, x = [], 572, b("input", "Ảnh đầu vào", "", "572×572×1", (0, 0), "", None)
    for i, c in enumerate((64, 128, 256, 512)):
        x = b("conv", f"Conv 3×3, {c} ×2", "ReLU", f"{size - 4}×{size - 4}×{c}", (0, 1 + 2 * i), "Đường thu (encoder)", x)
        left.append(x)
        size = (size - 4) // 2
        x = b("pool", "MaxPool 2×2", "", f"{size}×{size}×{c}", (0, 2 + 2 * i), "Đường thu (encoder)", x)
    x = b("conv", "Conv 3×3, 1024 ×2", "đáy chữ U", "28×28×1024", (1, 9), "", x)
    size = 28
    for i, c in enumerate((512, 256, 128, 64)):
        x = b("up", f"Up-conv 2×2, {c}", "ghép với bên trái", f"{size * 2}×{size * 2}×{2 * c}", (2, 8 - 2 * i), "Đường mở (decoder)", [x, left[3 - i]])
        size = size * 2 - 4
        x = b("conv", f"Conv 3×3, {c} ×2", "ReLU", f"{size}×{size}×{c}", (2, 7 - 2 * i), "Đường mở (decoder)", x)
    b("output", "Conv 1×1", "bản đồ phân vùng", "388×388×2", (2, 0), "", x)
    return b.d


def faster_rcnn(mask: bool = False) -> dict:
    b = B("Mask R-CNN" if mask else "Faster R-CNN", "Hai giai đoạn: RPN đề xuất vùng, rồi mỗi vùng được phân loại và chỉnh hộp" + (", thêm nhánh vẽ mặt nạ cho từng vật." if mask else "."))
    x = b("input", "Ảnh đầu vào", "", "H×W×3", (0, 0), "", None)
    x = b("block", "Backbone", "ResNet-50 + FPN", "P2–P6, 256 kênh", (0, 1), "", x)
    r = b("conv", "RPN", "Conv 3×3, rồi 1×1", "điểm vật thể + hộp", (1, 2), "Giai đoạn 1", x)
    p = b("other", "Vùng đề xuất", "NMS", "≈1000 vùng", (1, 3), "Giai đoạn 1", r)
    a = b("pool", "RoIAlign" if mask else "RoI Pooling", "", "7×7×256" + (" và 14×14×256" if mask else ""), (0, 4), "Giai đoạn 2", [x, p])
    f = b("fc", "FC ×2", "ReLU", "1024", (0, 5), "Giai đoạn 2", a)
    b("output", "Lớp", "Softmax", "K + 1", (0, 6), "Giai đoạn 2", f)
    b("output", "Hộp", "chỉnh tọa độ", "4K", (1, 6), "Giai đoạn 2", f)
    if mask:
        m = b("conv", "Conv 3×3, 256 ×4", "", "14×14×256", (2, 5), "Giai đoạn 2", a)
        b("output", "Mặt nạ", "Deconv 2×2 + Conv 1×1", "28×28×K", (2, 6), "Giai đoạn 2", m)
    return b.d


def detr() -> dict:
    b = B("DETR", "Carion và cộng sự, 2020. Đoán một tập hợp hộp, khớp bằng thuật toán Hungary nên không cần anchor và NMS.")
    for i, x in enumerate((("input", "Ảnh đầu vào", "", "H×W×3"), ("block", "ResNet-50", "backbone", "H/32×W/32×2048"), ("conv", "Conv 1×1", "trải phẳng + vị trí", "HW/1024×256"), ("attn", "Transformer encoder ×6", "8 đầu, FFN 2048", "HW/1024×256"))):
        enc = b(*x, (0, i))
    q = b("embed", "Object queries", "vector học được", "100×256", (1, 1), "", None)
    b("attn", "Transformer decoder ×6", "self- và cross-attention", "100×256", (1, 3), "", [q, enc])
    d = b.last
    b("output", "FFN: lớp", "", "100×(K + 1)", (0, 5), "", d)
    b("output", "FFN: hộp", "MLP 3 lớp", "100×4", (1, 5), "", d)
    return b.d


# ------------------------------------------------------------ transformers
def transformer() -> dict:
    b = B("Transformer (Attention Is All You Need)", "Vaswani và cộng sự, 2017. d = 512, 8 đầu, FFN 2048, 6 lớp mỗi bên. Mọi lớp con đều có đường tắt rồi Add & Norm.")
    enc, dec = "Encoder ×6", "Decoder ×6"
    b("input", "Câu nguồn", "token", "n", (0, 0), "", None)
    x = b("embed", "Embedding + vị trí", "sin/cos", "n×512", (0, 1))
    b("attn", "Multi-Head Attention", "8 đầu", "", (0, 2), enc)
    n = b("norm", "Add & Norm", "", "", (0, 3), enc)
    b.link(x, n)
    b("fc", "Feed Forward", "512 → 2048 → 512, ReLU", "", (0, 4), enc)
    m = b("norm", "Add & Norm", "", "n×512", (0, 5), enc)
    b.link(n, m)
    b("input", "Câu đích (dịch phải 1)", "token", "m", (1, 0), "", None)
    y = b("embed", "Embedding + vị trí", "sin/cos", "m×512", (1, 1))
    b("attn", "Masked Multi-Head Attention", "8 đầu, che tương lai", "", (1, 2), dec)
    n1 = b("norm", "Add & Norm", "", "", (1, 3), dec)
    b.link(y, n1)
    c = b("attn", "Cross-Attention", "K, V từ encoder", "", (1, 6), dec)
    b.link(m, c)
    n2 = b("norm", "Add & Norm", "", "", (1, 7), dec)
    b.link(n1, n2)
    b("fc", "Feed Forward", "512 → 2048 → 512, ReLU", "", (1, 8), dec)
    n3 = b("norm", "Add & Norm", "", "m×512", (1, 9), dec)
    b.link(n2, n3)
    b("fc", "Linear", "dùng chung trọng số embedding", "m×V", (1, 10))
    b("output", "Softmax", "xác suất token kế tiếp", "m×V", (1, 11))
    return b.d


def _num(v: Any) -> str:
    return f"{v:,}".replace(",", ".") if isinstance(v, int) and not isinstance(v, bool) else str(v)


def block_model(title: str, *, start: list[tuple], layers: int, width: Any, heads: Any, ffn: Any, norm: str = "LayerNorm", act: str = "GELU", pre: bool = True, kv: Any = None, mask: bool = False,
                moe: str = "", pos: str = "", end: list[tuple] = (), seq: str = "n", note: str = "") -> dict:
    """The family of BERT, GPT, LLaMA, ViT: embedding, L equal blocks (one is drawn open), head."""
    b = B(title, note)
    for x in start:
        b(*x, group="")
    g = f"Khối Transformer ×{layers}"
    shape = f"{seq}×{_num(width)}"
    attn = (f"{heads} đầu" if heads else "") + (f", {kv} đầu K/V" if kv and kv != heads else "") + (", che tương lai" if mask else "") + (f", {pos}" if pos else "")
    x = b.last
    for kind, name, sub in (("attn", "Self-Attention", attn.strip(", ")), ("block" if moe else "fc", "MoE" if moe else "MLP", moe or f"{_num(width)} → {_num(ffn)} → {_num(width)}, {act}")):
        if pre:
            b("norm", norm, "", "", None, g)
        b(kind, name, sub, "", None, g)
        add = b("merge", "+", "", "" if kind == "attn" else shape, None, g)
        b.link(x, add)
        x = add
        if not pre:
            x = b("norm", norm, "", "", None, g)
    if pre:
        b("norm", norm, "chuẩn hóa cuối", shape)
    for y in end:
        b(*y)
    for i, n in enumerate(b.d["nodes"]):
        n["at"] = [0, i]
    return b.d


def bert(large: bool = False) -> dict:
    L, d, h = (24, 1024, 16) if large else (12, 768, 12)
    return block_model(f"BERT-{'large' if large else 'base'}", start=[("input", "Token", "[CLS] câu A [SEP] câu B [SEP]", "n ≤ 512"), ("embed", "Token + đoạn + vị trí", "3 embedding cộng lại, từ vựng 30.522", f"n×{d}")],
                       layers=L, width=d, heads=h, ffn=4 * d, pre=False, end=[("output", "MLM / NSP", "hoặc lớp phân loại trên [CLS]", "")], note="Encoder hai chiều: mỗi token nhìn cả câu. Tiền huấn luyện bằng che từ (MLM) và đoán câu kế tiếp (NSP).")


def gpt2() -> dict:
    return block_model("GPT-2 (124M)", start=[("input", "Token", "BPE", "n ≤ 1024"), ("embed", "Token + vị trí", "từ vựng 50.257", "n×768")], layers=12, width=768, heads=12, ffn=3072, mask=True,
                       end=[("output", "LM head", "dùng chung trọng số embedding", "n×50.257")], note="Decoder một chiều. Bản medium/large/XL: 24/36/48 khối, rộng 1024/1280/1600.")


def llama() -> dict:
    return block_model("LLaMA 3 8B", start=[("input", "Token", "", "n"), ("embed", "Embedding", "từ vựng 128.256", "n×4.096")], layers=32, width=4096, heads=32, kv=8, ffn=14336, norm="RMSNorm", act="SwiGLU", mask=True, pos="RoPE",
                       end=[("output", "LM head", "", "n×128.256")], note="Grouped-Query Attention: 32 đầu truy vấn dùng chung 8 đầu K/V. Qwen, Mistral và Gemma cùng họ, khác số lớp và độ rộng.")


def qwen3() -> dict:
    return block_model("Qwen3 8B", start=[("input", "Token", "", "n"), ("embed", "Embedding", "từ vựng 151.936", "n×4.096")], layers=36, width=4096, heads=32, kv=8, ffn=12288, norm="RMSNorm", act="SwiGLU", mask=True, pos="RoPE",
                       end=[("output", "LM head", "", "n×151.936")], note="Cùng họ LLaMA, thêm chuẩn hóa Q và K (QK-Norm) trong attention.")


def mistral(moe: bool = False) -> dict:
    return block_model("Mixtral 8×7B" if moe else "Mistral 7B", start=[("input", "Token", "", "n"), ("embed", "Embedding", "từ vựng 32.000", "n×4.096")], layers=32, width=4096, heads=32, kv=8, ffn=14336, norm="RMSNorm", act="SwiGLU",
                       mask=True, pos="RoPE", moe="8 chuyên gia, chọn 2" if moe else "", end=[("output", "LM head", "", "n×32.000")],
                       note="Mỗi token được gửi tới 2 trong 8 chuyên gia; mỗi chuyên gia là một MLP 4.096 → 14.336 → 4.096." if moe else "Bản đầu dùng attention cửa sổ trượt 4.096 token.")


def _two_sides(b: B, layers: tuple[int, int], width: int, heads: int, ffn: int, act: str, norm: str, seq: tuple[str, str], tops: tuple[Any, Any]) -> None:
    """Encoder and decoder of the pre-norm kind; ``tops`` = the last block before each side, in columns 0 and 1."""
    memory = None
    for col, side in enumerate(("Encoder", "Decoder")):
        g, x, r = f"{side} ×{layers[col]}", tops[col], next(n["at"][1] for n in b.d["nodes"] if n["id"] == tops[col]) + 1
        parts = [("attn", "Self-Attention", f"{heads} đầu" + (", che tương lai" if col else ""))] + ([("attn", "Cross-Attention", f"{heads} đầu, K và V từ encoder")] if col else []) + [("fc", "MLP", f"{width} → {ffn} → {width}, {act}")]
        for kind, name, sub in parts:
            n = b("norm", norm, "", "", (col, r), g, [x])
            y = b(kind, name, sub, "", (col, r + 1), g, [n] + ([memory] if name.startswith("Cross") else []))
            x = b("merge", "+", "", f"{seq[col]}×{width}" if kind == "fc" else "", (col, r + 2), g, [y, x])
            r += 3
        x = b("norm", norm, "chuẩn hóa cuối", f"{seq[col]}×{width}", (col, r), "", [x])
        memory = memory or x


def whisper(size: str = "") -> dict:
    size = (size or "base").lower()
    L, d, h = {"tiny": (4, 384, 6), "base": (6, 512, 8), "small": (12, 768, 12), "medium": (24, 1024, 16), "large": (32, 1280, 20)}[size]
    mel = 128 if size == "large" else 80
    b = B(f"Whisper {size}" + ("-v3" if size == "large" else ""), f"Radford và cộng sự, 2022. Âm thanh 30 giây thành phổ log-mel {mel} dải; encoder nhìn cả đoạn, decoder viết ra từng token.")
    b("input", "Phổ log-mel", "30 giây âm thanh, 16 kHz", f"3000×{mel}", (0, 0), "", None)
    b("conv", "Conv1D 3", "GELU", f"3000×{d}", (0, 1))
    b("conv", "Conv1D 3, bước 2", "GELU", f"1500×{d}", (0, 2))
    e = b("embed", "+ vị trí", "sin/cos, cố định", f"1500×{d}", (0, 3))
    b("input", "Token đã viết", "ngôn ngữ, nhiệm vụ, chữ", "m ≤ 448", (1, 0), "", None)
    t = b("embed", "Embedding + vị trí", "học được", f"m×{d}", (1, 3))
    _two_sides(b, (L, L), d, h, 4 * d, "GELU", "LayerNorm", ("1500", "m"), (e, t))
    vocab = "51.866" if size == "large" else "51.865"
    b("output", "Linear", "dùng chung trọng số embedding", f"m×{vocab}", (1, b.d["nodes"][-1]["at"][1] + 1))
    return b.d


def t5() -> dict:
    b = B("T5-base", "Raffel và cộng sự, 2019. Mọi bài toán đều là chữ vào, chữ ra. Vị trí tương đối cộng vào điểm attention, không có vector vị trí.")
    ends = []
    for col, (name, n) in enumerate((("Chuỗi nguồn", "n"), ("Chuỗi đích (dịch phải 1)", "m"))):
        b("input", name, "token", n, (col, 0), "", None)
        ends.append(b("embed", "Embedding", "từ vựng 32.128, dùng chung", f"{n}×768", (col, 1)))
    _two_sides(b, (12, 12), 768, 12, 3072, "ReLU", "RMSNorm", ("n", "m"), (ends[0], ends[1]))
    b("output", "Linear + Softmax", "", "m×32.128", (1, b.d["nodes"][-1]["at"][1] + 1))
    return b.d


def mamba() -> dict:
    b = B("Mamba-130M", "Gu và Dao, 2023. Không có attention: SSM chọn lọc quét chuỗi một lượt, chi phí tăng tuyến tính theo độ dài.")
    g = "Khối Mamba ×24"
    b("input", "Token", "", "n", (1, 0), "", None)
    x = b("embed", "Embedding", "từ vựng 50.280", "n×768", (1, 1))
    n = b("norm", "RMSNorm", "", "", (1, 2), g)
    b("fc", "Linear", "nửa vào nhánh chính", "n×1.536", (1, 3), g)
    b("conv", "Conv1D 4", "theo từng kênh, chỉ nhìn về trước", "n×1.536", (1, 4), g)
    b("other", "SiLU", "", "", (1, 5), g)
    s = b("block", "SSM chọn lọc", "Δ, B, C tính từ đầu vào; trạng thái 16", "n×1.536", (1, 6), g)
    b("fc", "Linear", "nửa vào nhánh cổng", "n×1.536", (2, 3), g, [n])
    q = b("other", "SiLU", "cổng", "", (2, 5), g)
    b("merge", "×", "", "n×1.536", (1, 7), g, [s, q])
    y = b("fc", "Linear", "1.536 → 768", "n×768", (1, 8), g)
    b("merge", "+", "", "n×768", (1, 9), g, [y, x])
    b("norm", "RMSNorm", "chuẩn hóa cuối", "n×768", (1, 10))
    b("output", "LM head", "dùng chung trọng số embedding", "n×50.280", (1, 11))
    return b.d


def convnext() -> dict:
    b = B("ConvNeXt-T", "Liu và cộng sự, 2022. Khối: Conv 7×7 theo từng kênh, LayerNorm, 1×1 nở 4 lần, GELU, 1×1, rồi cộng đường tắt.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    b("conv", "Conv 4×4", "bước 4, LayerNorm", "56×56×96")
    for i, n in enumerate((3, 3, 9, 3)):
        s, c, g = 56 >> i, 96 << i, f"Giai đoạn {i + 1}"
        if i:
            b("pool", "Giảm mẫu", "LayerNorm, Conv 2×2, bước 2", f"{s}×{s}×{c}", None, g)
        b("block", f"Khối ConvNeXt ×{n}", "7×7 theo kênh, nở ×4", f"{s}×{s}×{c}", None, g)
    b("pool", "AvgPool toàn cục + LayerNorm", "", "768")
    b("output", "FC", "ImageNet", "1000 lớp")
    return b.d


def vit() -> dict:
    return block_model("ViT-B/16", start=[("input", "Ảnh đầu vào", "", "224×224×3"), ("conv", "Cắt mảnh 16×16", "Conv 16×16, bước 16", "196×768"), ("embed", "Thêm [CLS] + vị trí", "vector học được", "197×768")],
                       layers=12, width=768, heads=12, ffn=3072, seq="197", end=[("output", "MLP head trên [CLS]", "ImageNet", "1000 lớp")], note="Dosovitskiy và cộng sự, 2020. ViT-L/16: 24 khối, rộng 1024, 16 đầu.")


def swin() -> dict:
    b = B("Swin-T", "Attention trong cửa sổ 7×7; khối chẵn dịch cửa sổ để các vùng trao đổi với nhau. Mỗi giai đoạn giảm nửa kích thước, gấp đôi số kênh.")
    b("input", "Ảnh đầu vào", "", "224×224×3")
    b("conv", "Cắt mảnh 4×4", "Conv 4×4, bước 4", "56×56×96")
    for i, (n, h) in enumerate(((2, 3), (2, 6), (6, 12), (2, 24))):
        s, c, g = 56 >> i, 96 << i, f"Giai đoạn {i + 1}"
        if i:
            b("pool", "Patch merging", "ghép 2×2 mảnh", f"{s}×{s}×{c}", None, g)
        b("attn", f"Khối Swin ×{n}", f"W-MSA / SW-MSA, {h} đầu", f"{s}×{s}×{c}", None, g)
    b("pool", "AvgPool toàn cục", "", "768")
    b("output", "FC", "ImageNet", "1000 lớp")
    return b.d


def clip() -> dict:
    b = B("CLIP (ViT-B/32)", "Hai encoder học cho ảnh và câu mô tả đúng cặp nằm gần nhau. Phân loại không cần huấn luyện thêm: so ảnh với câu “a photo of a …”.")
    b("input", "Ảnh", "", "224×224×3", (0, 0), "", None)
    b("attn", "Encoder ảnh", "ViT-B/32, 12 khối", "768", (0, 1))
    i = b("fc", "Chiếu tuyến tính", "chuẩn hóa L2", "512", (0, 2))
    b("input", "Câu mô tả", "BPE", "≤ 77 token", (1, 0), "", None)
    b("attn", "Encoder chữ", "Transformer, 12 khối, 8 đầu", "512", (1, 1))
    t = b("fc", "Chiếu tuyến tính", "chuẩn hóa L2", "512", (1, 2))
    m = b("merge", "Ma trận tương đồng", "tích vô hướng × nhiệt độ", "N×N", (0, 4), "", [i, t])
    b("output", "Loss đối lập", "cross-entropy theo hàng và cột", "", (0, 5), "", m)
    return b.d


def diffusion() -> dict:
    b = B("Stable Diffusion 1.x", "Khuếch tán trong không gian nén. Khi tạo ảnh, bắt đầu từ nhiễu ngẫu nhiên và lặp U-Net khoảng 20–50 bước; encoder của VAE chỉ dùng khi huấn luyện hoặc sửa ảnh.")
    p = b("input", "Câu mô tả", "", "≤ 77 token", (0, 0), "", None)
    t = b("attn", "CLIP text encoder", "ViT-L/14", "77×768", (0, 1), "", p)
    z = b("input", "Nhiễu ngẫu nhiên", "z_T", "64×64×4", (1, 0), "", None)
    s = b("embed", "Bước thời gian t", "sin/cos + MLP", "1280", (2, 0), "", None)
    g = "Khử nhiễu, lặp T bước"
    d = b("conv", "U-Net: nhánh xuống", "ResBlock + cross-attention", "64 → 8, 320 → 1280 kênh", (1, 1), g, [z, t, s])
    m = b("attn", "U-Net: đáy", "ResBlock + cross-attention", "8×8×1280", (1, 2), g, d)
    u = b("up", "U-Net: nhánh lên", "ghép với nhánh xuống", "64×64×320", (1, 3), g, [m, d])
    e = b("other", "Bộ lập lịch", "bỏ phần nhiễu đoán được", "z_(t−1)", (1, 4), g, u)
    v = b("up", "VAE decoder", "phóng ×8", "", (1, 5), "", e)
    b("output", "Ảnh", "", "512×512×3", (1, 6), "", v)
    return b.d


def autoencoder(var: bool = False) -> dict:
    b = B("VAE" if var else "Autoencoder", "Ví dụ với ảnh MNIST trải phẳng. " + ("Loss = sai số dựng lại + KL giữa phân phối ẩn và N(0, I)." if var else "Loss = sai số giữa ảnh dựng lại và ảnh gốc."))
    b("input", "x", "", "784", (0, 0), "", None)
    b("fc", "FC", "ReLU", "400", (0, 1), "Encoder")
    if var:
        h = b.last
        m, s = b("fc", "μ", "FC", "20", (0, 2), "Encoder", h), b("fc", "log σ²", "FC", "20", (1, 2), "Encoder", h)
        e = b("input", "ε ~ N(0, I)", "", "20", (2, 2), "", None)
        b("merge", "z = μ + σ·ε", "", "20", (0, 3), "", [m, s, e])
    else:
        b("embed", "Mã nén z", "", "20", (0, 2), "")
    b("fc", "FC", "ReLU", "400", (0, 4), "Decoder")
    b("output", "x̂", "Sigmoid", "784", (0, 5), "Decoder")
    return b.d


def gan() -> dict:
    b = B("GAN (DCGAN)", "Generator cố đánh lừa Discriminator; hai mạng được huấn luyện luân phiên.")
    b("input", "Nhiễu z", "", "100", (0, 0), "", None)
    b("fc", "Chiếu và đổi hình", "", "4×4×1024", (0, 1), "Generator")
    for i, (s, c) in enumerate(((8, 512), (16, 256), (32, 128), (64, 3))):
        g = b("up", "ConvTranspose, bước 2", "Tanh" if c == 3 else "BN, ReLU", f"{s}×{s}×{c}", (0, 2 + i), "Generator")
    r = b("input", "Ảnh thật", "", "64×64×3", (2, 0), "", None)
    x = b("conv", "Conv, bước 2 ×4", "BN, LeakyReLU", "4×4×1024", (1, 1), "Discriminator", [r, g])
    b("output", "Thật hay giả", "Sigmoid", "1", (1, 2), "Discriminator", x)
    return b.d


def lstm() -> dict:
    b = B("Một ô LSTM", "σ: sigmoid, giá trị 0–1 làm cổng. c là bộ nhớ dài hạn, h là trạng thái ẩn đưa sang bước sau.")
    x = b("input", "[h(t−1), x(t)]", "ghép lại", "", (1, 0), "", None)
    c = b("input", "c(t−1)", "bộ nhớ cũ", "", (0, 0), "", None)
    f, i = b("fc", "Cổng quên f", "σ", "", (0, 1), "", x), b("fc", "Cổng vào i", "σ", "", (1, 1), "", x)
    n, o = b("fc", "Bộ nhớ đề xuất c̃", "tanh", "", (2, 1), "", x), b("fc", "Cổng ra o", "σ", "", (3, 1), "", x)
    m1, m2 = b("merge", "f × c(t−1)", "", "", (0, 2), "", [f, c]), b("merge", "i × c̃", "", "", (1, 2), "", [i, n])
    s = b("merge", "c(t) = f·c(t−1) + i·c̃", "bộ nhớ mới", "", (1, 3), "", [m1, m2])
    b("output", "h(t) = o × tanh(c(t))", "trạng thái ẩn mới", "", (2, 4), "", [s, o])
    return b.d


def seq2seq() -> dict:
    b = B("Seq2Seq có attention", "Encoder đọc câu nguồn; ở mỗi bước, decoder nhìn lại các trạng thái encoder theo trọng số attention.")
    b("input", "Câu nguồn", "token", "n", (0, 0), "", None)
    b("embed", "Embedding", "", "", (0, 1), "Encoder")
    h = b("block", "BiLSTM / BiGRU", "", "h1 … hn", (0, 2), "Encoder")
    b("input", "Token trước đó", "", "1", (1, 0), "", None)
    b("embed", "Embedding", "", "", (1, 1), "Decoder")
    s = b("block", "LSTM / GRU", "", "s(t)", (1, 2), "Decoder")
    a = b("attn", "Attention", "Bahdanau / Luong", "ngữ cảnh c(t)", (0, 4), "", [h, s])
    b("output", "FC + Softmax", "từ kế tiếp", "V", (1, 5), "", [a, s])
    return b.d


def cnn() -> dict:
    b = B("CNN phân loại ảnh (dạng tổng quát)", "Khung chung của một mạng tích chập; số lớp và số kênh thay đổi theo từng mô hình.")
    for x in (("input", "Ảnh đầu vào", "", "H×W×3"), ("conv", "Conv 3×3 + ReLU", "32 bộ lọc", "H×W×32"), ("pool", "MaxPool 2×2", "", "H/2×W/2×32"), ("conv", "Conv 3×3 + ReLU", "64 bộ lọc", "H/2×W/2×64"),
              ("pool", "MaxPool 2×2", "", "H/4×W/4×64"), ("fc", "Trải phẳng + FC", "ReLU", "128"), ("output", "FC + Softmax", "", "K lớp")):
        b(*x)
    return b.d


# ------------------------------------------------------------ names
_n = r"[\s\-_]*"
_NAMES: list[tuple[str, str, Callable[[re.Match], dict]]] = [
    ("YOLOv1, v3, v5, v8, v9c, v10, YOLO11, YOLO12 (kèm cỡ n/s/m/l/x)", rf"yolo{_n}v?{_n}(?P<v>1[0-3]|[1-9])?(?:{_n}(?P<s>[nsmlxbcet])(?!\w))?u?", lambda m: _yolo(m)),
    ("Mask R-CNN", rf"mask{_n}r{_n}cnn", lambda m: faster_rcnn(True)), ("Faster R-CNN", rf"faster{_n}r{_n}cnn", lambda m: faster_rcnn()), ("DETR", r"detr", lambda m: detr()),
    ("ResNet-18/34/50/101/152", rf"res{_n}net{_n}(?P<d>\d+)?", lambda m: _sized(m, resnet, 50)), ("VGG-11/13/16/19", rf"vgg{_n}(?:net)?{_n}(?P<d>\d+)?", lambda m: _sized(m, vgg, 16)),
    ("LeNet-5", rf"lenet{_n}5?", lambda m: lenet()), ("AlexNet", r"alexnet", lambda m: alexnet()), ("MobileNetV2", rf"mobilenet{_n}(?:v{_n}(?P<d>\d))?", lambda m: _only(m, "2", mobilenet)),
    ("EfficientNet-B0", rf"efficientnet{_n}(?:b{_n}(?P<d>\d))?", lambda m: _only(m, "0", efficientnet)), ("DenseNet-121", rf"densenet{_n}(?P<d>\d+)?", lambda m: _only(m, "121", densenet)),
    ("Khối Inception", r"inception|googlenet", lambda m: inception()), ("U-Net", rf"u{_n}net", lambda m: unet()), ("Swin", r"swin", lambda m: swin()),
    ("ViT", r"vit|vision transformer", lambda m: vit()), ("CLIP", r"clip", lambda m: clip()), ("BERT base/large", rf"bert{_n}(?P<l>large)?", lambda m: bert(bool(m["l"]))),
    ("GPT-2", rf"gpt{_n}(?P<d>\d(?:\.\d)?)?", lambda m: _only(m, "2", gpt2)), ("LLaMA 3", rf"llama{_n}(?P<d>\d(?:\.\d)?)?", lambda m: _only(m, "3", llama)),
    ("Qwen3", rf"qwen{_n}(?P<d>\d(?:\.\d)?)?", lambda m: _only(m, "3", qwen3)), ("Mixtral", r"mixtral", lambda m: mistral(True)), ("Mistral 7B", r"mistral", lambda m: mistral()),
    ("Whisper tiny/base/small/medium/large", rf"whisper{_n}(?P<l>tiny|base|small|medium|large)?", lambda m: whisper(m["l"] or "")), ("T5", r"t5", lambda m: t5()),
    ("Mamba", rf"mamba{_n}(?P<d>\d)?", lambda m: _only(m, "1", mamba)), ("ConvNeXt", rf"convnext{_n}(?:v{_n}(?P<d>\d))?", lambda m: _only(m, "1", convnext)),
    ("Stable Diffusion", r"stable diffusion|latent diffusion", lambda m: diffusion()), ("VAE", r"vae|variational auto ?encoder", lambda m: autoencoder(True)), ("Autoencoder", r"auto ?encoder", lambda m: autoencoder()),
    ("GAN", r"dcgan|gan", lambda m: gan()), ("LSTM", r"lstm", lambda m: lstm()), ("Seq2Seq có attention", rf"seq{_n}2{_n}seq", lambda m: seq2seq()), ("Transformer", r"transformers?", lambda m: transformer()), ("CNN tổng quát", r"cnn|convnet", lambda m: cnn()),
]


def _yolo(m: re.Match) -> dict | None:
    v, s = m["v"] or "8", (m["s"] or "").lower()
    return yolo1() if v == "1" else yolo(v, s) if v in YOLO and (not s or s in YOLO[v].get("scales", {})) else None


def _sized(m: re.Match, fn: Callable[[int], dict], usual: int) -> dict | None:
    try:
        return fn(int(m["d"] or usual))
    except KeyError:
        return None


def _only(m: re.Match, have: str, fn: Callable[[], dict]) -> dict | None:
    return fn() if m["d"] in (None, have) else None


def names() -> list[str]:
    return [n for n, _, _ in _NAMES]


_COMPILED = [(re.compile(rf"(?i)(?<![\w]){rx}(?![\w])"), fn) for _, rx, fn in _NAMES]


def find(text: str) -> tuple[str, dict | None] | None:
    """(name as written, diagram) of the first known model named in the text; the diagram is None for a version not on file (YOLOv9, GPT-4)."""
    t = unicodedata.normalize("NFC", text or "")
    hit = None
    for rx, fn in _COMPILED:
        m = rx.search(t)
        if m and (hit is None or m.start() < hit[0]):
            hit = (m.start(), m, fn)
    return (hit[1][0].strip(), hit[2](hit[1])) if hit else None
