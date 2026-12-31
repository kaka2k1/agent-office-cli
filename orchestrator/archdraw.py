"""Diagrams of model architectures: lay the blocks out on a grid, route the arrows around them, write SVG or PNG.

A diagram is a plain dict, whatever it came from (arch_library.py, a model file read by arch_read.py, a model's JSON answer):
    {"title", "note", "nodes": [{"id", "kind", "name", "sub", "out", "at": [column, row], "group"}], "edges": [[from, to]]}
``at`` is optional: without it blocks are placed from the edges. Everything is drawn by this file, so words and numbers are exact.
"""
from __future__ import annotations

import functools
import heapq
import io
import re
import time
from html import escape
from typing import Any

MAX_NODES, MAX_EDGES = 90, 220
KINDS = {  # fill, border, legend
    "input": ("#E8EEF6", "#5B7089", "Đầu vào"), "output": ("#FBE3E0", "#B4483C", "Đầu ra"),
    "conv": ("#DCE9FB", "#2F6DB5", "Tích chập"), "block": ("#D8F0EA", "#1F8A74", "Khối lặp"),
    "attn": ("#FCE8CF", "#B9701A", "Attention"), "norm": ("#F0EEF7", "#7A6CA8", "Chuẩn hóa"),
    "pool": ("#EAF3D6", "#66862A", "Gộp / giảm mẫu"), "up": ("#E3F4FB", "#2A87A8", "Tăng mẫu"),
    "merge": ("#FFF6CC", "#9A7D0A", "Ghép / cộng"), "fc": ("#EFE0F6", "#83479E", "Kết nối đầy đủ"),
    "embed": ("#FBE2EE", "#AF4278", "Embedding"), "other": ("#EEEEEE", "#6A6A6A", "Khác"),
}
INK, FAINT, LINE = "#1D2530", "#5A6675", "#4A5666"
# DejaVu first: Noto Sans has no arrows (→)
FONTS = {False: ("DejaVuSans.ttf", "NotoSans-Regular.ttf", "LiberationSans-Regular.ttf", "arial.ttf", "Arial.ttf"),
         True: ("DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf")}
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff\ufffe\uffff\ud800-\udfff]")


class ArchError(ValueError):
    """What is wrong with a diagram, in words for the person."""


def _text(v: Any, limit: int) -> str:
    s = " ".join(_CTRL.sub(" ", str(v if v is not None else "")).split())
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"

ROUTE_SECONDS = 4.0       # of processor time: an ordinary diagram needs well under one


def clean(spec: Any) -> dict:
    """A checked copy: known kinds, short texts, edges between blocks that exist. Never trusts the caller."""
    if not isinstance(spec, dict) or not isinstance(spec.get("nodes"), list) or not spec["nodes"]:
        raise ArchError("Không có khối nào để vẽ.")
    if len(spec["nodes"]) > MAX_NODES:
        raise ArchError(f"Sơ đồ có {len(spec['nodes'])} khối, tối đa {MAX_NODES}.")
    nodes, seen = [], set()
    for i, n in enumerate(spec["nodes"]):
        n = n if isinstance(n, dict) else {"name": n}
        nid = _text(n.get("id", i), 60)
        if not nid or nid in seen:
            raise ArchError(f"Mã khối bị trùng hoặc trống: {nid!r}")
        seen.add(nid)
        at = n.get("at")
        ok = isinstance(at, (list, tuple)) and len(at) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 60 for v in at)
        kind = n.get("kind") if isinstance(n.get("kind"), str) and n.get("kind") in KINDS else "other"
        nodes.append({"id": nid, "kind": kind, "name": _text(n.get("name") or nid, 40), "sub": _text(n.get("sub"), 46), "out": _text(n.get("out"), 40),
                      "group": _text(n.get("group"), 50), "at": tuple(at) if ok else None})
    if any(n["at"] is None for n in nodes) or len({n["at"] for n in nodes}) < len(nodes):
        for n in nodes:
            n["at"] = None
    edges: list[tuple[str, str]] = []
    raw = spec.get("edges")
    if raw is None:
        raw = [[a["id"], b["id"]] for a, b in zip(nodes, nodes[1:])]
    if not isinstance(raw, list) or len(raw) > MAX_EDGES:
        raise ArchError("Danh sách mũi tên không hợp lệ.")
    for e in raw:
        if isinstance(e, dict):
            e = [e.get("from"), e.get("to")]
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            a, b = _text(e[0], 60), _text(e[1], 60)
            if a in seen and b in seen and a != b and (a, b) not in edges:
                edges.append((a, b))
    return {"title": _text(spec.get("title") or "Kiến trúc mô hình", 90), "note": _text(spec.get("note"), 300), "nodes": nodes, "edges": edges}


# ------------------------------------------------------------ letters
@functools.lru_cache(maxsize=64)
def _font(size: int, bold: bool):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for name in FONTS[bold]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None


def width(text: str, size: int, bold: bool = False) -> float:
    f = _font(size, bold)
    return f.getlength(text) if f else len(text) * size * (0.62 if bold else 0.57)


# ------------------------------------------------------------ places
def place(nodes: list[dict], edges: list[tuple[str, str]], tall: int = 12) -> None:
    """Give every block a [column, row]: rank = longest way from a start; long models continue in the next columns."""
    if all(n["at"] is not None for n in nodes):
        return
    order = {n["id"]: i for i, n in enumerate(nodes)}
    ahead = [(a, b) for a, b in edges if order[a] < order[b]] if any(order[a] < order[b] for a, b in edges) else edges
    into: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for a, b in ahead:
        into[b].append(a)
    rank: dict[str, int] = {}
    for n in nodes:                     # listed in order, so sources are ranked first
        rank[n["id"]] = max((rank[a] + 1 for a in into[n["id"]] if a in rank), default=0)
    rows: dict[int, list[str]] = {}
    for n in nodes:
        rows.setdefault(rank[n["id"]], []).append(n["id"])
    spot: dict[str, float] = {}
    for r in sorted(rows):              # keep a block under its sources
        want = sorted(rows[r], key=lambda i: (sum(spot[a] for a in into[i] if a in spot) / max(1, len(into[i])), order[i]))
        free = 0
        for i in want:
            at = max(free, round(min((spot[a] for a in into[i] if a in spot), default=0)))
            spot[i], free = at, at + 1
    wide: list[int] = []
    for start in range(0, max(rows) + 1, tall):
        wide.append(max((int(spot[i]) + 1 for r in range(start, start + tall) for i in rows.get(r, [])), default=1))
    for n in nodes:
        part, row = divmod(rank[n["id"]], tall)
        n["at"] = (sum(wide[:part]) + int(spot[n["id"]]), row)


# ------------------------------------------------------------ layout and arrows
LANES_X, LANES_Y, STEP, STEP_Y = 5, 3, 11, 8


def layout(spec: dict) -> dict:
    """Pixel boxes, group frames and arrow paths of a cleaned diagram."""
    s = clean(spec)
    nodes, edges = s["nodes"], s["edges"]
    place(nodes, edges)
    cols, rows = sorted({n["at"][0] for n in nodes}), sorted({n["at"][1] for n in nodes})
    for n in nodes:                     # empty columns and rows take no room
        n["c"], n["r"] = cols.index(n["at"][0]), rows.index(n["at"][1])
        n["w"] = max(74, width(n["name"], 14, True), width(n["sub"], 11), width(n["out"], 11)) + 24
        n["h"] = 32 + 15 * bool(n["sub"]) + 15 * bool(n["out"])
    cw = [max(n["w"] for n in nodes if n["c"] == c) for c in range(len(cols))]
    rh = [max(n["h"] for n in nodes if n["r"] == r) for r in range(len(rows))]
    grouped = any(n["group"] for n in nodes)
    gx, gy = (LANES_X + 1) * STEP + (16 if grouped else 0), (LANES_Y + 1) * STEP_Y + (10 if grouped else 0)
    top = 62
    x0 = [gx + sum(cw[:c]) + gx * c for c in range(len(cols) + 1)]
    y0 = [top + gy + sum(rh[:r]) + gy * r for r in range(len(rows) + 1)]
    for n in nodes:
        cx, cy = x0[n["c"]] + cw[n["c"]] / 2, y0[n["r"]] + rh[n["r"]] / 2
        n["w"] = cw[n["c"]] if n["kind"] != "merge" else n["w"]
        n["x"], n["y"], n["cx"], n["cy"] = cx - n["w"] / 2, cy - n["h"] / 2, cx, cy
    xs = sorted({x0[c] + cw[c] / 2 for c in range(len(cols))} | {x0[c] - gx / 2 + (k - LANES_X // 2) * STEP for c in range(len(cols) + 1) for k in range(LANES_X)})
    ys = sorted({y0[r] + rh[r] / 2 + d for r in range(len(rows)) for d in (-9, 0, 9)} | {y0[r] - gy / 2 + (k - LANES_Y // 2) * STEP_Y for r in range(len(rows) + 1) for k in range(LANES_Y)})
    paths = _route(nodes, edges, xs, ys)
    groups = []
    for g in dict.fromkeys(n["group"] for n in nodes if n["group"]):
        m = [n for n in nodes if n["group"] == g]
        a, b, c, d = min(n["x"] for n in m) - 12, min(n["y"] for n in m) - 22, max(n["x"] + n["w"] for n in m) + 12, max(n["y"] + n["h"] for n in m) + 10
        c = max(c, a + width(g, 12, True) + 20)
        if not any(n["group"] != g and a < n["cx"] < c and b < n["cy"] < d for n in nodes):
            groups.append({"name": g, "x": a, "y": b, "w": c - a, "h": d - b})
    legend = [k for k in KINDS if any(n["kind"] == k for n in nodes)]
    dx = 24 - min([n["x"] for n in nodes] + [g["x"] for g in groups] + [p[0] for path in paths for p in path])     # no empty lanes around the picture
    dy = 62 - min([n["y"] for n in nodes] + [g["y"] - 8 for g in groups] + [p[1] for path in paths for p in path])
    for n in nodes:
        n["x"], n["y"], n["cx"], n["cy"] = n["x"] + dx, n["y"] + dy, n["cx"] + dx, n["cy"] + dy
    for g in groups:
        g["x"], g["y"] = g["x"] + dx, g["y"] + dy
    paths = [[(x + dx, y + dy) for x, y in path] for path in paths]
    right = max([n["x"] + n["w"] + 24 for n in nodes] + [g["x"] + g["w"] + 24 for g in groups] + [p[0] + 24 for path in paths for p in path])
    low = max([n["y"] + n["h"] for n in nodes] + [g["y"] + g["h"] for g in groups] + [p[1] for path in paths for p in path])
    lx, ly, spots = 20.0, low + 24, []
    W = max(right, 20 + width(s["title"], 20, True) + 20, 420)
    for k in legend:
        w = 22 + width(KINDS[k][2], 11) + 18
        if lx + w > W - 10:
            lx, ly = 20.0, ly + 20
        spots.append((k, lx, ly))
        lx += w
    notes, line = [], ""
    for word in s["note"].split():
        if line and width(line + " " + word, 11) > W - 40:
            notes, line = [*notes, line], word
        else:
            line = f"{line} {word}".strip()
    notes += [line] if line else []
    return {"title": s["title"], "notes": notes, "nodes": nodes, "edges": edges, "groups": groups, "paths": paths, "legend": spots,
            "w": round(W), "h": round(ly + 26 + 17 * len(notes) + 8)}


def _route(nodes: list[dict], edges: list[tuple[str, str]], xs: list[float], ys: list[float]) -> list[list[tuple[float, float]]]:
    """Right-angled ways along the free lanes: short, few bends, not on top of an arrow that has other ends."""
    by = {n["id"]: n for n in nodes}
    X, Y = {x: i for i, x in enumerate(xs)}, {y: i for i, y in enumerate(ys)}
    owner: dict[tuple[int, int], str] = {}
    for n in nodes:
        for i, x in enumerate(xs):
            if n["x"] - 4 < x < n["x"] + n["w"] + 4:
                for j, y in enumerate(ys):
                    if n["y"] - 4 < y < n["y"] + n["h"] + 4:
                        owner[i, j] = n["id"]
    used: dict[tuple, set[tuple[str, str]]] = {}
    spots: dict[tuple[int, int], set[tuple[str, str]]] = {}
    out: dict[tuple[str, str], list[tuple[float, float]]] = {}
    size = lambda e: abs(by[e[0]]["c"] - by[e[1]]["c"]) * 3 + abs(by[e[0]]["r"] - by[e[1]]["r"])
    t0 = time.thread_time()
    for e in sorted(edges, key=size):
        if time.thread_time() - t0 > ROUTE_SECONDS:
            raise ArchError(f"Sơ đồ có quá nhiều mũi tên đan nhau ({len(edges)}) nên không vẽ rõ được. Hãy gộp bớt khối.")
        a, b = by[e[0]], by[e[1]]
        start, goal = (X[a["cx"]], Y[a["cy"]]), (X[b["cx"]], Y[b["cy"]])
        best: dict[tuple, float] = {(*start, 0): 0.0}
        prev: dict[tuple, tuple] = {}
        heap = [(0.0, 0.0, (*start, 0))]
        end = None
        while heap:
            _, cost, at = heapq.heappop(heap)
            if cost > best.get(at, 1e18):
                continue
            i, j, d = at
            if (i, j) == goal:
                end = at
                break
            for nd, di, dj in ((1, 1, 0), (2, -1, 0), (3, 0, 1), (4, 0, -1)):
                p, q = i + di, j + dj
                if not (0 <= p < len(xs) and 0 <= q < len(ys)) or (d and nd != d and (nd + 1) // 2 == (d + 1) // 2):
                    continue
                if owner.get((p, q)) not in (None, e[0], e[1]):
                    continue
                step = abs(xs[p] - xs[i]) + abs(ys[q] - ys[j])
                c = cost + step + (45 if d and nd != d else 0) + (30 if not d and dj < 0 else 0)
                seg = (min(i, p), min(j, q), di != 0)
                others = used.get(seg, ())
                if any(o[0] != e[0] and o[1] != e[1] for o in others):
                    c += 400
                elif any(o[0] != e[0] for o in others):     # two sources of one block: apart when there is room
                    c += 25 + step
                elif others:
                    c -= step * 0.4
                if any(o[0] != e[0] and o[1] != e[1] for o in spots.get((p, q), ())):
                    c += 18
                if c < best.get((p, q, nd), 1e18):
                    best[p, q, nd], prev[p, q, nd] = c, at
                    heapq.heappush(heap, (c + abs(xs[p] - b["cx"]) * 0.6 + abs(ys[q] - b["cy"]) * 0.6, c, (p, q, nd)))
        if end is None:
            continue
        walk = [end]
        while walk[-1] in prev:
            walk.append(prev[walk[-1]])
        walk.reverse()
        for u, v in zip(walk, walk[1:]):
            used.setdefault((min(u[0], v[0]), min(u[1], v[1]), u[1] == v[1]), set()).add(e)
        for u in walk:
            spots.setdefault((u[0], u[1]), set()).add(e)
        pts = _clip([(xs[i], ys[j]) for i, j, _ in walk], a, b)
        if len(pts) > 1:
            out[e] = pts
    return [out[e] for e in edges if e in out]


def _clip(pts: list[tuple[float, float]], a: dict, b: dict) -> list[tuple[float, float]]:
    """Cut the parts inside the two boxes away and drop points on a straight line."""
    def inside(p, n):
        return n["x"] <= p[0] <= n["x"] + n["w"] and n["y"] <= p[1] <= n["y"] + n["h"]

    def border(p, q, n):
        if p[0] == q[0]:
            return (p[0], n["y"] if q[1] < p[1] else n["y"] + n["h"])
        return (n["x"] if q[0] < p[0] else n["x"] + n["w"], p[1])
    k = max((i for i, p in enumerate(pts) if inside(p, a)), default=0)
    if k + 1 < len(pts):
        pts = [border(pts[k], pts[k + 1], a), *pts[k + 1:]]
    k = min((i for i, p in enumerate(pts) if i and inside(p, b)), default=len(pts) - 1)
    pts = [*pts[:k], border(pts[k], pts[k - 1], b)]
    out: list[tuple[float, float]] = []
    for p in pts:
        if out and out[-1] == p:
            continue
        if len(out) > 1 and (out[-2][0] == out[-1][0] == p[0] or out[-2][1] == out[-1][1] == p[1]):
            out.pop()
        out.append(p)
    return out


def _lines(n: dict) -> list[tuple[str, float, int, bool, str]]:
    """(text, baseline middle y, size, bold, colour) of a block."""
    parts = [(n["name"], 14, True, INK)] + [(n["sub"], 11, False, FAINT)] * bool(n["sub"]) + [(n["out"], 11, False, KINDS[n["kind"]][1])] * bool(n["out"])
    y = n["cy"] - 15 * (len(parts) - 1) / 2
    return [(t, y + 15 * i, size, bold, colour) for i, (t, size, bold, colour) in enumerate(parts)]


# ------------------------------------------------------------ files
def svg(spec: dict) -> str:
    d = layout(spec)
    f = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {d["w"]} {d["h"]}" width="{d["w"]}" height="{d["h"]}" font-family="Noto Sans, DejaVu Sans, Arial, sans-serif">',
         f'<title>{escape(d["title"])}</title><rect width="100%" height="100%" fill="#fff"/>',
         f'<defs><marker id="a" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="8" markerHeight="8" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0.6L8 4L0 7.4z" fill="{LINE}"/></marker></defs>',
         f'<text x="20" y="36" font-size="20" font-weight="700" fill="{INK}">{escape(d["title"])}</text>']
    for g in d["groups"]:
        o.append(f'<rect x="{f(g["x"])}" y="{f(g["y"])}" width="{f(g["w"])}" height="{f(g["h"])}" rx="10" fill="#F7F9FB" stroke="#C6CFDA" stroke-dasharray="5 4"/>')
    for p in d["paths"]:
        o.append(f'<path d="M{" L".join(f(x) + " " + f(y) for x, y in p)}" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-linejoin="round" marker-end="url(#a)"/>')
    for g in d["groups"]:
        o.append(f'<rect x="{f(g["x"] + 8)}" y="{f(g["y"] - 8)}" width="{f(width(g["name"], 12, True) + 10)}" height="17" rx="4" fill="#E4EAF1"/><text x="{f(g["x"] + 13)}" y="{f(g["y"] + 5)}" font-size="12" font-weight="700" fill="{FAINT}">{escape(g["name"])}</text>')
    for n in d["nodes"]:
        fill, edge, _ = KINDS[n["kind"]]
        o.append(f'<rect x="{f(n["x"])}" y="{f(n["y"])}" width="{f(n["w"])}" height="{f(n["h"])}" rx="{16 if n["kind"] == "merge" else 7}" fill="{fill}" stroke="{edge}" stroke-width="1.4"/>')
        o += [f'<text x="{f(n["cx"])}" y="{f(y)}" dy="0.36em" text-anchor="middle" font-size="{size}"{" font-weight=" + chr(34) + "700" + chr(34) if bold else ""} fill="{c}">{escape(t)}</text>' for t, y, size, bold, c in _lines(n)]
    for k, x, y in d["legend"]:
        o.append(f'<rect x="{f(x)}" y="{f(y)}" width="14" height="14" rx="3" fill="{KINDS[k][0]}" stroke="{KINDS[k][1]}"/><text x="{f(x + 20)}" y="{f(y + 11)}" font-size="11" fill="{FAINT}">{KINDS[k][2]}</text>')
    y = (d["legend"][-1][2] if d["legend"] else d["h"] - 40) + 36
    for i, t in enumerate(d["notes"]):
        o.append(f'<text x="20" y="{f(y + 17 * i)}" font-size="11" fill="{FAINT}">{escape(t)}</text>')
    return "\n".join(o) + "\n</svg>\n"


def png(spec: dict, scale: float = 2.0, max_side: int = 6000) -> bytes:
    """The same picture as PNG (needs Pillow)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ArchError("Cần thư viện Pillow để xuất PNG; vẫn xuất được SVG.") from exc
    d = layout(spec)
    k = min(scale, max_side / max(d["w"], d["h"]))
    im = Image.new("RGB", (round(d["w"] * k), round(d["h"] * k)), "#fff")
    q = ImageDraw.Draw(im)
    z = lambda *v: [x * k for x in v]

    def write(x, y, t, size, bold, colour, anchor):
        q.text((x * k, y * k), t, font=_font(max(6, round(size * k)), bold), fill=colour, anchor=anchor if _font(12, False) else None)
    write(20, 29, d["title"], 20, True, INK, "lm")
    lw = max(1, round(1.4 * k))
    for g in d["groups"]:
        q.rounded_rectangle(z(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]), 10 * k, fill="#F7F9FB", outline="#C6CFDA", width=max(1, round(k)))
    for p in d["paths"]:
        (x1, y1), (x2, y2) = p[-2], p[-1]
        ux, uy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        q.line([(x * k, y * k) for x, y in [*p[:-1], (x2 - 5 * ux, y2 - 5 * uy)]], fill=LINE, width=lw, joint="curve")
        q.polygon([(x2 * k, y2 * k), ((x2 - 8 * ux + 3.6 * uy) * k, (y2 - 8 * uy + 3.6 * ux) * k), ((x2 - 8 * ux - 3.6 * uy) * k, (y2 - 8 * uy - 3.6 * ux) * k)], fill=LINE)
    for g in d["groups"]:
        q.rounded_rectangle(z(g["x"] + 8, g["y"] - 8, g["x"] + 18 + width(g["name"], 12, True), g["y"] + 9), 4 * k, fill="#E4EAF1")
        write(g["x"] + 13, g["y"] + 0.5, g["name"], 12, True, FAINT, "lm")
    for n in d["nodes"]:
        fill, edge, _ = KINDS[n["kind"]]
        q.rounded_rectangle(z(n["x"], n["y"], n["x"] + n["w"], n["y"] + n["h"]), (16 if n["kind"] == "merge" else 7) * k, fill=fill, outline=edge, width=lw)
        for t, y, size, bold, c in _lines(n):
            write(n["cx"], y, t, size, bold, c, "mm")
    for kind, x, y in d["legend"]:
        q.rounded_rectangle(z(x, y, x + 14, y + 14), 3 * k, fill=KINDS[kind][0], outline=KINDS[kind][1], width=max(1, round(k)))
        write(x + 20, y + 7, KINDS[kind][2], 11, False, FAINT, "lm")
    y = (d["legend"][-1][2] if d["legend"] else d["h"] - 40) + 32
    for i, t in enumerate(d["notes"]):
        write(20, y + 17 * i, t, 11, False, FAINT, "lm")
    b = io.BytesIO()
    im.quantize(128, dither=Image.Dither.NONE).save(b, "PNG", optimize=True)
    return b.getvalue()
