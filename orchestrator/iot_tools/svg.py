"""Tiny pure-Python SVG builder for IoT diagrams: text measuring/wrapping, label placement without overlaps,
orthogonal channel routing between columns, legends. No dependencies; output is plain, self-contained SVG
(viewBox, <title>/<desc>, no external references, no scripts)."""
from __future__ import annotations

import re
from typing import Iterable

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
INK = "#1a202c"
MUTED = "#4a5568"
GRID = "#e2e8f0"
BG = "#ffffff"
SERIES = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280", "#0987a0", "#975a16", "#718096"]

_NARROW = set("iljI.,:;|!'`()[]{}/ ")
_MED = set("frtJ-\"*")
_WIDE = set("mwMW@%")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def esc(s: object) -> str:
    """XML-escape text/attribute values and drop characters illegal in XML 1.0."""
    t = _CTRL.sub("", str(s))
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def char_w(c: str) -> float:
    if c in _NARROW:
        return 0.30
    if c in _MED:
        return 0.38
    if c in _WIDE:
        return 0.86
    if c.isdigit():
        return 0.58
    if ord(c) >= 0x2E80:
        return 1.0
    if c.isupper():
        return 0.70
    return 0.57 if ord(c) > 127 else 0.54


def text_w(s: str, size: float = 12, bold: bool = False) -> float:
    """Conservative (slightly over-) estimate of rendered width in px for a sans-serif font."""
    return sum(char_w(c) for c in str(s)) * size * (1.07 if bold else 1.0) * 1.03


def wrap(s: str, max_w: float, size: float = 12, bold: bool = False) -> list[str]:
    """Greedy word wrap to max_w px; hard-breaks words longer than max_w."""
    out: list[str] = []
    for para in str(s).split("\n"):
        cur = ""
        for word in para.split():
            while text_w(word, size, bold) > max_w and len(word) > 1:
                k = len(word)
                while k > 1 and text_w(word[:k] + "-", size, bold) > max_w:
                    k -= 1
                if cur:
                    out.append(cur)
                    cur = ""
                out.append(word[:k] + "-")
                word = word[k:]
            trial = f"{cur} {word}".strip()
            if cur and text_w(trial, size, bold) > max_w:
                out.append(cur)
                cur = word
            else:
                cur = trial
        out.append(cur)
    return out or [""]


def fmt(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


class Canvas:
    """Accumulates SVG elements; `render(w, h)` produces the document."""

    def __init__(self, title: str, desc: str = ""):
        self.title, self.desc = title, desc
        self.items: list[str] = []
        self.defs: list[str] = []
        self._markers: dict[str, str] = {}

    # -- primitives
    def raw(self, s: str) -> None:
        self.items.append(s)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0, dash: str | None = None,
             opacity: float | None = None, extra: str = "") -> None:
        a = f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}"'
        if rx:
            a += f' rx="{fmt(rx)}"'
        a += f' fill="{fill}" stroke="{stroke}" stroke-width="{fmt(sw)}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' opacity="{opacity}"'
        self.items.append(a + (" " + extra if extra else "") + "/>")

    def line(self, x1, y1, x2, y2, stroke=MUTED, sw=1.0, dash: str | None = None, opacity: float | None = None) -> None:
        a = (f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" stroke="{stroke}" '
             f'stroke-width="{fmt(sw)}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' opacity="{opacity}"'
        self.items.append(a + "/>")

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=1.0, opacity: float | None = None, extra: str = "") -> None:
        a = f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{fmt(sw)}"'
        if opacity is not None:
            a += f' opacity="{opacity}"'
        self.items.append(a + (" " + extra if extra else "") + "/>")

    def marker(self, color: str) -> str:
        mid = "arr" + re.sub(r"[^0-9a-zA-Z]", "", color)
        if mid not in self._markers:
            self._markers[mid] = (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                                  f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
        return mid

    def poly(self, pts: list[tuple[float, float]], stroke=MUTED, sw=1.5, dash: str | None = None,
             arrow: bool = False, opacity: float | None = None, round_corners: float = 0) -> None:
        if round_corners and len(pts) > 2:
            d = _rounded_path(pts, round_corners)
            tag = f'<path d="{d}"'
        else:
            tag = f'<polyline points="{" ".join(fmt(x) + "," + fmt(y) for x, y in pts)}"'
        a = f'{tag} fill="none" stroke="{stroke}" stroke-width="{fmt(sw)}" stroke-linejoin="round" stroke-linecap="round"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' opacity="{opacity}"'
        if arrow:
            a += f' marker-end="url(#{self.marker(stroke)})"'
        self.items.append(a + "/>")

    def text(self, x, y, s, size=12, anchor="start", weight="normal", fill=INK, italic=False,
             baseline: str | None = None, rotate: float | None = None) -> None:
        """One line of text. y is the baseline unless `baseline` is given (e.g. 'middle')."""
        a = (f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{fmt(size)}" text-anchor="{anchor}" fill="{fill}"')
        if weight != "normal":
            a += f' font-weight="{weight}"'
        if italic:
            a += ' font-style="italic"'
        if baseline:
            a += f' dominant-baseline="{baseline}"'
        if rotate is not None:
            a += f' transform="rotate({fmt(rotate)} {fmt(x)} {fmt(y)})"'
        self.items.append(a + f">{esc(s)}</text>")

    def lines(self, x, y, lines: Iterable[str], size=12, anchor="start", weight="normal", fill=INK,
              lh: float | None = None) -> float:
        """Several text lines (separate <text> elements); returns total height. y = top of first line."""
        lh = lh or size * 1.25
        lines = list(lines)
        for i, ln in enumerate(lines):
            self.text(x, y + size * 0.95 + i * lh, ln, size, anchor, weight, fill)
        return len(lines) * lh

    def label(self, cx, cy, s, size=11, fill=INK, bg=BG, color_border: str | None = None, pad=3) -> tuple[float, float, float, float]:
        """Text with an opaque backing box centred on (cx, cy). Returns the box (x0,y0,x1,y1)."""
        w, h = text_w(s, size) + 2 * pad, size * 1.2 + 2 * pad
        x0, y0 = cx - w / 2, cy - h / 2
        self.rect(x0, y0, w, h, bg, color_border or "none", 0.8, rx=3, opacity=0.95)
        self.text(cx, cy + size * 0.35, s, size, "middle", fill=fill)
        return (x0, y0, x0 + w, y0 + h)

    def render(self, w: float, h: float) -> str:
        w, h = max(40, w), max(40, h)
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fmt(w)} {fmt(h)}" width="{fmt(w)}" '
                f'height="{fmt(h)}" font-family="{esc(FONT)}" role="img">\n')
        head += f"<title>{esc(self.title)}</title>\n"
        if self.desc:
            head += f"<desc>{esc(self.desc)}</desc>\n"
        if self._markers or self.defs:
            head += "<defs>" + "".join(self._markers.values()) + "".join(self.defs) + "</defs>\n"
        head += f'<rect x="0" y="0" width="{fmt(w)}" height="{fmt(h)}" fill="{BG}"/>\n'
        return head + "\n".join(self.items) + "\n</svg>\n"


def _rounded_path(pts: list[tuple[float, float]], r: float) -> str:
    d = f"M{fmt(pts[0][0])},{fmt(pts[0][1])}"
    for i in range(1, len(pts) - 1):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        l1 = abs(x1 - x0) + abs(y1 - y0)
        l2 = abs(x2 - x1) + abs(y2 - y1)
        rr = min(r, l1 / 2, l2 / 2)
        if rr <= 0:
            d += f" L{fmt(x1)},{fmt(y1)}"
            continue
        ax = x1 - (x1 - x0) / l1 * rr if l1 else x1
        ay = y1 - (y1 - y0) / l1 * rr if l1 else y1
        bx = x1 + (x2 - x1) / l2 * rr if l2 else x1
        by = y1 + (y2 - y1) / l2 * rr if l2 else y1
        d += f" L{fmt(ax)},{fmt(ay)} Q{fmt(x1)},{fmt(y1)} {fmt(bx)},{fmt(by)}"
    return d + f" L{fmt(pts[-1][0])},{fmt(pts[-1][1])}"


# ----------------------------------------------------------------------------- label placement
Rect = tuple[float, float, float, float]


def _overlap(a: Rect, b: Rect, pad: float = 0) -> bool:
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


def _seg_hits(rect: Rect, p: tuple[float, float], q: tuple[float, float]) -> bool:
    x0, x1 = sorted((p[0], q[0]))
    y0, y1 = sorted((p[1], q[1]))
    return x0 <= rect[2] and x1 >= rect[0] and y0 <= rect[3] and y1 >= rect[1]


class Placer:
    """Keeps occupied rectangles (nodes, other labels) and finds a free spot for a new label."""

    def __init__(self) -> None:
        self.rects: list[Rect] = []

    def block(self, r: Rect) -> None:
        self.rects.append(r)

    def free(self, r: Rect) -> bool:
        return not any(_overlap(r, o, 1.5) for o in self.rects)

    def place_on_path(self, pts: list[tuple[float, float]], w: float, h: float,
                      foreign: list[list[tuple[float, float]]] | None = None) -> Rect:
        """Pick a label rectangle (w x h) along polyline `pts`: free of other labels/nodes, preferring long
        segments and few crossings with other polylines. Always returns a rect (min-overlap fallback)."""
        segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        segs.sort(key=lambda s: -(abs(s[0][0] - s[1][0]) + abs(s[0][1] - s[1][1])))
        cands: list[tuple[float, Rect]] = []
        for si, (p, q) in enumerate(segs):
            horiz = abs(p[1] - q[1]) < 1e-6
            ln = abs(p[0] - q[0]) + abs(p[1] - q[1])
            for t in (0.5, 0.35, 0.65, 0.2, 0.8):
                cx, cy = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
                shifts = [0.0]
                if horiz:  # sit just above the line (keeps the line visible) or below
                    shifts = [-(h / 2 + 2), h / 2 + 2]
                for dy in shifts:
                    r = (cx - w / 2, cy + dy - h / 2, cx + w / 2, cy + dy + h / 2)
                    fits = (horiz and ln >= w + 6) or (not horiz)
                    cands.append((si * 2 + (0 if fits else 6) + abs(t - 0.5) * 3, r))
        best, best_score = None, 1e18
        for base, r in cands:
            hit = sum(_overlap(r, o, 1.5) for o in self.rects)
            cross = 0
            for pl in foreign or []:
                for a, b in zip(pl, pl[1:]):
                    if _seg_hits(r, a, b):
                        cross += 1
            score = base + hit * 1000 + cross * 3
            if score < best_score:
                best, best_score = r, score
        return best  # type: ignore[return-value]


# ----------------------------------------------------------------------------- orthogonal channel routing
def route_edges(edges: list[dict], gaps_x: list[float], lane_top: float, lane_bottom: float,
                spacing: float = 7.0, lane_spacing: float = 12.0) -> list[list[tuple[float, float]]]:
    """Route orthogonal polylines between box columns through the vertical gaps (channels) between them.

    Each edge: {ax, ay, ag, bx, by, bg}: start point/end point and the gap index (0..len(gaps_x)-1) the wire
    leaves/enters through (gap g sits between column g-1 and column g). Same gap -> one vertical channel segment.
    Different gaps -> the wire rises/falls to a horizontal lane above/below all nodes (no crossing of nodes).
    Parallel vertical segments in one gap get distinct x slots (never overlap); slots are ordered so that
    wires going the same way do not cross each other."""
    n = len(edges)
    lane_y: list[float | None] = [None] * n
    top = [i for i, e in enumerate(edges) if e["ag"] != e["bg"] and (e["ay"] + e["by"]) / 2 < (lane_top + lane_bottom) / 2]
    bot = [i for i, e in enumerate(edges) if e["ag"] != e["bg"] and i not in top]
    for k, i in enumerate(sorted(top, key=lambda i: -abs(edges[i]["ag"] - edges[i]["bg"]))):
        lane_y[i] = lane_top - lane_spacing * (k + 1)
    for k, i in enumerate(sorted(bot, key=lambda i: -abs(edges[i]["ag"] - edges[i]["bg"]))):
        lane_y[i] = lane_bottom + lane_spacing * (k + 1)

    # vertical segments per gap: (edge idx, end, y_from, y_to)
    per_gap: dict[int, list[tuple[int, str, float, float]]] = {}
    for i, e in enumerate(edges):
        if e["ag"] == e["bg"]:
            if abs(e["ay"] - e["by"]) > 1e-6:
                per_gap.setdefault(e["ag"], []).append((i, "d", e["ay"], e["by"]))
        else:
            per_gap.setdefault(e["ag"], []).append((i, "a", e["ay"], lane_y[i]))   # type: ignore[arg-type]
            per_gap.setdefault(e["bg"], []).append((i, "b", lane_y[i], e["by"]))   # type: ignore[arg-type]
    cx: dict[tuple[int, str], float] = {}
    for g, segs in per_gap.items():
        down = sorted([s for s in segs if s[1] == "d" and s[3] > s[2]], key=lambda s: s[2])
        up = sorted([s for s in segs if s[1] == "d" and s[3] < s[2]], key=lambda s: -s[2])
        lane = sorted([s for s in segs if s[1] != "d"], key=lambda s: (s[3] + s[2]))
        ordered: list[tuple[int, str, float, float]] = []
        for grp in (down, up):
            dirx = sum(1 if edges[s[0]]["bx"] >= edges[s[0]]["ax"] else -1 for s in grp) >= 0
            ordered += grp[::-1] if dirx else grp   # flow to the right: earliest source -> rightmost slot
        ordered += lane
        m = len(ordered)
        for slot, s in enumerate(ordered):
            cx[(s[0], s[1])] = gaps_x[g] + (slot - (m - 1) / 2) * spacing
    out = []
    for i, e in enumerate(edges):
        ax, ay, bx, by = e["ax"], e["ay"], e["bx"], e["by"]
        if e["ag"] == e["bg"]:
            c = cx.get((i, "d"), gaps_x[e["ag"]])
            pts = [(ax, ay), (c, ay), (c, by), (bx, by)]
        else:
            ca, cb, ly = cx[(i, "a")], cx[(i, "b")], lane_y[i]
            pts = [(ax, ay), (ca, ay), (ca, ly), (cb, ly), (cb, by), (bx, by)]
        out.append(_simplify(pts))
    return out


def _simplify(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    res: list[tuple[float, float]] = []
    for p in pts:
        if res and abs(res[-1][0] - p[0]) < 1e-6 and abs(res[-1][1] - p[1]) < 1e-6:
            continue
        res.append(p)
    i = 1
    while i < len(res) - 1:
        a, b, c = res[i - 1], res[i], res[i + 1]
        if (abs(a[0] - b[0]) < 1e-6 and abs(b[0] - c[0]) < 1e-6) or (abs(a[1] - b[1]) < 1e-6 and abs(b[1] - c[1]) < 1e-6):
            res.pop(i)
        else:
            i += 1
    return res


# ----------------------------------------------------------------------------- legend
def legend(cv: Canvas, x: float, y: float, items: list[dict], max_w: float, size: float = 11) -> float:
    """Draw a legend; items: {kind: line|dash|box|dot, color, label, fill?}. Wraps rows to max_w. Returns height."""
    cx, cy, row_h = x, y, size * 1.7
    cv.text(x, cy + size, "Chú thích", size, weight="bold", fill=MUTED)
    cy += row_h
    cx = x
    for it in items:
        lab = str(it["label"])
        w = 26 + text_w(lab, size) + 16
        if cx > x and cx + w > x + max_w:
            cx, cy = x, cy + row_h
        mid = cy + row_h / 2 - 1
        col = it.get("color", MUTED)
        k = it.get("kind", "line")
        if k == "box":
            cv.rect(cx, mid - 6, 18, 12, it.get("fill", col), col, 1.2, rx=2)
        elif k == "dot":
            cv.circle(cx + 9, mid, 5, it.get("fill", col), col, 1)
        else:
            cv.line(cx, mid, cx + 20, mid, col, 2.4, dash="5 3" if k == "dash" else None)
        cv.text(cx + 26, mid + size * 0.35, lab, size, fill=INK)
        cx += w
    return cy + row_h - y


# ----------------------------------------------------------------------------- self-check helpers
def text_boxes(root) -> list[dict]:
    """Estimated bounding boxes of every <text> element (ignores rotated text). root: xml.etree element."""
    out = []
    for el in root.iter():
        if not el.tag.endswith("text") or el.tag.endswith("textPath"):
            continue
        t = "".join(el.itertext()).strip()
        if not t or "transform" in el.attrib:
            continue
        try:
            x, y = float(el.get("x", 0)), float(el.get("y", 0))
            size = float(el.get("font-size", 12))
        except ValueError:
            continue
        w = text_w(t, size, el.get("font-weight") == "bold")
        a = el.get("text-anchor", "start")
        x0 = x - w / 2 if a == "middle" else (x - w if a == "end" else x)
        out.append({"text": t, "box": (x0, y - size * 0.78, x0 + w, y + size * 0.22)})
    return out


def text_overlaps(root, tol: float = 1.5) -> list[tuple[str, str]]:
    """Pairs of <text> labels whose estimated boxes intersect by more than `tol` px in both axes."""
    bx = text_boxes(root)
    hits = []
    for i in range(len(bx)):
        a = bx[i]["box"]
        for j in range(i + 1, len(bx)):
            b = bx[j]["box"]
            if min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol:
                hits.append((bx[i]["text"], bx[j]["text"]))
    return hits
