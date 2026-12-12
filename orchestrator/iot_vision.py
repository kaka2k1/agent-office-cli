"""IoT Vision Inspection Engine: Phân tích Thị giác Máy tính & Ảnh nhiệt cho Trạm sạc và Thiết bị IoT.

Hỗ trợ tiếp nhận hình ảnh đầu vào (ảnh chụp hiện trường, ảnh camera nhiệt hồng ngoại,
ảnh kiểm tra đầu súng sạc, aptomat tủ điện, sơ đồ mạch) để chẩn đoán hư hỏng cơ lý,
phát hiện điểm quá nhiệt (Hotspots) và đối chiếu đa phương thức với dữ liệu telemetry.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageStat

InspectionMode = Literal[
    "auto",
    "thermal_hotspot",
    "connector_pin_defect",
    "breaker_switchgear",
    "led_indicator",
    "nameplate_spec",
]

VisionStatus = Literal["PASSED", "WARNING", "CRITICAL"]

# [claude 23/11 safety fix, review gap #3] Mode aliases; anything else -> ValueError (no fail-open PASSED).
MODE_ALIASES = {
    "auto": "auto",
    "thermal": "thermal_hotspot", "thermal_hotspot": "thermal_hotspot",
    "connector_pins": "connector_pin_defect", "connector_pin_defect": "connector_pin_defect",
    "breaker": "breaker_switchgear", "breaker_status": "breaker_switchgear", "breaker_switchgear": "breaker_switchgear",
}
HEURISTIC_BASIS = "heuristic_color_rule"
# CRITICAL needs corroboration from a non-image source; this is the measured-temperature threshold (°C).
CORROBORATED_HOT_C = 80.0


def normalize_mode(mode: str) -> str:
    m = MODE_ALIASES.get(str(mode or "").strip().lower())
    if m is None:
        raise ValueError(f"mode không hợp lệ: {mode!r}; hợp lệ: {sorted(MODE_ALIASES)}")
    return m


def looks_like_thermal_palette(img: Image.Image) -> bool:
    """Heuristic: false-colour thermal palettes are dominated by saturated pixels; ordinary RGB photos of
    walls, housings, night scenes are mostly low-saturation. Used only to decide whether `auto` may run the
    thermal palette rule at all."""
    hsv = img.convert("RGB").resize((64, 64)).convert("HSV")
    px = list(hsv.getdata())
    sat = sum(1 for _, s_, v in px if s_ >= 115 and v >= 40)
    return sat / len(px) >= 0.4


def image_quality_issue(img: Image.Image) -> str | None:
    stat = ImageStat.Stat(img.convert("L").resize((64, 64)))
    mean, sd = stat.mean[0], stat.stddev[0]
    if mean < 50 and sd < 25:
        return f"Ảnh quá tối/thiếu tương phản (độ sáng TB {mean:.0f}/255, độ lệch {sd:.0f}); không đủ thông tin để sàng lọc."
    return None


def _corroboration(kind: str, ctx: dict | None) -> str | None:
    """Return a description of independent (non-image) evidence that allows CRITICAL, else None."""
    if not isinstance(ctx, dict):
        return None
    if kind == "thermal":
        t = ctx.get("measured_temp_c")
        if isinstance(t, (int, float)) and t >= CORROBORATED_HOT_C:
            return f"nhiệt độ đo độc lập {t:g}°C (nguồn: {ctx.get('measured_temp_source', 'không ghi')})"
    if kind == "breaker" and str(ctx.get("breaker_state", "")).lower() == "tripped":
        return "trạng thái aptomat 'tripped' từ tín hiệu phụ trợ"
    if kind == "connector" and ctx.get("connector_fault_confirmed") is True:
        return "lỗi đầu sạc đã được xác nhận bởi kỹ thuật viên/telemetry"
    return None


def _cap_severity(items, corroboration: str | None):
    """Heuristic results are at most WARNING unless independently corroborated."""
    for it in items:
        if it.severity == "CRITICAL" and not corroboration:
            it.severity = "WARNING"
            it.description += " [Heuristic, chưa có bằng chứng độc lập: hạ xuống WARNING, cần người xác minh.]"
        elif it.severity == "CRITICAL":
            it.description += f" [Đã đối chiếu: {corroboration}.]"
    return items


@dataclass
class HotspotRegion:
    x: int
    y: int
    width: int
    height: int
    estimated_temp_c: float
    confidence: float | None
    severity: Literal["CRITICAL", "WARNING", "INFO"]
    description: str
    basis: str = HEURISTIC_BASIS
    temperature_basis: str = "palette_guess_assumed_scale_25_120C (không phải dữ liệu bức xạ)"


@dataclass
class VisualFinding:
    defect_type: str
    severity: Literal["CRITICAL", "WARNING", "INFO"]
    confidence: float | None
    location_box: tuple[int, int, int, int] | None  # (x, y, w, h)
    description: str
    recommended_action: str
    basis: str = HEURISTIC_BASIS


@dataclass
class VisionInspectionReport:
    status: str  # "ok"
    image_sha256: str
    image_format: str
    image_size: tuple[int, int]  # (width, height)
    inspection_mode: str
    overall_verdict: VisionStatus
    confidence_score: float | None
    detected_hotspots: list[HotspotRegion]
    visual_findings: list[VisualFinding]
    telemetry_correlation: dict[str, Any] = field(default_factory=dict)
    summary_markdown: str = ""
    analysis_basis: str = HEURISTIC_BASIS
    requires_human_review: bool = False
    notes: list[str] = field(default_factory=list)


# Bảng màu nhiệt chuẩn FLIR Ironbow / Rainbow (Nhiệt độ tương ứng theo kênh R-G-B)
def _estimate_thermal_pixel_temp(r: int, g: int, b: int,
                                 temp_min: float = 25.0, temp_max: float = 120.0) -> float:
    """Ước tính nhiệt độ từ pixel của ảnh nhiệt dựa trên hệ màu nhiệt quang phổ."""
    # Trên thang màu Ironbow/Rainbow:
    # Vùng lạnh (Tím/Xanh): R thấp, B cao
    # Vùng ấm (Cam/Vàng): R cao, G cao, B thấp
    # Vùng nóng đỉnh điểm (Trắng/Đỏ sáng): R cực đại, G cao, B cao
    intensity = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

    # Nếu là sắc đỏ/vàng chiếm ưu thế:
    if r > 235 and g > 225 and b > 200:
        # Vùng trắng sáng cực nóng (> 85°C)
        factor = 0.85 + 0.15 * intensity
    elif r > 180 and g > 80 and r - b > 80:
        # Vùng vàng/cam nóng (65°C - 85°C)
        factor = 0.65 + 0.20 * (r / 255.0)
    elif r > 120 and g < 100 and r - b > 60:
        # Vùng đỏ ấm (50°C - 65°C)
        factor = 0.45 + 0.20 * (r / 255.0)
    elif b > 100 and r < 80:
        # Vùng xanh tím lạnh (< 40°C)
        factor = 0.1 + 0.25 * (b / 255.0)
    else:
        factor = intensity

    temp = temp_min + factor * (temp_max - temp_min)
    return round(temp, 1)


def analyze_thermal_image(img: Image.Image, temp_min: float = 25.0,
                          temp_max: float = 120.0) -> list[HotspotRegion]:
    """Phân tích ảnh nhiệt, phát hiện các vùng quá nhiệt (Hotspot Localization)."""
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size

    # Lấy mẫu các khối lưới (Grid Sampling 16x16) để tìm vùng nhiệt độ cực đại
    grid_size = max(16, min(w, h) // 16)
    hotspots: list[HotspotRegion] = []

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            box_w = min(grid_size, w - x)
            box_h = min(grid_size, h - y)
            block = rgb_img.crop((x, y, x + box_w, y + box_h))
            stat = ImageStat.Stat(block)
            avg_r, avg_g, avg_b = stat.mean[:3]

            estimated_t = _estimate_thermal_pixel_temp(int(avg_r), int(avg_g), int(avg_b),
                                                      temp_min, temp_max)

            if estimated_t >= 80.0:
                hotspots.append(HotspotRegion(
                    x=x, y=y, width=box_w, height=box_h,
                    estimated_temp_c=estimated_t,
                    confidence=None,
                    severity="CRITICAL",
                    description=(
                        f"Phát hiện điểm quá nhiệt nguy cấp ({estimated_t:.1f}°C) tại tọa độ ({x}, {y}). "
                        "Nhiệt độ vượt ngưỡng an toàn của đầu cosse/tiếp điểm (> 75°C). Nguy cơ chảy nhựa hoặc bốc hỏa."
                    ),
                ))
            elif estimated_t >= 65.0:
                hotspots.append(HotspotRegion(
                    x=x, y=y, width=box_w, height=box_h,
                    estimated_temp_c=estimated_t,
                    confidence=None,
                    severity="WARNING",
                    description=(
                        f"Phát hiện điểm phát nhiệt bất thường ({estimated_t:.1f}°C) tại tọa độ ({x}, {y}). "
                        "Có hiện tượng điện trở tiếp xúc cao do lỏng ốc siết hoặc oxy hóa tiếp điểm."
                    ),
                ))

    # Gộp các hotspot lân cận để tránh phân mảnh
    merged_hotspots: list[HotspotRegion] = []
    hotspots.sort(key=lambda h: h.estimated_temp_c, reverse=True)

    for h_item in hotspots:
        is_covered = False
        for m in merged_hotspots:
            # Kiểm tra khoảng cách
            if abs(h_item.x - m.x) <= 2 * grid_size and abs(h_item.y - m.y) <= 2 * grid_size:
                is_covered = True
                break
        if not is_covered:
            merged_hotspots.append(h_item)

    return merged_hotspots[:5]  # Giữ tối đa 5 hotspot nguy hiểm nhất


def analyze_connector_pins(img: Image.Image) -> list[VisualFinding]:
    """Kiểm tra khuyết tật đầu sạc xe điện (Type 2 / CCS2 / Tesla / CHAdeMO)."""
    rgb_img = img.convert("RGB")
    stat = ImageStat.Stat(rgb_img)
    avg_r, avg_g, avg_b = stat.mean[:3]
    var_r, var_g, var_b = stat.var[:3]

    findings: list[VisualFinding] = []

    # Kiểm tra vệt cháy nám / muội than (vùng tối màu bất thường với độ lệch chuẩn cao)
    # Ảnh chân pin bị cháy thường có vết đen sâu (R, G, B < 40) xen lẫn kim loại sáng
    dark_pixels = 0
    total_pixels = rgb_img.width * rgb_img.height
    sampled = rgb_img.resize((100, 100))

    for px in sampled.getdata():
        if px[0] < 45 and px[1] < 45 and px[2] < 45:
            dark_pixels += 1

    dark_ratio = dark_pixels / 10000.0

    if dark_ratio >= 0.15:  # Hơn 15% diện tích bị đen cháy nám
        findings.append(VisualFinding(
            defect_type="PIN_BURNT_OR_MELTED",
            severity="CRITICAL",
            confidence=None,
            location_box=(int(rgb_img.width * 0.25), int(rgb_img.height * 0.25),
                          int(rgb_img.width * 0.5), int(rgb_img.height * 0.5)),
            description=(
                "Phát hiện dấu hiệu chân tiếp điểm súng sạc bị hồ quang điện làm cháy nám, chảy nhựa hoặc đóng muội than carbon. "
                f"Tỷ lệ biến màu bề mặt phát hiện đạt {dark_ratio * 100:.1f}%."
            ),
            recommended_action=(
                "Khóa cổng sạc ngay lập tức. Dùng dung dịch vệ sinh tiếp điểm chuyên dụng (Contact Cleaner). "
                "Nếu chân pin bạc bị rỗ hoặc biến dạng cơ khí, bắt buộc thay thế cụm đầu súng sạc (Charging Gun Assembly)."
            ),
        ))
    elif dark_ratio >= 0.05:
        findings.append(VisualFinding(
            defect_type="DIRT_OR_CORROSION_INGRESS",
            severity="WARNING",
            confidence=None,
            location_box=None,
            description="Phát hiện bụi bẩn, cặn oxy hóa hoặc hơi ẩm bám trên bề mặt tiếp xúc của chân pin.",
            recommended_action="Thổi khí khô, vệ sinh bụi rãnh khóa và kiểm tra gioăng cao su chống nước.",
        ))

    return findings


def analyze_breaker_status(img: Image.Image) -> list[VisualFinding]:
    """Nhận diện trạng thái cần gạt Aptomat / MCB tủ điện (ON / TRIPPED / OFF)."""
    rgb_img = img.convert("RGB")
    # Phân tích dải màu đỏ của vạch chỉ thị trạng thái nhảy aptomat (Trip Indicator Window)
    red_pixels = 0
    sampled = rgb_img.resize((100, 100))

    for px in sampled.getdata():
        if px[0] > 160 and px[1] < 70 and px[2] < 70:  # Màu đỏ cảnh báo
            red_pixels += 1

    red_ratio = red_pixels / 10000.0
    findings: list[VisualFinding] = []

    if red_ratio >= 0.05:
        findings.append(VisualFinding(
            defect_type="BREAKER_TRIPPED_DETECTED",
            severity="CRITICAL",
            confidence=None,
            location_box=None,
            description=(
                f"Phát hiện cần gạt Aptomat tổng / nhánh đang ở trạng thái Nhảy sự cố (TRIPPED). "
                f"Vạch cảnh báo màu đỏ xuất hiện rõ ràng trên khung chỉ thị ({red_ratio * 100:.1f}% mật độ màu đỏ)."
            ),
            recommended_action=(
                "Không gạt bật lại aptomat ngay. Bắt buộc kiểm tra ngắn mạch tải (Short Circuit) "
                "hoặc rò điện đất (Earth Leakage) bằng đồng hồ đo trước khi tái lập nguồn."
            ),
        ))
    return findings


def inspect_image(image_input: str | bytes | Path,
                  mode: InspectionMode = "auto",
                  telemetry_context: dict[str, Any] | None = None) -> VisionInspectionReport:
    """Hàm xử lý chính: Tiếp nhận ảnh đầu vào và trả về báo cáo chẩn đoán thị giác toàn diện."""
    # 1. Đọc ảnh từ các nguồn đa dạng (base64, file path, bytes)
    if isinstance(image_input, (str, Path)) and Path(str(image_input)).is_file():
        raw_bytes = Path(str(image_input)).read_bytes()
    elif isinstance(image_input, str):
        # Có thể là chuỗi base64
        if "base64," in image_input:
            image_input = image_input.split("base64,", 1)[1]
        raw_bytes = base64.b64decode(image_input)
    elif isinstance(image_input, bytes):
        raw_bytes = image_input
    else:
        raise ValueError("Định dạng hình ảnh đầu vào không hợp lệ")

    digest = hashlib.sha256(raw_bytes).hexdigest()

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        img_format = (pil_img.format or "UNKNOWN").upper()
        w, h = pil_img.size
        if w * h > 16_000_000:
            raise ValueError("Ảnh vượt 16 triệu pixel")
        pil_img.load()
    except Exception as exc:
        raise ValueError(f"Không thể giải mã tệp hình ảnh: {exc}") from exc

    hotspots: list[HotspotRegion] = []
    visual_findings: list[VisualFinding] = []
    notes: list[str] = []
    mode = normalize_mode(mode)
    ctx = telemetry_context if isinstance(telemetry_context, dict) else None

    # 2. Chạy các pipeline phân tích tương ứng (tất cả là luật màu heuristic, không phải mô hình đã kiểm định)
    quality = image_quality_issue(pil_img)
    if quality:
        notes.append(quality)
    elif mode == "auto":
        # auto chỉ chạy luật ảnh nhiệt khi ảnh trông như bảng màu nhiệt giả màu; luật đầu sạc/aptomat
        # cần người chọn mode cụ thể (ảnh thường dễ báo giả).
        if looks_like_thermal_palette(pil_img):
            hotspots = analyze_thermal_image(pil_img)
            mode = "thermal_hotspot"
        else:
            mode = "general_inspection"
            notes.append("auto: ảnh không giống bảng màu nhiệt; không chạy luật đầu sạc/aptomat. "
                         "Chọn mode connector_pins/breaker nếu cần sàng lọc heuristic.")
    elif mode == "thermal_hotspot":
        if looks_like_thermal_palette(pil_img):
            hotspots = analyze_thermal_image(pil_img)
        else:
            notes.append("thermal: ảnh không giống bảng màu nhiệt giả màu (ít pixel bão hoà); "
                         "không ước lượng nhiệt từ ảnh RGB thường. Cần ảnh nhiệt/ma trận bức xạ.")
    elif mode == "connector_pin_defect":
        visual_findings.extend(analyze_connector_pins(pil_img))
    elif mode == "breaker_switchgear":
        visual_findings.extend(analyze_breaker_status(pil_img))
    _cap_severity(hotspots, _corroboration("thermal", ctx))
    _cap_severity([f for f in visual_findings if f.defect_type.startswith("PIN")], _corroboration("connector", ctx))
    _cap_severity([f for f in visual_findings if f.defect_type.startswith("BREAKER")], _corroboration("breaker", ctx))

    # 4. Xác định đánh giá chung (Overall Verdict)
    has_crit = any(h.severity == "CRITICAL" for h in hotspots) or any(f.severity == "CRITICAL" for f in visual_findings)
    has_warn = any(h.severity == "WARNING" for h in hotspots) or any(f.severity == "WARNING" for f in visual_findings)

    if has_crit:
        verdict: VisionStatus = "CRITICAL"
    elif has_warn:
        verdict = "WARNING"
    else:
        verdict = "PASSED"

    correlation = {}
    if telemetry_context:
        correlation = {
            "correlated": False,
            "status": "needs_association",
            "joint_diagnosis": "Cần xác minh ảnh và telemetry thuộc cùng đầu sạc và thời điểm.",
        }

    # 6. Sinh Markdown báo cáo trực quan
    md = _generate_vision_markdown(digest, img_format, (w, h), mode, verdict,
                                  hotspots, visual_findings, correlation)

    return VisionInspectionReport(
        status="ok",
        image_sha256=digest,
        image_format=img_format,
        image_size=(w, h),
        inspection_mode=mode,
        overall_verdict=verdict,
        confidence_score=None,
        detected_hotspots=hotspots,
        visual_findings=visual_findings,
        telemetry_correlation=correlation,
        summary_markdown=md,
        requires_human_review=bool(hotspots or visual_findings),
        notes=notes,
    )


def _generate_vision_markdown(sha: str, fmt: str, size: tuple[int, int],
                              mode: str, verdict: str,
                              hotspots: list[HotspotRegion],
                              findings: list[VisualFinding],
                              correlation: dict[str, Any]) -> str:
    icon = "🔴" if verdict == "CRITICAL" else ("🟡" if verdict == "WARNING" else "🟢")
    lines = [
        f"# Báo cáo Giám sát Thị giác & Ảnh nhiệt IoT (Vision AI Report)",
        "",
        f"- **Mã băm hình ảnh (SHA-256):** `{sha}`",
        f"- **Định dạng & Kích thước:** `{fmt} · {size[0]}x{size[1]} px`",
        f"- **Chế độ kiểm tra:** `{mode.upper()}`",
        f"- **Kết quả sàng lọc:** {icon} **{verdict}**",
        "",
        "---",
        "",
    ]

    if correlation:
        lines.extend([
            "> [!IMPORTANT]",
            "> **Đối chiếu ảnh và telemetry**",
            f"> {correlation.get('joint_diagnosis')}",
            "",
            "---",
            "",
        ])

    lines.append("## Chi tiết Phát hiện & Vùng Điểm nóng (Hotspots)")
    lines.append("")

    if not hotspots and not findings:
        lines.append("> [!TIP]\n> Bộ sàng lọc không tìm thấy dấu hiệu trên ảnh đã cung cấp.")
        return "\n".join(lines)

    for idx, h in enumerate(hotspots, 1):
        lines.extend([
            f"### {idx}. 🔥 [{h.severity}] Vùng màu nóng (ước tính theo bảng màu {h.estimated_temp_c:.1f}°C) tại vùng [{h.x}, {h.y}, {h.width}x{h.height}]",
            f"- **Mô tả:** {h.description}",
            "",
        ])

    for idx, f in enumerate(findings, len(hotspots) + 1):
        lines.extend([
            f"### {idx}. ⚠️ [{f.severity}] Khuyết tật Cơ lý: `{f.defect_type}`",
            f"- **Mô tả:** {f.description}",
            f"- **Khuyến nghị xử lý:** {f.recommended_action}",
            "",
        ])

    return "\n".join(lines)


# Helper: Tạo ảnh test mẫu phục vụ kiểm thử tự động
def create_sample_thermal_image(hotspot_temp: float = 95.0, width: int = 200, height: int = 200) -> bytes:
    """Tạo một ảnh nhiệt nhân tạo có điểm nóng ở giữa để phục vụ test tự động."""
    img = Image.new("RGB", (width, height), color=(30, 20, 80))  # Nền tím xanh lạnh
    draw = ImageDraw.Draw(img)

    # Vẽ quầng nhiệt lan tỏa
    cx, cy = width // 2, height // 2
    for r in range(60, 0, -10):
        # Màu vàng cam chuyển sang trắng
        if r <= 20 and hotspot_temp >= 85.0:
            color = (255, 255, 230)  # Trắng sáng cực nóng
        elif r <= 40:
            color = (255, 140, 20)   # Cam nóng
        else:
            color = (180, 50, 40)    # Đỏ ấm
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_sample_burnt_pin_image(width: int = 200, height: int = 200) -> bytes:
    """Tạo một ảnh chân pin bị cháy xém muội than để test nhận diện khuyết tật."""
    img = Image.new("RGB", (width, height), color=(180, 180, 190))  # Nền kim loại bạc
    draw = ImageDraw.Draw(img)

    # Vẽ vệt muội than cháy đen (> 20% diện tích)
    draw.rectangle([40, 40, 160, 160], fill=(20, 20, 20))  # Vùng đen khét

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chẩn đoán Thị giác Máy tính & Ảnh nhiệt IoT")
    parser.add_argument("image", help="Đường dẫn tệp hình ảnh")
    parser.add_argument("--mode", choices=sorted(MODE_ALIASES),
                        default="auto", help="Chế độ phân tích")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    parser.add_argument("--output", "-o", help="Lưu báo cáo vào tệp")
    args = parser.parse_args(argv)

    p = Path(args.image)
    if not p.is_file():
        sys.stderr.write(f"Lỗi: Không tìm thấy tệp {args.image}\n")
        return 1

    report = inspect_image(p, mode=args.mode)
    out = json.dumps(asdict(report), ensure_ascii=False, indent=2) if args.json else report.summary_markdown

    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Đã lưu báo cáo phân tích thị giác vào: {args.output}")
    else:
        print(out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
