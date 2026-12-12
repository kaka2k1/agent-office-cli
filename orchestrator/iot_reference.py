"""Compact engineering reference table for the IoT tool agent (orchestrator/iot_agent.py).

Deterministic and pure (no I/O, no model, no network). Each entry is ONE Vietnamese line with the value(s) AND the
standard / source they come from. Only well-established values are listed; where a value varies by product or site
the line says "điển hình" (typical). `select_references(text)` picks the entries relevant to a request by
diacritics-folded keywords; `reference_lines(keys)` renders at most MAX_LINES lines for the prompt (like the checklists).

Flag: AO_IOT_AGENT_PLAN ("1" default = on, "0" = previous behaviour) also gates the planning step and the time-series
summary of the tools; `plan_enabled()` lives here so that every module reads the same switch.
"""
from __future__ import annotations

import os
import re
from typing import NamedTuple

from . import iot_knowledge

MAX_LINES = 8


def plan_enabled() -> bool:
    return os.environ.get("AO_IOT_AGENT_PLAN", "1").strip() != "0"


class Ref(NamedTuple):
    key: str
    patterns: tuple[str, ...]     # regexes on the diacritics-folded lower-case request ("~" prefix = weak)
    line: str                     # Vietnamese, value + source


def _r(key: str, patterns: str, line: str) -> Ref:
    return Ref(key, tuple(patterns.split(";")), line)


REFERENCES: tuple[Ref, ...] = (
    _r("vibration", r"\brung\b;vibration;\bmm/s\b;10816;20816;do rung;~vong bi;~bearing;~\bquat\b;~may bom;~\bmotor\b;~dong co",
       "Rung động: ISO 10816-3 (nay ISO 20816-3), vận tốc rung RMS mm/s, nền cứng, ranh giới vùng A/B - B/C - C/D: nhóm 1 (>300 kW) "
       "2,3 - 4,5 - 7,1; nhóm 2 (15-300 kW) 1,4 - 2,8 - 4,5 (nền mềm cao hơn). Vùng A máy mới, B chạy dài hạn, C chỉ chạy hạn chế, "
       "D có nguy cơ hư hại; máy <15 kW (ISO 10816-1 lớp I): 0,71 - 1,8 - 4,5. Điển hình, phụ thuộc loại máy và nền."),
    _r("voltage_drop", r"sut ap;voltage drop;tiet dien;day dong;(?:day|cap|loi) nhom;\bmm2\b;\bawg\b;~day dan;~chieu dai day;~cap dien;~\bcable\b;~conductor",
       "Sụt áp cho phép: IEC 60364-5-52 (TCVN 7447-5-52) điển hình 3 % cho chiếu sáng, 5 % cho tải khác (tính từ điểm đấu nối lưới "
       "công cộng đến tải); tải DC điện áp thấp/cảm biến thường chặt hơn. Nêu % sụt áp, điện áp còn lại tại tải và nhiệt độ dây giả định."),
    _r("resistivity", r"sut ap;voltage drop;tiet dien;day dong;(?:day|cap|loi) nhom;aluminium;aluminum;\bcopper\b;dien tro suat;resistivity;\bmm2\b;~\bcable\b",
       "Điện trở suất ở 20 °C: đồng 0,0175 ohm.mm2/m, nhôm 0,0282 ohm.mm2/m (nhôm ~1,6 lần đồng); hệ số nhiệt ~0,0039-0,0040 /°C: "
       "R(T) = R20 x [1 + a x (T - 20)]. Tính ĐÚNG vật liệu người dùng nêu; nhiệt độ làm việc dây PVC tối đa 70 °C, XLPE 90 °C (IEC 60364-5-52) "
       "- nếu dùng 70 °C hay 20 °C thì nói rõ là giả định."),
    _r("lora", r"\blora\b;lorawan;\bsf ?(?:7|8|9|10|11|12)\b;link budget;\bsx127\d?\b;airtime;~\brssi\b;~\bsnr\b;~do nhay;~sensitivity",
       "LoRa SX127x, băng thông 125 kHz, độ nhạy thu điển hình (Semtech): SF7 -123, SF8 -126, SF9 -129, SF10 -132, SF11 -134,5, "
       "SF12 -137 dBm; giới hạn SNR giải điều chế: SF7 -7,5, SF8 -10, SF9 -12,5, SF10 -15, SF11 -17,5, SF12 -20 dB. "
       "Link budget = Ptx + Gant - suy hao đường - độ nhạy; giữ fade margin >= 10-20 dB."),
    _r("sleep_current", r"deep ?sleep;dong ngu;low power;\bngu\b;\bsleep\b;tiet kiem nang luong;~\bpin\b;~battery;~tuoi tho;~\bmah\b;~\besp32\b;~\bnrf52\b;~\bstm32\b",
       "Dòng ngủ điển hình theo datasheet (chip, chưa tính board): ESP32 deep sleep ~10 uA (board dev có thể hàng trăm uA-mA do LDO và "
       "chip USB-UART), ESP8266 ~20 uA, nRF52 ~2 uA, STM32L4 stop ~1-2 uA, SX127x sleep ~0,2 uA. Cộng dòng rò ngoại vi/cảm biến/chia áp."),
    _r("battery", r"\bpin\b;battery;li-?ion;lisocl2;er14505;tuoi tho;\bmah\b;self.?discharge;ac quy;18650;~nhiet do thap;~\blanh\b",
       "Pin (điển hình theo datasheet nhà sản xuất): Li-ion tự xả ~2-3 %/tháng ở 20 °C, không sạc dưới 0 °C, dung lượng khả dụng ở -20 °C điển hình chỉ ~50-70 %; "
       "LiSOCl2 (vd ER14505) tự xả < 1 %/năm, dải -55..+85 °C nhưng dòng xung lớn cần tụ đệm (thụ động hoá). Nêu dung lượng khả dụng "
       "sau tự xả, nhiệt độ và hệ số dự phòng (>= 20 %)."),
    _r("cold_chain", r"vac ?xin;vaccine;chuoi lanh;cold chain;haccp;kho lanh;tu dong lanh;tu bao quan thuoc;insulin;-18 ?(?:°|do );~tu lanh;~thuc pham",
       "Chuỗi lạnh: vắc xin 2-8 °C (không để đóng băng; WHO/nhà sản xuất), thực phẩm đông lạnh -18 °C hoặc thấp hơn (Codex, HACCP); "
       "HACCP yêu cầu giới hạn tới hạn, ghi nhiệt độ liên tục (điển hình 5-15 phút/mẫu), hành động khắc phục và hồ sơ truy vết lô."),
    _r("ip_rating", r"\bip ?(?:54|55|65|66|67|68)\b;chong nuoc;chong bui;~\bip\b;~vo tu;~ngoai troi;~outdoor;~enclosure;~vo hop",
       "Cấp bảo vệ IEC 60529: IP65 kín bụi + chịu tia nước áp lực; IP66 tia nước mạnh; IP67 kín bụi + ngâm tạm thời (1 m, 30 phút); "
       "IP68 ngâm liên tục theo điều kiện nhà sản xuất công bố. Ngoài trời chọn >= IP65, gland/đầu cáp cùng cấp IP."),
    _r("machine_safety", r"iso 13849;iec 62061;iso 12100;performance level;\bpl ?[a-e]\b;an toan may;machine safety;rao quang;light curtain;man chan quang;e-?stop;dung khan;interlock;lien dong;danh gia rui ro;risk assessment;~may ep;~\bpress\b;~\brobot\b",
       "An toàn máy: ISO 12100 (đánh giá rủi ro, giảm rủi ro theo thứ tự thiết kế an toàn - bảo vệ - thông tin), ISO 13849-1 (mức PL a-e "
       "xác định PLr từ mức nghiêm trọng/tần suất/khả năng tránh), IEC 62061 (SIL CL 1-3), dừng khẩn ISO 13850; chức năng an toàn "
       "phải do mạch/PLC an toàn chuyên dụng thực hiện, IoT/MQTT chỉ giám sát, không thay thế."),
    _r("sil", r"\bsil ?[1-4]?\b;iec 61508;iec 61511;chuc nang an toan;functional safety;an toan chuc nang;\bpfd\b;safety integrity",
       "An toàn chức năng IEC 61508 (quy trình IEC 61511): SIL 1-4, PFDavg chế độ yêu cầu thấp: SIL1 1e-2..1e-1, SIL2 1e-3..1e-2, "
       "SIL3 1e-4..1e-3, SIL4 1e-5..1e-4; SIL gán theo đánh giá rủi ro (LOPA/risk graph) và cần kiến trúc phần cứng, kiểm thử định kỳ."),
    _r("fire", r"\bpccc\b;bao chay;dam chay;hoa hoan;\bfire\b;smoke;nfpa;tcvn 3890;qcvn 06;sprinkler;chua chay;~dau bao",
       "PCCC: báo cháy theo NFPA 72 và TCVN 5738; trang bị phương tiện chữa cháy theo TCVN 3890; an toàn cháy nhà/công trình theo "
       "QCVN 06 (QCVN 06:2022/BXD). IoT chỉ giám sát phụ, không thay hệ thống báo cháy/chữa cháy được thẩm duyệt; thiết kế/nghiệm thu "
       "do đơn vị có chứng chỉ PCCC."),
    _r("emergency_vn", r"\bpccc\b;bao chay;dam chay;hoa hoan;khi doc;gas leak;ro ri khi;tai nan;dien giat;cap cuu;khan cap;emergency;nan nhan;vung nguy hiem;\bfire\b;smoke;~\bgas\b",
       "Số khẩn cấp Việt Nam: 113 công an, 114 cứu hỏa - cứu nạn cứu hộ, 115 cấp cứu y tế."),
    _r("modbus", r"\bmodbus\b;thanh ghi;holding;\b4000\d\b;function code;\bfc ?0?[1-6]\b;~\bregister\b;~\brtu\b;~\bplc\b",
       "Modbus: 40001 = holding register offset 0 (FC03/06/16), 30001 input (FC04), 00001 coil (FC01/05), 10001 discrete input (FC02); "
       "tài liệu thiết bị có thể đánh địa chỉ từ 0 hoặc từ 1 - kiểm tra. Thanh ghi 16 bit; số 32 bit chiếm 2 thanh ghi, thứ tự word "
       "(AB CD / CD AB) tuỳ thiết bị; hệ số scale (vd x0,1), có dấu/không dấu. Tối đa 125 thanh ghi/lần đọc FC03; slave 1-247."),
    _r("mqtt", r"\bmqtt\b;\bqos\b;retain;\blwt\b;last will;clean session;~\bbroker\b;~\btopic\b;~keep ?alive",
       "MQTT (OASIS 3.1.1/5.0): QoS0 tối đa 1 lần, QoS1 ít nhất 1 lần (có thể trùng), QoS2 đúng 1 lần (4 bước, nặng); QoS hiệu lực = min(QoS "
       "gửi, QoS đăng ký). Retain: broker giữ bản tin cuối mỗi topic cho subscriber mới (xoá bằng payload rỗng). LWT: broker phát khi "
       "client mất kết nối bất thường (không phát khi DISCONNECT sạch); dùng retained status online/offline."),
    _r("rs485", r"\brs-?485\b;\brs-?422\b;tia-?485;dien tro cuoi;termination;daisy;modbus rtu;~\bbus\b;~\bbaud\b;~xoan doi",
       "RS-485 (TIA/EIA-485): tối đa 32 unit load/đoạn bus (transceiver 1/4 hoặc 1/8 UL cho phép nhiều hơn), điện trở cuối 120 ohm ở HAI đầu "
       "bus (không ở giữa), có biasing/phân cực (pull-up/pull-down) tại một điểm, đi dây daisy-chain (không hình sao/rẽ nhánh dài), cáp xoắn "
       "đôi có che chắn, nối GND tham chiếu; điển hình tới ~1200 m ở tốc độ thấp (9600 bps)."),
    _r("loop_4_20", r"4-?20 ?ma;vong dong;current loop;namur;ne ?43;~transmitter;~\b250 ?ohm\b",
       "Vòng dòng 4-20 mA: 4 mA = 0 %, 20 mA = 100 %; mA = 4 + 16 x (x - min)/(max - min); điện trở shunt 250 ohm đổi 4-20 mA thành 1-5 V "
       "(4 mA = 1 V, 20 mA = 5 V). NAMUR NE43: dòng < 3,6 mA hoặc > 21 mA (điển hình) là lỗi/đứt dây/quá dải, không dùng làm giá trị đo; "
       "kiểm tra điện áp nguồn vòng đủ cho tổng điện trở."),
)

_BY_KEY = {r.key: r for r in REFERENCES}


def _fold(text: str) -> str:
    return iot_knowledge._fold_lower(text or "").replace("đ", "d")


def select_references(text: str, max_lines: int = MAX_LINES) -> list[str]:
    """Reference keys relevant to `text`, best match first (ties keep table order); at most `max_lines`.
    A pattern starting with "~" is weak: it only raises the rank of an entry that also has a strong match."""
    t = " " + _fold(text) + " "
    scored: list[tuple[float, int, str]] = []
    for i, ref in enumerate(REFERENCES):
        strong = weak = 0
        for pat in ref.patterns:
            is_weak = pat.startswith("~")
            try:
                hit = re.search(pat[1:] if is_weak else pat, t)
            except re.error:
                continue
            if hit:
                weak += is_weak
                strong += not is_weak
        if strong:
            scored.append((-(strong + 0.5 * weak), i, ref.key))
    scored.sort()
    return [k for _, _, k in scored[:max(0, max_lines)]]


def reference_lines(keys: list[str], max_lines: int = MAX_LINES) -> list[str]:
    return [f"- [{k}] {_BY_KEY[k].line}" for k in keys if k in _BY_KEY][:max(0, max_lines)]


def reference_text(keys: list[str]) -> str:
    """Plain text of the selected lines (the agent may legitimately quote these numbers in its report)."""
    return "\n".join(_BY_KEY[k].line for k in keys if k in _BY_KEY)
