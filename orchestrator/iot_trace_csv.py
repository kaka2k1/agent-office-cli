"""Convert one scan-aligned PLC reference CSV to an Agent Office trace."""
import csv
import hashlib
import io

from .iot import SIGNALS, UserTrace

MAX_TRACE_CSV_BYTES = 32 * 1024


def parse_trace_csv(content, name: str):
    if len(content) > MAX_TRACE_CSV_BYTES:
        raise ValueError("CSV trace vượt 32 KiB")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    expected_columns = {"scan", *SIGNALS}
    inputs = []
    expected = []
    try:
        header = reader.fieldnames
        if not header or len(header) != len(expected_columns) or set(header) != expected_columns:
            raise ValueError("Cần các cột scan, start, stop, permit, fault, reset và lamp_on")
        for scan, row in enumerate(reader, 1):
            if scan > 128:
                raise ValueError("Ca mô phỏng vượt quá 128 chu kỳ")
            if reader.line_num != scan + 1 or None in row or row["scan"] != str(scan):
                raise ValueError(f"Dòng {reader.line_num}: scan phải tăng liên tục từ 1")
            if any(row[column] not in ("0", "1") for column in SIGNALS):
                raise ValueError(f"Dòng {reader.line_num}: tín hiệu chỉ nhận 0 hoặc 1")
            inputs.append([row[column] == "1" for column in SIGNALS[:-1]])
            expected.append(row["lamp_on"] == "1")
    except csv.Error as exc:
        raise ValueError(f"Dòng {reader.line_num}: CSV trace không hợp lệ") from exc
    return UserTrace(name=name, inputs=inputs, expected=expected,
                     source_sha256=hashlib.sha256(content).hexdigest())
