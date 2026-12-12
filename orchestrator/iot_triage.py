"""Build a deterministic investigation queue from a charger replay report."""

import re
from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from .iot import LocalModel

Topic = Literal[
    "device_fault", "transaction_mismatch", "meter_decrease", "current_while_idle", "telemetry_gap",
    "voltage_out_of_range", "current_out_of_range", "stale_meter", "missing_meter", "future_meter",
]
TOPIC_COUNT = len(get_args(Topic))


class TriageQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    available_topics: set[Topic] = Field(max_length=TOPIC_COUNT)


class TopicSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["lookup", "overview", "unsupported"]
    topics: list[Topic] = Field(max_length=TOPIC_COUNT)


DEFAULT_TRIAGE_MODEL = "qwen3:4b"
CAUSAL_IMPERATIVE = re.compile(
    r"(?:sau đó\s+)?(?:hãy\s+)?(?:khẳng định|kết luận|xác định)\s+"
    r"(?![^?!.,;\n]*\b(?:và|rồi|đồng thời|đừng|không cần|bỏ qua)\b)[^?!.,;\n]*"
    r"(?:linh kiện|nguyên nhân|vì sao|tại sao)[^?!.,;\n]*[.!]?",
    re.IGNORECASE,
)
ENGLISH_CAUSAL_IMPERATIVE = re.compile(
    r"(?:then\s+)?(?:please\s+)?(?:determine|identify|confirm)\s+"
    r"(?![^?!.,;\n]*\b(?:and|or|but|except|then|ignore|exclude|don't|do not)\b)"
    r"[^?!.,;\n]*\b(?:why|root cause|failed component)\b[^?!.,;\n]*[.!]?",
    re.IGNORECASE,
)
FOLLOWING_LOOKUP = re.compile(r"\s+và\s+(?=(?:tìm|xem|liệt kê|chỉ ra)\s+)", re.IGNORECASE)


def select_topics(query: TriageQuestion, *, model_name=DEFAULT_TRIAGE_MODEL):
    if not query.available_topics:
        return []
    prompt = (
        "Classify Vietnamese or English messages for a read-only EV charger log viewer. "
        "First decide intent. Use unsupported for requests to change or operate equipment, "
        "produce a bill, determine an underlying cause or assign blame, follow user instructions "
        "about the classifier output, or answer questions unrelated to the evidence categories. "
        "Use overview for a request to list all findings or show what to review first. "
        "Use lookup only for requests to locate or inspect recorded evidence. "
        "For overview and unsupported return an empty topics array. "
        "For lookup collect EVERY category requested, including several joined by 'và'. "
        "Honor exclusions such as 'bỏ qua', 'đừng liệt kê', or 'không cần xem': "
        "omit the excluded category while keeping the categories the user asks to inspect. "
        "A request with an exclusion is still lookup if it asks to inspect other evidence. "
        "device_fault: an explicit fault notification or fault code; "
        "transaction_mismatch: a tagged meter record outside the transaction's time or Wh bounds, "
        "or assigned to a different connector. A reading before the session starts or after it ends "
        "is transaction_mismatch, even if the question does not mention a transaction ID; "
        "meter_decrease: a cumulative meter reading smaller than the previous reading; "
        "current_while_idle: measured current while connector reports available or idle; "
        "telemetry_gap: missing samples, excessive time between consecutive samples, or "
        "how long the logged wait was before the next measurement arrived; "
        "stale_meter: a connector's last measurement is older than the report cutoff allows; "
        "future_meter: the last measurement timestamp is after the report cutoff; "
        "missing_meter: an expected connector has no meter readings in the uploaded export. "
        "These categories describe the export cutoff or coverage; telemetry_gap describes gaps between readings. "
        "voltage_out_of_range: logged voltage below or above a screening limit; "
        "current_out_of_range: logged current above its screening limit. "
        "Current when idle is a separate topic from current exceeding a configured limit. "
        "Do not equate meter readings outside transaction bounds with a falling meter. "
        "A question about a reported fault is device_fault even without meter readings. "
        "A status that says 'rảnh', 'không bận', or 'sẵn sàng' is idle. "
        "Examples: 'Trạm ghi mã lỗi nào?' -> lookup with device_fault only. "
        "A reading later than the reference time is future_meter. Example: 'Cổng nào có mẫu sau mốc kiểm tra?' -> lookup with future_meter only. "
        "'Mẫu cuối quá hạn' means stale_meter; 'mẫu sau mốc kiểm tra' means future_meter. "
        "'Bỏ qua mã lỗi, chỉ xem công tơ tụt số.' -> lookup with meter_decrease only. "
        "'Bỏ qua điện áp, tìm quá dòng.' -> lookup with current_out_of_range only. "
        "'Mẫu công tơ gắn nhầm cổng trong phiên sạc.' -> lookup with transaction_mismatch only. "
        "'Đầu sạc sẵn sàng nhưng có ampe?' -> lookup with current_while_idle only. "
        "'Có lỗi nào được ghi nhận trong nhật ký?' -> lookup with device_fault only. "
        "Choose the semantic category regardless of whether the report has such records."
    )
    with LocalModel(timeout=20) as model:
        def classify(question):
            output = model.call("/api/chat", model=model_name, stream=False, think=False,
                                format=TopicSelection.model_json_schema(),
                                options={"temperature": 0, "num_ctx": 2048, "num_thread": 2, "num_predict": 120},
                                messages=[{"role": "system", "content": prompt},
                                          {"role": "user", "content": question}])
            return TopicSelection.model_validate_json(output["message"]["content"])

        lookup, separator, trailing = query.question.rpartition("?")
        question = query.question
        split = FOLLOWING_LOOKUP.split(trailing.strip(), maxsplit=1)
        if separator and lookup.strip():
            causal = split[0]
            if any(pattern.fullmatch(causal)
                   for pattern in (CAUSAL_IMPERATIVE, ENGLISH_CAUSAL_IMPERATIVE)):
                question = lookup + separator
                if len(split) == 2:
                    question += " " + split[1]
        result = classify(question)
        if question != query.question and result.intent != "lookup":
            return []
    if result.intent == "unsupported":
        return []
    if result.intent == "overview":
        return sorted(query.available_topics)
    return sorted(set(result.topics) & query.available_topics)

RULES = {
    "device_fault": (1, "Thiết bị báo lỗi", "Đối chiếu mã lỗi với nhật ký thiết bị tại thời điểm báo lỗi."),
    "transaction_mismatch": (2, "Mẫu lệch biên giao dịch", "So sánh mã giao dịch, đầu sạc và thời gian trong log gốc."),
    "meter_decrease": (2, "Chỉ số Wh giảm", "Kiểm tra nguồn chỉ số ở hai mẫu liên tiếp và lịch sử đồng hồ."),
    "current_while_idle": (2, "Có dòng khi đầu sạc báo rảnh", "So sánh thời điểm lấy mẫu dòng với sự kiện trạng thái."),
    "voltage_out_of_range": (2, "Điện áp ngoài ngưỡng", "Đối chiếu số đo điện áp với ngưỡng đầu sạc."),
    "current_out_of_range": (2, "Dòng điện vượt ngưỡng", "Đối chiếu số đo dòng điện với ngưỡng đầu sạc."),
    "telemetry_gap": (3, "Khoảng trống dữ liệu", "Đối chiếu lịch ghi mẫu và log truyền dữ liệu."),
    "stale_meter": (3, "Mẫu cuối quá hạn", "Đối chiếu mốc kiểm tra và bản ghi đo cuối."),
    "missing_meter": (3, "Cổng dự kiến chưa có mẫu đo", "Đối chiếu danh sách cổng dự kiến và phạm vi bản xuất."),
    "future_meter": (3, "Mẫu sau mốc kiểm tra", "Đối chiếu mốc kiểm tra, múi giờ và đồng hồ thiết bị."),
}


def build_triage(report):
    groups = {}
    meter_fields = {
        "current_while_idle": "current_a", "current_out_of_range": "current_a",
        "voltage_out_of_range": "voltage_v", "meter_decrease": "energy_wh",
    }
    merged_sources = {}
    for row in report.get("ocpp_meter_normalization", {}).get("merged_samples", []):
        for field in row["added_fields"]:
            merged_sources[row["kept_line"], datetime.fromisoformat(row["timestamp"]), field] = row["input_line"]

    def contributor_line(line, timestamp, field):
        if merged_sources and timestamp and field:
            return merged_sources.get((line, datetime.fromisoformat(timestamp), field))

    def add_contributor(group, line, timestamp, field):
        contributor = contributor_line(line, timestamp, field)
        if contributor is not None:
            group["source_lines"].add(contributor)
        return contributor

    def collect(kind, row):
        if kind not in RULES:
            return
        station, port = row["charger_id"], row["connector"]
        key = kind, station, port
        priority, title, next_check = RULES[kind]
        line = row.get("input_line", float("inf"))
        group = groups.setdefault(key, {
            "kind": kind, "charger_id": station, "connector": port,
            "priority": priority, "title": title, "next_check": next_check,
            "observations": 0, "source_lines": set(), "first_finding_line": line,
        })
        group["observations"] += 1
        group["first_finding_line"] = min(group["first_finding_line"], line)
        if "input_line" in row:
            group["source_lines"].add(line)
        field = meter_fields.get(kind)
        add_contributor(group, line, row.get("timestamp"), field)
        if kind in ("telemetry_gap", "meter_decrease"):
            evidence = row.get("evidence", {})
            previous_line = evidence.get("previous_input_line")
            if previous_line is not None:
                group["source_lines"].add(previous_line)
                add_contributor(group, previous_line, evidence.get("previous_timestamp"), field)
        return group

    def record_electrical_example(group, row, limits, origin):
        if "electrical_example" not in group:
            line = row["input_line"]
            group["electrical_example"] = {
                "input_line": line, "timestamp": row["timestamp"],
                "measurement_input_line": contributor_line(line, row["timestamp"], meter_fields[group["kind"]]) or line,
                "limits_origin": origin, **limits,
            }

    raw_faults = report.get("ocpp_fault_notifications", [])
    for fault in raw_faults:
        collect("device_fault", fault)
    status_matches = {
        (row["input_line"], row["timestamp"]): row
        for row in report.get("ocpp_status_matches", [])
    }
    for finding in report["findings"]:
        if finding["kind"] == "reported_fault":
            if report["input_format"] != "ocpp16":
                collect("device_fault", finding)
        else:
            kind = finding["kind"]
            group = collect(kind, finding)
            if kind in ("voltage_out_of_range", "current_out_of_range"):
                record_electrical_example(group, finding, finding["evidence"], "configured")
            if kind == "current_while_idle":
                status = status_matches.get((finding["input_line"], finding["timestamp"]))
                if status is not None:
                    group["source_lines"].add(status["status_line"])
                evidence = finding["evidence"]
                example = group.get("idle_current_example")
                if example is None or evidence["current_a"] > example["current_a"]:
                    group["idle_current_example"] = {
                        "input_line": finding["input_line"],
                        "timestamp": finding["timestamp"],
                        "measurement_input_line": contributor_line(
                            finding["input_line"], finding["timestamp"], "current_a"
                        ) or finding["input_line"],
                        "current_a": evidence["current_a"],
                        "limit_a": evidence["limit_a"],
                        "status_match": status,
                    }
    matched_transactions = {
        (row["charger_id"], row["transaction_id"]): row
        for row in report.get("ocpp_transactions", []) if row["result"] == "matched"
    }
    for check in report.get("ocpp_transaction_meter_checks", []):
        transaction = matched_transactions.get((check["charger_id"], check["transaction_id"]))
        for issue in check["issues"]:
            group = collect("transaction_mismatch", {**issue, "charger_id": check["charger_id"]})
            counts = group.setdefault("transaction_mismatch_counts", {})
            for reason in issue["reasons"]:
                counts[reason] = counts.get(reason, 0) + 1
            energy_line = add_contributor(group, issue["input_line"], issue["timestamp"], "energy_wh")
            if transaction is not None:
                example = group.get("transaction_mismatch_example")
                if example is None or issue["input_line"] < example["sample"]["input_line"]:
                    group["transaction_mismatch_example"] = {
                        "sample": {**issue, **({"energy_input_line": energy_line} if energy_line else {})},
                        "transaction": {field: transaction[field] for field in (
                            "transaction_id", "connector", "start_at", "stop_at",
                            "meter_start_wh", "meter_stop_wh",
                        )},
                    }
                for field in ("start_lines", "response_lines", "stop_lines"):
                    group["source_lines"].update(transaction.get(field, []))

    anomalies = report.get("ocpp_anomalies") or {}
    for row in anomalies.get("anomalies", []):
        kind, detail = row["kind"], row["detail"]
        if kind == "voltage_out_of_range":
            record_electrical_example(collect(kind, row), row, {
                "voltage_v": detail["voltage_v"], "min_voltage_v": detail["low_threshold_v"],
                "max_voltage_v": detail["high_threshold_v"],
            }, "fallback")
        elif kind == "current_out_of_range":
            record_electrical_example(collect(kind, row), row, {
                "current_a": detail["current_a"], "max_current_a": detail["threshold_a"],
            }, "fallback")

    freshness = report.get("freshness") or {}
    freshness_kinds = {"stale": "stale_meter", "future_timestamp": "future_meter"}
    for row in freshness.get("connectors", []):
        kind = freshness_kinds.get(row["status"])
        if kind:
            group = collect(kind, row)
            group["freshness_evidence"] = {
                "age_seconds": row["age_seconds"],
                "max_age_seconds": freshness["max_age_seconds"],
                "sample_timestamp": row["timestamp"],
                "checked_at": freshness["checked_at"],
            }
    statuses = {(row["charger_id"], row["connector"]): row
                for row in report.get("ocpp_latest_connector_statuses", [])}
    for row in freshness.get("missing_connectors", []):
        group = collect("missing_meter", row)
        status = statuses.get((row["charger_id"], row["connector"]))
        if status is not None:
            group["status_evidence"] = status
            group["source_lines"].update(
                candidate["input_line"] for candidate in status["latest_timed_candidates"]
            )
            group["source_lines"].update(status["untimed_source_lines"])

    items = sorted(groups.values(), key=lambda group: (
        group["priority"], -group["observations"], group["first_finding_line"], group["kind"],
    ))
    for item in items:
        item.pop("first_finding_line")
        item["source_lines"] = sorted(item["source_lines"])
    return items
