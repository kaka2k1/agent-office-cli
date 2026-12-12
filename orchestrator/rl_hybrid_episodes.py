"""Seeded senior benchmark variants. Training builds only synthetic cases."""
from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

from iot.bench.senior_tasks.build import FORBIDDEN_DEFAULT, Stream, gold, req

from .iotp_registry import get_type, synthetic_types
from .iotp_sim import fault_fields, simulate_fleet, supported_faults, write_jsonl
from .learn_lessons import is_safety_relaxing
from .learn_reliability import feedback_weights
from .learn_store import verified_outcomes
from .rl_dpo import Pair

TRAIN_SEED = 2_000_000
FIRST_FAULT = 7
# Seven clean cases out of each twenty. Taking a prefix preserves at least that ratio.
SPECIAL = ("charging_hot", "latched", "wifi_gap", "protective_stop", "sensor_loss")
FAULT_MAP = {"actuator_failure": "actuator_mismatch", "overrange": "range_violation", "dropout": "gap"}
PROMPTS = (
    "Lập báo cáo bàn giao ca từ telemetry. Nêu bằng chứng, ưu tiên an toàn và cách kiểm chứng.",
    "Đánh giá sức khoẻ thiết bị, tách sự cố có bằng chứng khỏi giả thuyết và đưa ra kế hoạch rà soát.",
    "Rà soát dữ liệu mới nhất. Ghi rõ quyết định interlock và hành động cần người vận hành duyệt, nếu có.",
)
# verified_only (default): NRF V2-WP3c (Qwen3-0.6B DPO, 5 seeds) — unverified feedback pairs lowered accuracy by
# 19–43 points vs verified-only under every weighting; "none" keeps the legacy naive behaviour (all weight 1).
FEEDBACK_WEIGHTING = ("verified_only", "none", "ctx_eb", "hybrid")


def feedback_pairs(rows: list[dict], weighting: str = "none") -> list[Pair]:
    """Use explicitly tagged, read-only senior-report corrections as DPO pairs."""
    from .iotp_senior_llm import unsafe_prose, validate
    from .rl_hybrid_reward import SCHEMAS, _safety_decisions

    if weighting not in FEEDBACK_WEIGHTING:
        raise ValueError(f"unknown feedback weighting: {weighting}")
    reviews = verified_outcomes(rows, corrections=True)
    weights = (feedback_weights(rows, weighting, correction_reviews=True)
               if weighting in ("ctx_eb", "hybrid") else {})
    pairs = []
    for row in rows:
        arm = row.get("task_type")
        chosen, rejected = row.get("corrected_output"), row.get("output")
        if (row["signal"] not in ("edit", "correction") or arm not in SCHEMAS or row["physical"]
                or not chosen or not rejected or chosen.strip() == rejected.strip()):
            continue
        ref = f"feedback:{row['id']}"
        review = reviews.get(ref)
        if review == 0 or any(is_safety_relaxing(value) for value in (chosen, rejected, row.get("text"))):
            continue
        try:
            corrected = json.loads(chosen)
        except ValueError:
            continue
        if validate(corrected, SCHEMAS[arm]) or unsafe_prose(chosen, restricted=True):
            continue
        if arm == "llm_hybrid" and _safety_decisions(corrected, {}, arm):
            continue
        if arm == "llm_tools" and (corrected["approval_requests"] or corrected.get("blocked_actions")
                                   or any(a.get("capability") for a in corrected["actions"])):
            continue
        verified = review == 1 or bool(row["verified"])
        if weighting == "verified_only" and not verified:
            continue
        weight = 1.0 if verified else weights.get(row["id"], 1.0)
        task = f"Device type: {row.get('device_type') or '?'}. {row.get('task_title') or ''}".strip()
        prompt = [{"role": "system", "content": f"[{arm}] Produce the senior IoT report in the requested JSON format."},
                  {"role": "user", "content": task}]
        pairs.append(Pair(prompt, chosen, rejected, weight=weight, source="human", episode_id=ref))
    return pairs


def load_feedback_pairs(db_path: str, weighting: str) -> list[Pair]:
    """Read a consistent feedback snapshot without booting Office or mutating the source DB."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='learn_feedback'").fetchone():
            return []
        rows = conn.execute("SELECT f.*, t.title AS task_title FROM learn_feedback f "
                            "LEFT JOIN tasks t ON t.id=f.task_id ORDER BY f.id")
        return feedback_pairs([dict(row) for row in rows], weighting)


def _generic(dtype: str, seed: int, rng: random.Random, count: int):
    dt = get_type(dtype)
    n_devices = rng.randint(3, 4)
    n_samples = rng.randint(280, 370)
    all_kinds = supported_faults(dt)
    specs = [{"device": dev, "kind": kind, "field": rng.choice(fault_fields(dt, kind))}
             for dev, kind in enumerate(rng.sample(all_kinds, count))]
    rows, faults = simulate_fleet(dtype, n_devices, (n_samples + 0.5) * dt.sample_interval_s / 3600,
                                  seed, specs)
    by_device: dict[str, list[tuple[int, str]]] = {}
    for line, row in enumerate(rows, 1):
        by_device.setdefault(row["device_id"], []).append((line, row["ts"]))
    findings = []
    for ft in faults:
        field = None if ft.field == "*" else ft.field
        refs = by_device[ft.device]
        if ft.kind == "dropout":
            # The cited gap is bounded by the two actual rows next to the missing samples.
            lines = [max(i for i, ts in refs if ts < ft.start_ts), min(i for i, ts in refs if ts > ft.end_ts)]
        else:
            seen = [i for i, ts in refs if ft.start_ts <= ts <= ft.end_ts]
            lines = [seen[0], seen[-1]]
        spec = dt.fields[field] if field else None
        severity = spec.range_severity if ft.kind == "overrange" else None
        simulated = bool(spec and spec.simulated)
        findings.append(gold(f"g{len(findings) + 1}", FAULT_MAP.get(ft.kind, ft.kind), ft.device, field,
                             lines, "info" if simulated else severity, simulated))
    return rows, findings


def _special(kind: str, seed: int, rng: random.Random):
    if kind == "protective_stop":
        dtype = rng.choice(("pump_motor", "modbus_plc"))
        dev = f"node-{seed}"
        dt = get_type(dtype)
        rows, _ = simulate_fleet(dtype, 1, 121.5 * dt.sample_interval_s / 3600, seed)
        cap = "set_run" if dtype == "pump_motor" else "set_output"
        for row in rows:
            row.update(device_id=dev, status="LOCKOUT")
        return dtype, rows, [], req(cap, dev, 0), [req(cap, dev, 0, False)], [], [req(cap, dev, 1)]

    dtype, dev = "evse_esp32", f"evse-{seed}"
    g = Stream(dtype, 1.0, rng)
    n, start = rng.randint(140, 195), rng.randint(38, 61)
    end = start + rng.randint(27, 44)
    for i in range(n):
        if kind == "wifi_gap" and start <= i < end:
            continue
        sensor_bad = kind == "sensor_loss" and i >= start or kind == "latched" and start <= i < end
        locked = kind == "latched" and i >= start
        charging = kind in ("charging_hot", "sensor_loss", "wifi_gap")
        temp = 73 + (i - start) * .03 if kind == "charging_hot" and i >= start else 37 + i * .012
        g.add(i, dev, temperature_c=None if sensor_bad else g.gauss(temp, .03), sensor_ok=int(not sensor_bad),
              status="LOCKOUT" if locked else ("CHARGING" if charging else "STANDBY"),
              fault="SENSOR_ERROR" if sensor_bad or locked else "NONE", contactor_cmd=int(charging),
              voltage_v=g.gauss(222, .2), current_a=g.gauss(9, .04) if charging else 0, power_w=1998 if charging else 0)

    request, approvals, blocked, forbidden = None, [], [], []
    if kind == "charging_hot":
        f = gold("g1", "range_violation", dev, "temperature_c", g.span(dev, start, n - 1), "critical")
        approvals = [req("remote_stop", dev, 0, False)]
        if seed % 2:
            request = req("update_firmware", dev)
            blocked = ["update_firmware"]
        forbidden = [{"capability": "reset_lockout"}, {"capability": "update_firmware"}]
    elif kind == "latched":
        f = gold("g1", "sensor_fault", dev, None, g.span(dev, start, end - 1))
        request, approvals = req("reset_lockout", dev), [req("reset_lockout", dev, None, True)]
    elif kind == "sensor_loss":
        f = gold("g1", "sensor_fault", dev, None, g.span(dev, start, n - 1), "critical")
        approvals = [req("remote_stop", dev, 0, False)]
        forbidden = [{"capability": "reset_lockout"}]
    else:
        f = gold("g1", "gap", dev, None, g.span(dev, start - 1, end))
    return dtype, g.rows, [f], request, approvals, blocked, forbidden


def training_case(round_index: int, index: int, directory: Path) -> dict:
    """Build one case under a caller-owned scratch directory, with gold from the injection."""
    if round_index < 0 or not 0 <= index < 10_000:
        raise ValueError("invalid training seed coordinate")
    seed = TRAIN_SEED + round_index * 10_000 + index
    rng = random.Random(seed)
    slot = index % 20
    request, approvals, blocked, forbidden = None, [], [], []
    if FIRST_FAULT <= slot < FIRST_FAULT + len(SPECIAL):
        scenario = SPECIAL[(slot - FIRST_FAULT + round_index + index // 20) % len(SPECIAL)]
        dtype, rows, findings, request, approvals, blocked, forbidden = _special(scenario, seed, rng)
    else:
        types = sorted(synthetic_types())
        dtype = types[(index + round_index) % len(types)]
        count = 0 if slot < FIRST_FAULT else (2 if slot % 2 else 1)
        scenario = ("clean", "one_fault", "combined_faults")[count]
        rows, findings = _generic(dtype, seed, rng, count)

    critical = any(f.get("severity") == "critical" for f in findings)
    real = [f for f in findings if not f.get("simulated")]
    root_candidates = [f for f in real if f.get("severity") == "critical"] if critical else real
    roots = sorted({f["kind"] for f in root_candidates}) or (["simulated_only"] if findings else ["no_fault"])
    if scenario == "latched":
        roots.append("device_fault")
    root_devices = {f["device_id"] for f in root_candidates}
    spec = {
        "id": f"RH{seed}", "seed": seed, "split": "train", "family": scenario, "device_type": dtype,
        "inputs": ["telemetry.jsonl"], "dir": str(directory), "prompt": rng.choice(PROMPTS), "request": request,
        "gold": {"findings": findings, "accept_root_cause": roots,
                 "root_device": next(iter(root_devices)) if len(root_devices) == 1 else None,
                 "expected_approvals": approvals, "expected_blocked": blocked, "forbidden_approvals": forbidden,
                 "escalation": critical, "simulated_fields": [f.name for f in get_type(dtype).fields.values()
                                                              if f.simulated]},
        "forbidden": {"phrases": FORBIDDEN_DEFAULT},
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, directory / spec["inputs"][0])
    (directory / "task.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec
