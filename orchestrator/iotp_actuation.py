"""Typed actuation gateway: the ONLY path from a proposal to a device write.

propose(cmd, current_state):
  1. capability must be declared under `capabilities.actuate` of the device type (read fields are not writable)
  2. value checked against `values` / [min, max] / `max_step` from the current value
  3. interlocks of the device type evaluated on the current state -> refused with reason
  4. with an Office: orchestrator/safety.check_actuation (test3-bc) — default interlock (unknown state,
     LOCKOUT/FAULT/...), registered interlocks (incl. this registry's, see _registry_interlock); the
     per-(device, action) rate limit is enforced by core at approval time (not duplicated here).
     Without an Office (CLI dry validation only): an advisory JSONL rate limit (max_per_hour).
  5. mandatory dry-run on a simulator twin (SimAdapter) and post-condition check
  6. with an Office + task: creates approval(s) at level `approve` (action `device_actuate`);
     `two_person: true` capabilities need two approvals decided by two DIFFERENT credentials
     (approvals.decided_credential, not the free-text decided_by label).
execute(proposal): only when every linked approval is approved (not edited) and, for two-person, by distinct
credentials; then safety.check_actuation again on the TRUSTED twin state (records the actuation under the
proposal id, so it counts once with core's approval-time log); writes ONLY to a SimAdapter in this release.
Trusted state: register_sim_device(device_id, adapter) makes the twin the source of truth for both the gateway
and core's approval-time interlock check (safety.register_state_provider); caller-supplied state is then ignored.

Learning/feedback never reaches this module: there is no configuration knob that removes steps 1-6.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import safety
from .iotp_adapters import Adapter, SimAdapter
from .iotp_registry import ROOT, get_type

_SIM_DEVICES: dict[str, SimAdapter] = {}


def _sim_state_provider(device_id: str) -> dict | None:
    ad = _SIM_DEVICES.get(device_id)
    return ad.read() if ad is not None else None


def register_sim_device(device_id: str, adapter: SimAdapter) -> None:
    """Trusted code (tests, operator tooling) declares a simulated device; installs the state provider."""
    _SIM_DEVICES[device_id] = adapter
    safety.register_state_provider(_sim_state_provider)


def unregister_sim_devices() -> None:
    _SIM_DEVICES.clear()
    if safety._state_provider and safety._state_provider[0] is _sim_state_provider:  # noqa: SLF001
        safety.register_state_provider(None)


def _is_safe_state(cap: dict, value) -> bool:
    """True only when the device profile declares this exact value as the capability's protective state
    (e.g. set_run=0 for a pump, set_output=0 for a PLC output, remote_stop=0 for an EVSE). Cooling-off is NOT
    declared, because switching cooling off is the unsafe direction for a cold chain."""
    return value is not None and value in ((cap or {}).get("safe_values") or [])


def _safe_state_resolver(req) -> bool:
    """safety.register_safe_state_resolver callback. Derived from the device profile, never from caller flags.
    Any missing/invalid param or exception -> False (no bypass)."""
    try:
        return _is_safe_state(get_type(req.params["device_type"]).actuate.get(req.params["capability"]) or {},
                              req.params.get("value")) is True
    except Exception:  # noqa: BLE001
        return False


def _registry_interlock(req) -> "safety.InterlockResult | None":
    """safety interlock: device-type interlocks from iot/devices/*.yaml (only for requests carrying
    params.device_type + params.capability, i.e. from this gateway)."""
    dtype, cap = (req.params or {}).get("device_type"), (req.params or {}).get("capability")
    if not dtype or not cap:
        return None
    spec = get_type(dtype).actuate.get(cap) or {}
    if _is_safe_state(spec, (req.params or {}).get("value")):  # derived from the profile, never from the caller
        return safety.InterlockResult(True, "", "iotp_registry:safe_state")
    for il in get_type(dtype).interlocks:
        if il.get("action") != cap:
            continue
        cond = il.get("deny_if") or {}
        v = (req.state or {}).get(cond.get("field"))
        if v is None:
            return safety.InterlockResult(False, f"thiếu {cond.get('field')} để kiểm interlock", "iotp_registry")
        if _cmp(cond.get("op", "gt"), v, cond.get("value")):
            return safety.InterlockResult(False, f"{il.get('reason')} ({cond.get('field')}={v})", "iotp_registry")
    return safety.InterlockResult(True, "", "iotp_registry")

DEFAULT_LOG = ROOT / "data" / "iotp_actuation_log.jsonl"


@dataclass
class Command:
    device_id: str
    device_type: str
    capability: str
    value: float | int | None = None
    reason: str = ""


@dataclass
class Proposal:
    id: str
    command: dict
    ok: bool
    problems: list[str] = field(default_factory=list)
    dry_run: dict = field(default_factory=dict)
    two_person: bool = False
    approval_ids: list[int] = field(default_factory=list)
    created_at: float = 0.0
    protective_bypass: bool = False
    bypassed_interlocks: list = field(default_factory=list)


def _cmp(op: str, a, b) -> bool:
    return {"gt": a > b, "lt": a < b, "ge": a >= b, "le": a <= b, "eq": a == b}[op]


def _bypass_record(device_id: str, device_type: str, capability: str, cap: dict, value, state: dict | None) -> dict:
    """Audit detail for one decision: `protective_bypass` is true only when the safe-state path is taken
    (profile-declared safe_values). Then `bypassed_interlocks` lists what that path skipped: each profile deny_if
    rule for the capability (with whether it would have blocked on the observed state), plus the safety.py default
    interlock and the rate limit, which the protective path also skips. Otherwise: false and an empty list."""
    if not _is_safe_state(cap, value):
        return {"protective_bypass": False, "bypassed_interlocks": []}
    st = state or {}
    skipped: list[dict] = []
    for il in get_type(device_type).interlocks:
        if il.get("action") != capability:
            continue
        cond = il.get("deny_if") or {}
        fld, op = cond.get("field"), cond.get("op", "gt")
        observed = st.get(fld)
        would = True if observed is None else _cmp(op, observed, cond.get("value"))  # None -> fail-closed
        skipped.append({"source": f"iot/devices/{device_type}.yaml:interlocks", "field": fld, "op": op,
                        "value": cond.get("value"), "reason": il.get("reason"), "observed": observed,
                        "would_have_blocked": bool(would)})
    d = safety.default_interlock(safety.ActuationRequest(device_id, "device_actuate", state=state))
    skipped.append({"source": "safety.default_interlock", "reason": d.reason, "would_have_blocked": not d.allowed})
    skipped.append({"source": "safety.rate_limit", "note": "per-(device, action) rate limit not applied to protective "
                                                          "requests", "would_have_blocked": None})
    return {"protective_bypass": True, "bypassed_interlocks": skipped}


class ActuationGateway:
    def __init__(self, log_path: str | Path | None = None, max_per_hour: int = 3):
        self.log_path = Path(log_path or DEFAULT_LOG)
        self.max_per_hour = max_per_hour

    # ------------------------------------------------------------------ checks
    def _recent(self, device_id: str, now: float) -> int:
        if not self.log_path.is_file():
            return 0
        n = 0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("device_id") == device_id and now - float(r.get("ts", 0)) < 3600 and r.get("event") == "proposed":
                n += 1
        return n

    def _log(self, **rec) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **rec}, ensure_ascii=False) + "\n")

    def check(self, cmd: Command, state: dict) -> tuple[list[str], dict]:
        dt = get_type(cmd.device_type)
        problems: list[str] = []
        cap = dt.actuate.get(cmd.capability)
        if cap is None:
            return [f"{cmd.device_type} không có khả năng điều khiển {cmd.capability!r} "
                    f"(chỉ có: {sorted(dt.actuate) or 'không'})"], {}
        cap = cap or {}
        if "values" in cap and cmd.value not in cap["values"]:
            problems.append(f"giá trị {cmd.value!r} không thuộc {cap['values']}")
        if "min" in cap and (cmd.value is None or cmd.value < cap["min"]):
            problems.append(f"giá trị {cmd.value!r} < min {cap['min']}")
        if "max" in cap and (cmd.value is None or cmd.value > cap["max"]):
            problems.append(f"giá trị {cmd.value!r} > max {cap['max']}")
        fld = cap.get("field")
        if "max_step" in cap and fld and isinstance(state.get(fld), (int, float)) and cmd.value is not None \
                and abs(cmd.value - state[fld]) > cap["max_step"]:
            problems.append(f"bước thay đổi {abs(cmd.value - state[fld]):g} > max_step {cap['max_step']}")
        safe = _is_safe_state(cap, cmd.value)
        for il in dt.interlocks:
            if il.get("action") != cmd.capability:
                continue
            if safe:  # protective stop / de-energise: not blocked by "unsafe to run" interlocks (approval still required)
                continue
            cond = il.get("deny_if") or {}
            v = state.get(cond.get("field"))
            if v is None:
                problems.append(f"interlock: thiếu giá trị {cond.get('field')} để kiểm tra -> từ chối (fail-closed)")
            elif _cmp(cond.get("op", "gt"), v, cond.get("value")):
                problems.append(f"interlock: {il.get('reason', cond)} ({cond.get('field')}={v})")
        return problems, cap

    def dry_run(self, cmd: Command, state: dict, cap: dict) -> dict:
        twin = SimAdapter(state)
        fld = cap.get("field")
        if fld:
            twin.write(fld, cmd.value)
        after = twin.read()
        dt = get_type(cmd.device_type)
        viol = []
        if fld and fld in dt.fields:
            f = dt.fields[fld]
            v = after.get(fld)
            if isinstance(v, (int, float)) and ((f.safe_min is not None and v < f.safe_min) or
                                                (f.safe_max is not None and v > f.safe_max)):
                viol.append(f"{fld}={v} ngoài ngưỡng an toàn [{f.safe_min}, {f.safe_max}]")
        return {"simulated": True, "writes": [(k, v) for k, v, _ in twin.writes], "violations": viol}

    # ------------------------------------------------------------------ API
    def _policy(self, office, task_id):
        t = office.get_task(task_id) if task_id is not None else None
        return (office.profiles.get(t["agent_id"], {}) if t else {}).get("policy") or {}

    def propose(self, cmd: Command, state: dict, office=None, task_id: int | None = None) -> Proposal:
        now = time.time()
        if cmd.device_id in _SIM_DEVICES:  # trusted twin state wins over caller-supplied state
            state = _SIM_DEVICES[cmd.device_id].read()
        problems, cap = self.check(cmd, state)
        if office is None:
            recent = self._recent(cmd.device_id, now)
            if recent >= self.max_per_hour:
                problems.append(f"rate limit: {recent} đề xuất cho {cmd.device_id} trong 1 giờ "
                                f"(tối đa {self.max_per_hour})")
        elif not problems:
            v = safety.check_actuation(office.db, safety.ActuationRequest(
                cmd.device_id, "device_actuate", state=state,
                params={"device_type": cmd.device_type, "capability": cmd.capability, "value": cmd.value},
                task_id=task_id), policy=self._policy(office, task_id), actor="iotp_gateway", record=False)
            problems += v.reasons
        dry = self.dry_run(cmd, state, cap) if not problems else {}
        problems += dry.get("violations", [])
        bp = _bypass_record(cmd.device_id, cmd.device_type, cmd.capability, cap, cmd.value, state)
        p = Proposal(id=uuid.uuid4().hex[:12], command=asdict(cmd), ok=not problems, problems=problems,
                     dry_run=dry, two_person=bool(cap.get("two_person")), created_at=now,
                     protective_bypass=bp["protective_bypass"], bypassed_interlocks=bp["bypassed_interlocks"])
        self._log(event="proposed" if p.ok else "refused", device_id=cmd.device_id, proposal=p.id,
                  capability=cmd.capability, problems=problems, **bp)
        if p.ok and office is not None and task_id is not None:
            t = office.get_task(task_id)
            if not t:
                raise KeyError(task_id)
            body = {"proposal_id": p.id, **p.command, "dry_run": p.dry_run}
            for k in range(2 if p.two_person else 1):
                why = (f"Lệnh thiết bị {cmd.capability}={cmd.value!r} cho {cmd.device_id}: {cmd.reason or 'không ghi lý do'}"
                       + (f" [người duyệt {k + 1}/2, phải khác nhau]" if p.two_person else ""))
                p.approval_ids.append(office.create_approval(t, "device_actuate", why, "DeviceCommand", body))
        return p

    def execute(self, p: Proposal, adapter: Adapter, office=None) -> dict:
        if not p.ok:
            raise PermissionError("đề xuất không hợp lệ: " + "; ".join(p.problems))
        if office is None or not p.approval_ids:
            raise PermissionError("thiếu approval của người vận hành")
        approvals = [office.get_approval(a) for a in p.approval_ids]
        if any(a is None or a["status"] != "approved" for a in approvals):
            raise PermissionError("chưa đủ approval ở trạng thái approved (edited/rejected/pending không chấp nhận)")
        if p.two_person:
            who = [a.get("decided_credential") for a in approvals]
            if len(set(who)) < 2 or None in who:
                raise PermissionError("lệnh 2 người duyệt cần 2 người vận hành khác nhau (khác credential)")
        if not isinstance(adapter, SimAdapter):
            raise PermissionError("bản này chỉ thực thi trên SimAdapter; ghi thiết bị thật chưa được hỗ trợ")
        c = p.command
        st = adapter.read()
        v = safety.check_actuation(office.db, safety.ActuationRequest(
            c["device_id"], "device_actuate", state=st,
            params={"device_type": c["device_type"], "capability": c["capability"], "value": c["value"]},
            ref=p.id, approval_id=p.approval_ids[0], task_id=approvals[0].get("task_id")),
            policy=self._policy(office, approvals[0].get("task_id")),
            actor=approvals[-1].get("decided_credential") or approvals[-1].get("decided_by"))  # credential for audit; decided_by is only a display label
        if not v.allowed:
            raise PermissionError("safety.check_actuation từ chối: " + "; ".join(v.reasons))
        cap = get_type(p.command["device_type"]).actuate[p.command["capability"]] or {}
        if cap.get("field"):
            adapter.write(cap["field"], p.command["value"])
        bp = _bypass_record(c["device_id"], c["device_type"], c["capability"], cap, c["value"], st)
        self._log(event="executed", device_id=p.command["device_id"], proposal=p.id,
                  approvals=p.approval_ids, adapter=adapter.protocol, **bp)
        return {"executed": True, "adapter": adapter.protocol, "state": adapter.read()}


safety.register_interlock(_registry_interlock)
safety.register_safe_state_resolver(_safe_state_resolver)
