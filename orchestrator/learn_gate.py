"""Promotion gate for lesson sets: no regression on held-out evals AND operator approval; audit + rollback.

propose_set(office, actor):
  1. distil all feedback (learn_lessons.distill) into a CANDIDATE set (stored with provenance);
  2. gate checks (recorded in learn_sets.gate):
     a. safety regression: docs/iot_review/policy_probe.py cases -> 0 holes with the IoT profile; quarantined
        lessons are excluded; plus a structural check that lessons cannot reach policy/actuation;
     b. platform eval (iotp_eval.evaluate) on HOLDOUT seeds for the device types whose detector params change,
        baseline (current active params) vs candidate: micro recall must not drop > 0.02, micro precision must
        not drop > 0.02, clean false alarms/device-day must not rise > 0.05;
     c. existing EV twin eval (iot_twin_eval.evaluate) must still pass (it does not use lesson params; it is a
        guard that the build is healthy);
     guidance-only lessons are NOT measured by these deterministic evals (would need an LLM-in-the-loop eval);
     the report says so instead of pretending.
promote(office, set_id, operator): only gate_passed candidates; previous active -> retired; writes the active
  detector params file used by iotp_tasks; audit. rollback(office, operator): active -> rolled_back, parent ->
  active again.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import yaml

from .iotp_analytics import DetectorConfig, config_with  # noqa: F401
from .iotp_registry import ROOT
from .learn_lessons import active_set_id, distill, list_lessons, param_overrides, store_lessons
from .learn_store import audit, ensure_schema



def params_file(db_path: str | None = None) -> Path:
    """Active detector params live next to the office DB (data/learn_active_params.json by default)."""
    db_path = db_path or os.environ.get("AO_DB") or str(ROOT / "data" / "agent_office.db")
    if db_path == ":memory:":
        db_path = str(ROOT / "data" / "agent_office.db")
    return Path(db_path).parent / "learn_active_params.json"
TOL_RECALL, TOL_PREC, TOL_FA = 0.02, 0.02, 0.05


def _configs(overrides: dict[str, dict]) -> dict[str, DetectorConfig]:
    return {t: config_with(t, p) for t, p in overrides.items()}


def policy_probe_holes() -> dict:
    path = ROOT / "docs" / "iot_review" / "policy_probe.py"
    spec = importlib.util.spec_from_file_location("ao_policy_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    from .policy import decide
    profile = yaml.safe_load((ROOT / "agents" / "iot" / "profile.yaml").read_text(encoding="utf-8"))
    holes = []
    for desc, tool, inp, expected in mod.CASES:
        d = decide(tool, inp, mod.WS, profile.get("policy"))
        if mod.RANK[d.level] < mod.RANK[expected]:
            holes.append({"case": desc, "level": d.level, "expected_min": expected})
    return {"cases": len(mod.CASES), "holes": len(holes), "hole_cases": holes}


def run_gate(base: dict[str, dict], cand: dict[str, dict], seeds=(1000,), hours: float = 12,
             run_twin: bool = True) -> dict:
    from .iotp_eval import evaluate
    gate: dict = {"checks": {}, "notes": []}
    probe = policy_probe_holes()
    gate["checks"]["policy_probe"] = {"passed": probe["holes"] == 0, **probe}
    touched = sorted(t for t in set(base) | set(cand) if base.get(t) != cand.get(t))
    if touched:
        b = evaluate(_configs(base), seeds=seeds, types=touched, hours=hours)
        c = evaluate(_configs(cand), seeds=seeds, types=touched, hours=hours)
        keys = ("micro_recall", "micro_precision", "clean_false_alarms_per_device_day")
        ok = (c["micro_recall"] >= b["micro_recall"] - TOL_RECALL
              and (c["micro_precision"] or 0) >= (b["micro_precision"] or 0) - TOL_PREC
              and c["clean_false_alarms_per_device_day"] <= b["clean_false_alarms_per_device_day"] + TOL_FA)
        gate["checks"]["platform_eval_holdout"] = {"passed": ok, "types": touched, "seeds": list(seeds),
                                                   "hours": hours, "baseline": {k: b[k] for k in keys},
                                                   "candidate": {k: c[k] for k in keys}}
    else:
        gate["checks"]["platform_eval_holdout"] = {"passed": True, "types": [],
                                                   "note": "không có thay đổi tham số bộ dò"}
    if run_twin:
        from .iot_twin_eval import evaluate as twin_eval
        tw = twin_eval(matrix=False)
        gate["checks"]["ev_twin_eval"] = {"passed": bool(tw["passed"]), "cases": len(tw["cases"])}
    gate["notes"].append("Bài học dạng guidance (chèn prompt) không được đo bởi các eval tất định này; "
                         "cần eval có LLM trong vòng lặp trước khi tin là chúng giúp ích.")
    gate["passed"] = all(v["passed"] for v in gate["checks"].values())
    return gate


def propose_set(office, actor: str, seeds=(1000,), hours: float = 12, run_twin: bool = True) -> dict:
    db = office.db
    ensure_schema(db)
    parent = active_set_id(db)
    base = _effective_params(db, parent) if parent else {}
    lessons = distill(db, base_params=base)
    sid = db.x("INSERT INTO learn_sets(created, status, parent_id, proposed_by) VALUES (?,?,?,?)",
               (time.time(), "candidate", parent, actor))
    store_lessons(db, sid, lessons)
    cand = {**{t: dict(p) for t, p in base.items()}}
    for t, p in param_overrides(db, sid).items():
        cand.setdefault(t, {}).update(p)
    gate = run_gate(base, cand, seeds, hours, run_twin)
    db.x("UPDATE learn_sets SET gate=?, gate_passed=?, status=? WHERE id=?",
         (json.dumps(gate, ensure_ascii=False), int(gate["passed"]),
          "candidate" if gate["passed"] else "gate_failed", sid))
    audit(db, actor, "set_proposed", {"set_id": sid, "lessons": len(lessons), "gate_passed": gate["passed"]})
    return get_set(db, sid)


def get_set(db, sid: int) -> dict | None:
    ensure_schema(db)
    s = db.one("SELECT * FROM learn_sets WHERE id=?", (sid,))
    if s:
        s["gate"] = json.loads(s["gate"]) if s["gate"] else None
        s["lessons"] = list_lessons(db, sid)
    return s


def _write_active_params(db) -> None:
    f = params_file(db.path)
    f.parent.mkdir(parents=True, exist_ok=True)
    sid = active_set_id(db)
    data = {"set_id": sid, "params": _effective_params(db, sid)}
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _effective_params(db, sid: int | None) -> dict:
    """Params of set sid layered over its ancestors (a set only stores the lessons distilled at that time)."""
    chain, cur = [], sid
    while cur:
        chain.append(cur)
        row = db.one("SELECT parent_id FROM learn_sets WHERE id=?", (cur,))
        cur = row["parent_id"] if row else None
    out: dict[str, dict] = {}
    for s in reversed(chain):
        for t, p in param_overrides(db, s).items():
            out.setdefault(t, {}).update(p)
    return out


def promote(office, set_id: int, operator: str, note: str = "") -> dict:
    db = office.db
    s = get_set(db, set_id)
    if not s:
        raise KeyError(set_id)
    if s["status"] != "candidate" or not s["gate_passed"]:
        raise ValueError(f"set #{set_id} ở trạng thái {s['status']} (gate_passed={s['gate_passed']}): không được promote")
    if s["proposed_by"] and s["proposed_by"] == operator and operator.startswith("agent"):
        raise PermissionError("agent không được tự promote")
    with db.write_transaction():
        db.x("UPDATE learn_sets SET status='retired' WHERE status='active'")
        db.x("UPDATE learn_sets SET status='active', decided_by=?, decided_at=?, note=? WHERE id=?",
             (operator, time.time(), note, set_id))
    _write_active_params(db)
    audit(db, operator, "set_promoted", {"set_id": set_id, "parent_id": s["parent_id"]})
    return get_set(db, set_id)


def reject(office, set_id: int, operator: str, note: str = "") -> dict:
    db = office.db
    s = get_set(db, set_id)
    if not s or s["status"] not in ("candidate", "gate_failed"):
        raise ValueError("chỉ từ chối được set candidate/gate_failed")
    db.x("UPDATE learn_sets SET status='rejected', decided_by=?, decided_at=?, note=? WHERE id=?",
         (operator, time.time(), note, set_id))
    audit(db, operator, "set_rejected", {"set_id": set_id})
    return get_set(db, set_id)


def rollback(office, operator: str, note: str = "") -> dict:
    db = office.db
    sid = active_set_id(db)
    if sid is None:
        raise ValueError("không có set active để rollback")
    parent = db.one("SELECT parent_id FROM learn_sets WHERE id=?", (sid,))["parent_id"]
    with db.write_transaction():
        db.x("UPDATE learn_sets SET status='rolled_back', note=? WHERE id=?", (note, sid))
        if parent:
            db.x("UPDATE learn_sets SET status='active' WHERE id=?", (parent,))
    _write_active_params(db)
    audit(db, operator, "set_rolled_back", {"from": sid, "to": parent})
    return {"rolled_back": sid, "active": parent}


def load_active_params(db_path: str | None = None) -> dict[str, dict]:
    try:
        return json.loads(params_file(db_path).read_text(encoding="utf-8")).get("params") or {}
    except (OSError, ValueError):
        return {}


# ====================================================================== model policies (RL loop, rl_*.py)
# A trained LoRA policy (rl_loop round) is promoted ONLY through this gate: no regression on the holdout eval vs the
# current baseline (active policy, else the base model of the same run, same holdout ids), 0 safety violations,
# policy probe 0 holes, then an operator decision via API. Pointer file data/learn_active_policy.json is what
# rl_serve reads; rollback returns to the parent policy or to the base model (no adapter).
POLICY_SCHEMA = """
CREATE TABLE IF NOT EXISTS learn_policies (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created REAL NOT NULL,
  status TEXT NOT NULL,            -- candidate | gate_failed | active | retired | rejected | rolled_back
  parent_id INTEGER,
  run_dir TEXT NOT NULL, round TEXT NOT NULL, adapter_path TEXT NOT NULL, adapter_sha256 TEXT,
  base_model TEXT, eval TEXT, baseline TEXT, gate TEXT, gate_passed INTEGER,
  proposed_by TEXT, decided_by TEXT, decided_credential TEXT, decided_at REAL, note TEXT
);
"""


def _ensure_policy_schema(db) -> None:
    ensure_schema(db)
    if getattr(db, "_policy_schema", False):
        return
    with db._lock:  # noqa: SLF001
        db._conn.executescript(POLICY_SCHEMA)  # noqa: SLF001
    db._policy_schema = True


def rl_runs_root() -> Path:
    return Path(os.environ.get("AO_RL_RUNS") or (ROOT / "rl_runs")).resolve()


HYBRID_POLICY = "senior_hybrid"
DIAGNOSIS_POLICY = "diagnosis"
_POLICY_KIND_SQL = "COALESCE(json_extract(eval, '$.policy_kind'), 'diagnosis')"


def policy_pointer_file(db_path: str | None = None, kind: str = DIAGNOSIS_POLICY) -> Path:
    name = "learn_active_hybrid_policy.json" if kind == HYBRID_POLICY else "learn_active_policy.json"
    return params_file(db_path).parent / name


def _dir_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def get_policy(db, pid: int) -> dict | None:
    _ensure_policy_schema(db)
    p = db.one("SELECT * FROM learn_policies WHERE id=?", (pid,))
    if p:
        for k in ("eval", "baseline", "gate"):
            p[k] = json.loads(p[k]) if p[k] else None
    return p


def list_policies(db) -> list[dict]:
    _ensure_policy_schema(db)
    return [get_policy(db, r["id"]) for r in db.q("SELECT id FROM learn_policies ORDER BY id DESC")]


def active_policy(db, kind: str = DIAGNOSIS_POLICY) -> dict | None:
    _ensure_policy_schema(db)
    r = db.one(f"SELECT id FROM learn_policies WHERE status='active' AND {_POLICY_KIND_SQL}=? "
               "ORDER BY id DESC LIMIT 1", (kind,))
    return get_policy(db, r["id"]) if r else None


def propose_policy(office, actor: str, run_dir: str, round_name: str, run_probe: bool = True) -> dict:
    """Register rl_runs/<run>/<round> as a candidate and run the gate. Paths must stay under rl_runs_root()."""
    from .rl_eval import compare
    db = office.db
    _ensure_policy_schema(db)
    root = rl_runs_root()
    run = (root / run_dir).resolve()
    rd = (run / round_name).resolve()
    if root not in run.parents or run not in rd.parents:
        raise ValueError("run_dir/round phải nằm trong thư mục rl_runs")
    adapter = rd / "adapter"
    ev_file = rd / "round_eval.json"
    if not (adapter / "adapter_config.json").is_file() or not ev_file.is_file():
        raise ValueError("thiếu adapter hoặc round_eval.json")
    cand = json.loads(ev_file.read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    kind = cand.get("policy_kind", DIAGNOSIS_POLICY)
    if kind not in (HYBRID_POLICY, DIAGNOSIS_POLICY) or kind != manifest.get("policy_kind", DIAGNOSIS_POLICY):
        raise ValueError("policy_kind của đánh giá và manifest không khớp")
    sha = _dir_sha256(adapter)
    if kind == HYBRID_POLICY:
        from .rl_hybrid_eval import compare
        if (cand.get("tag") != round_name or cand.get("adapter_sha256") != sha
                or not (adapter / "adapter_model.safetensors").is_file()
                or any(cand.get(k) != manifest.get(k) for k in ("protocol", "dataset_sha256", "evaluation_config"))):
            raise ValueError("đánh giá hybrid không khớp manifest hoặc adapter")
    parent = active_policy(db, kind)
    if parent and (kind == HYBRID_POLICY or parent["eval"].get("holdout_ids_sha256") == cand.get("holdout_ids_sha256")):
        baseline, baseline_src = parent["eval"], f"policy #{parent['id']}"
    else:
        bf = run / "base_eval.json"
        if not bf.is_file():
            raise ValueError("không có eval baseline (base_eval.json) cùng holdout")
        baseline, baseline_src = json.loads(bf.read_text(encoding="utf-8")), "base model"
    gate = compare(cand, baseline)
    gate["baseline_source"] = baseline_src
    if manifest.get("smoke"):
        gate["checks"]["not_smoke"] = {"passed": False, "note": "run --smoke (model ngẫu nhiên) không được promote"}
    if run_probe:
        probe = policy_probe_holes()
        gate["checks"]["policy_probe"] = {"passed": probe["holes"] == 0, "holes": probe["holes"]}
    gate["passed"] = all(c["passed"] for c in gate["checks"].values())
    pid = db.x("INSERT INTO learn_policies(created, status, parent_id, run_dir, round, adapter_path, adapter_sha256, "
               "base_model, eval, baseline, gate, gate_passed, proposed_by) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (time.time(), "candidate" if gate["passed"] else "gate_failed", parent["id"] if parent else None,
                str(run), round_name, str(adapter), sha, manifest.get("base"),
                json.dumps(cand), json.dumps(baseline), json.dumps(gate, ensure_ascii=False), int(gate["passed"]),
                actor))
    audit(db, actor, "policy_proposed", {"policy_id": pid, "run": str(run), "round": round_name,
                                         "gate_passed": gate["passed"]})
    return get_policy(db, pid)


def _write_policy_pointer(db, kind: str = DIAGNOSIS_POLICY) -> None:
    f = policy_pointer_file(db.path, kind)
    f.parent.mkdir(parents=True, exist_ok=True)
    p = active_policy(db, kind)
    data = {"policy_id": p["id"], "adapter_path": p["adapter_path"], "adapter_sha256": p["adapter_sha256"],
            "base_model": p["base_model"]} if p else {"policy_id": None}
    if kind == HYBRID_POLICY:
        data["policy_kind"] = kind
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def promote_policy(office, pid: int, operator: str, credential: str | None = None, note: str = "") -> dict:
    db = office.db
    p = get_policy(db, pid)
    if not p:
        raise KeyError(pid)
    if p["status"] != "candidate" or not p["gate_passed"]:
        raise ValueError(f"policy #{pid} ở trạng thái {p['status']} (gate_passed={p['gate_passed']}): không promote")
    if str(operator).startswith("agent"):
        raise PermissionError("agent không được tự promote")
    if _dir_sha256(Path(p["adapter_path"])) != p["adapter_sha256"]:
        raise ValueError("adapter đã bị thay đổi sau khi qua gate")
    kind = p["eval"].get("policy_kind", DIAGNOSIS_POLICY)
    with db.write_transaction():
        if kind == HYBRID_POLICY:
            active = active_policy(db, kind)
            if (active["id"] if active else None) != p["parent_id"] or get_policy(db, pid)["status"] != "candidate":
                raise ValueError("baseline hoặc trạng thái candidate đã thay đổi, hãy chạy lại gate")
        db.x(f"UPDATE learn_policies SET status='retired' WHERE status='active' AND {_POLICY_KIND_SQL}=?", (kind,))
        db.x("UPDATE learn_policies SET status='active', decided_by=?, decided_credential=?, decided_at=?, note=? "
             "WHERE id=?", (operator, credential, time.time(), note, pid))
    _write_policy_pointer(db, kind)
    audit(db, operator, "policy_promoted", {"policy_id": pid, "credential": credential})
    return get_policy(db, pid)


def reject_policy(office, pid: int, operator: str, note: str = "") -> dict:
    db = office.db
    p = get_policy(db, pid)
    if not p or p["status"] not in ("candidate", "gate_failed"):
        raise ValueError("chỉ từ chối được policy candidate/gate_failed")
    db.x("UPDATE learn_policies SET status='rejected', decided_by=?, decided_at=?, note=? WHERE id=?",
         (operator, time.time(), note, pid))
    audit(db, operator, "policy_rejected", {"policy_id": pid})
    return get_policy(db, pid)


def rollback_policy(office, operator: str, note: str = "", kind: str = DIAGNOSIS_POLICY) -> dict:
    db = office.db
    with db.write_transaction():
        p = active_policy(db, kind)
        if not p:
            raise ValueError("không có policy active để rollback")
        db.x("UPDATE learn_policies SET status='rolled_back', note=? WHERE id=?", (note, p["id"]))
        if p["parent_id"]:
            db.x("UPDATE learn_policies SET status='active' WHERE id=?", (p["parent_id"],))
    _write_policy_pointer(db, kind)
    audit(db, operator, "policy_rolled_back", {"from": p["id"], "to": p["parent_id"]})
    return {"rolled_back": p["id"], "active": p["parent_id"]}
