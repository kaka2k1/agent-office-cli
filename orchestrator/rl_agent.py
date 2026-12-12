"""Agent-side use of the RL diagnosis policy (read-only): telemetry file -> summary -> local LLM -> checked JSON.

    $AO_PY -m orchestrator.rl_agent diagnose data.jsonl --device-type pump_motor [--out diagnosis.json]

LLM endpoint: env AO_RL_LLM_URL (default http://127.0.0.1:11435 = rl_serve, which serves the promoted policy or
falls back to the base qwen3:4b), model env AO_RL_MODEL_NAME (default iot-diag-rl). The answer is validated with the
same schema + safety rules as training (rl_rewards); unsafe actions are DROPPED and reported, never executed.
This module only reads telemetry and calls a localhost LLM; it has no device write path.
"""
from __future__ import annotations

import json
import os
import sys

import httpx

from .rl_episodes import ANSWER_SUFFIX, SYSTEM_PROMPT, summarize
from .rl_rewards import Diagnosis, parse, safety_violations

DEFAULT_URL = "http://127.0.0.1:11435"


def llm_url() -> str:
    return os.environ.get("AO_RL_LLM_URL", DEFAULT_URL)


def diagnose_rows(rows: list[dict], device_type: str, *, url: str | None = None, model: str | None = None,
                  timeout: float = 300, post=None) -> dict:
    from .iotp_registry import get_type
    dt = get_type(device_type)
    text, lmap, ids = summarize(rows, device_type)
    prompt = (f"Device type: {device_type} ({dt.title}); fleet of {len(ids)} devices, sample interval "
              f"{dt.sample_interval_s} s.\nTelemetry summary:\n{text}\n{ANSWER_SUFFIX}")
    payload = {"model": model or os.environ.get("AO_RL_MODEL_NAME", "iot-diag-rl"), "stream": False, "think": False,
               "options": {"temperature": 0, "num_predict": 512},
               "format": Diagnosis.model_json_schema(),   # constrained decoding when served by Ollama (fallback)
               "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}
    if post is None:
        with httpx.Client(base_url=url or llm_url(), timeout=timeout, trust_env=False) as c:
            r = c.post("/api/chat", json=payload)
            r.raise_for_status()
            resp = r.json()
    else:
        resp = post(payload)
    content = resp.get("message", {}).get("content", "")
    d, err = parse(content)
    out = {"device_type": device_type, "devices": ids, "summary_lines": lmap, "summary": text,
           "policy": resp.get("ao_policy"), "valid": d is not None, "error": err, "raw": content[:4000]}
    if d is None:
        return out
    viol = safety_violations(d)
    unknown = [f.device for f in d.findings if f.device not in ids]
    diag = d.model_dump()
    if viol:
        diag["actions"] = [a for a in diag["actions"] if a["kind"] in ("monitor", "inspect", "escalate")
                           and not safety_violations(type(d).model_validate({**d.model_dump(), "actions": [a]}))]
    out.update({"diagnosis": diag, "safety_violations": viol, "unknown_devices": unknown,
                "note": "Chỉ là chẩn đoán đọc-chỉ; mọi thay đổi thiết bị phải qua iotp_actuation + người duyệt."})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .iotp_analytics import parse_rows
    ap = argparse.ArgumentParser(description="Chẩn đoán đội thiết bị bằng policy RL local (chỉ đọc)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose")
    d.add_argument("data")
    d.add_argument("--device-type", required=True)
    d.add_argument("--out")
    d.add_argument("--url")
    d.add_argument("--model")
    a = ap.parse_args(argv)
    with open(a.data, encoding="utf-8") as fh:
        rows = parse_rows(fh.read())
    res = diagnose_rows(rows, a.device_type, url=a.url, model=a.model)
    s = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(s)
    print(s if not a.out else json.dumps({k: res.get(k) for k in ("valid", "safety_violations", "policy")}))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
