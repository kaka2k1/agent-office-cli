"""Tool registry for the IoT tool agent: dataclasses, JSON-schema validator, Ollama specs, safe dispatcher.

Interface (shared with orchestrator/iot_agent.py):
    ToolResult(ok, summary<=1500 chars Vietnamese, artifacts, data)
    Tool(name, description, parameters, policy_action, category, fn(workspace, **args) -> ToolResult)
    TOOLS: dict[str, Tool]
    ollama_tool_specs(names=None), call_tool(name, args, workspace), catalog_markdown()

call_tool never raises: bad arguments, path escapes and internal errors become ok=False with a Vietnamese summary.
Tool modules (draw, calc, sim, config_gen, workspace) register themselves on import (bottom of this file).
"""
from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_SUMMARY = 1500
CATEGORIES = ("draw", "calc", "sim", "config", "workspace", "verify")


@dataclass
class ToolResult:
    ok: bool
    summary: str                                          # Vietnamese, <= 1500 chars, what the agent "sees" back
    artifacts: list[str] = field(default_factory=list)    # workspace-relative paths written
    data: dict = field(default_factory=dict)              # small structured result (numbers, ids)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    policy_action: str
    category: str
    fn: Callable[..., ToolResult]


TOOLS: dict[str, Tool] = {}


# ----------------------------------------------------------------------------- schema helpers
def obj(properties: dict, required: list[str] | None = None, description: str = "") -> dict:
    """JSON-schema object with additionalProperties False."""
    d: dict[str, Any] = {"type": "object", "properties": properties, "required": list(required or []),
                         "additionalProperties": False}
    if description:
        d["description"] = description
    return d


def tool(name: str, description: str, parameters: dict, policy_action: str, category: str):
    """Decorator: register fn(workspace, **args) -> ToolResult as a tool."""
    if category not in CATEGORIES:
        raise ValueError(f"category {category!r} không hợp lệ")

    def deco(fn: Callable[..., ToolResult]):
        if name in TOOLS:
            raise ValueError(f"trùng tool {name}")
        TOOLS[name] = Tool(name, description, parameters, policy_action, category, fn)
        return fn
    return deco


def fail(summary: str, **data) -> ToolResult:
    return ToolResult(False, _clip(summary), [], dict(data))


def _clip(s: str, n: int = MAX_SUMMARY) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ----------------------------------------------------------------------------- validator
_TYPES = ("string", "number", "integer", "boolean", "array", "object")


def _tname(v: Any) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "null" if v is None else type(v).__name__


def _coerce(v: Any, typ: str) -> Any:
    """Light coercion for small models: "5" -> 5, "true" -> True, JSON text -> list/dict, 3.0 -> 3."""
    if typ in ("number", "integer") and isinstance(v, str):
        try:
            f = float(v.strip())
        except ValueError:
            return v
        return int(f) if typ == "integer" and f == int(f) else f
    if typ == "integer" and isinstance(v, float) and v == int(v):
        return int(v)
    if typ == "number" and isinstance(v, int) and not isinstance(v, bool):
        return v
    if typ == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    if typ in ("array", "object") and isinstance(v, str):
        try:
            j = json.loads(v)
        except ValueError:
            return v
        return j if _tname(j) == typ else v
    return v


def _check(v: Any, sch: dict, path: str, errs: list[str]) -> Any:
    typ = sch.get("type")
    if typ:
        v = _coerce(v, typ)
        t = _tname(v)
        ok = t == typ or (typ == "number" and t == "integer")
        if not ok:
            errs.append(f"{path}: cần kiểu {typ}, nhận {t}")
            return v
    if isinstance(v, float) and not math.isfinite(v):
        errs.append(f"{path}: giá trị không hữu hạn")
        return v
    if "enum" in sch and v not in sch["enum"]:
        errs.append(f"{path}: phải thuộc {sch['enum']}, nhận {v!r}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in sch and v < sch["minimum"]:
            errs.append(f"{path}: {v} < tối thiểu {sch['minimum']}")
        if "maximum" in sch and v > sch["maximum"]:
            errs.append(f"{path}: {v} > tối đa {sch['maximum']}")
        if "exclusiveMinimum" in sch and v <= sch["exclusiveMinimum"]:
            errs.append(f"{path}: {v} phải > {sch['exclusiveMinimum']}")
    if isinstance(v, str):
        if "minLength" in sch and len(v) < sch["minLength"]:
            errs.append(f"{path}: chuỗi ngắn hơn {sch['minLength']} ký tự")
        if "maxLength" in sch and len(v) > sch["maxLength"]:
            errs.append(f"{path}: chuỗi dài hơn {sch['maxLength']} ký tự")
    if isinstance(v, list):
        if "minItems" in sch and len(v) < sch["minItems"]:
            errs.append(f"{path}: cần ≥ {sch['minItems']} phần tử")
        if "maxItems" in sch and len(v) > sch["maxItems"]:
            errs.append(f"{path}: tối đa {sch['maxItems']} phần tử")
        if "items" in sch:
            v = [_check(x, sch["items"], f"{path}[{i}]", errs) for i, x in enumerate(v)]
    if isinstance(v, dict) and (sch.get("type") == "object" or "properties" in sch):
        props = sch.get("properties", {})
        out = {}
        for k, x in v.items():
            if k in props:
                out[k] = _check(x, props[k], f"{path}.{k}" if path else k, errs)
            elif sch.get("additionalProperties", True) is False:
                errs.append(f"{path + '.' if path else ''}{k}: tham số không có trong lược đồ "
                            f"(hợp lệ: {', '.join(props) or 'không có'})")
            else:
                ap = sch.get("additionalProperties")
                out[k] = _check(x, ap, f"{path}.{k}", errs) if isinstance(ap, dict) else x
        for k in sch.get("required", []):
            if k not in v:
                errs.append(f"{path + '.' if path else ''}{k}: thiếu tham số bắt buộc")
        for k, ps in props.items():
            if k not in out and "default" in ps and k not in sch.get("required", []):
                out[k] = ps["default"]
        v = out
    return v


def validate_args(schema: dict, args: Any) -> tuple[dict, list[str]]:
    """Validate/coerce args against a (small subset of) JSON schema. Returns (coerced_args, errors)."""
    errs: list[str] = []
    if not isinstance(args, dict):
        return {}, [f"args phải là object, nhận {_tname(args)}"]
    out = _check(args, schema, "", errs)
    return (out if isinstance(out, dict) else {}), errs


# ----------------------------------------------------------------------------- public API
def ollama_tool_specs(names: list[str] | None = None) -> list[dict]:
    """Ollama /api/chat `tools` payload for the selected tools (default: all)."""
    sel = list(TOOLS) if names is None else names
    unknown = [n for n in sel if n not in TOOLS]
    if unknown:
        raise KeyError(f"tool không tồn tại: {unknown}")
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                               "parameters": t.parameters}} for t in (TOOLS[n] for n in sel)]


def call_tool(name: str, args: dict, workspace: Path) -> ToolResult:
    """Validate args then run the tool. Never raises."""
    try:
        t = TOOLS.get(name)
        if t is None:
            return fail(f"Không có công cụ '{name}'. Công cụ hiện có: {', '.join(sorted(TOOLS))}")
        ws = Path(workspace)
        if not ws.is_dir():
            return fail(f"Workspace không tồn tại: {ws}")
        clean, errs = validate_args(t.parameters, {} if args is None else args)
        if errs:
            req = ", ".join(t.parameters.get("required", [])) or "không có"
            return fail(f"Tham số không hợp lệ cho {name}: " + "; ".join(errs[:6]) + f". Bắt buộc: {req}.")
        res = t.fn(ws, **clean)
        if not isinstance(res, ToolResult):
            return fail(f"Công cụ {name} trả về kết quả không hợp lệ")
        res.summary = _clip(res.summary)
        return res
    except PermissionError as e:
        return fail(f"Bị chặn: {e}")
    except (ValueError, KeyError, TypeError, FileNotFoundError, IsADirectoryError, NotADirectoryError) as e:
        return fail(f"Đầu vào không hợp lệ cho {name}: {e}")
    except Exception as e:  # noqa: BLE001  (never propagate into the agent loop)
        return fail(f"Lỗi nội bộ công cụ {name}: {type(e).__name__}: {e}")


def catalog_markdown() -> str:
    """Markdown table of tools (name, category, policy action, description, parameters) for prompts/docs."""
    lines = ["| Công cụ | Nhóm | Policy | Mô tả | Tham số (* = bắt buộc) |", "|---|---|---|---|---|"]
    for t in sorted(TOOLS.values(), key=lambda t: (CATEGORIES.index(t.category), t.name)):
        req = set(t.parameters.get("required", []))
        params = ", ".join(f"{k}{'*' if k in req else ''}" for k in t.parameters.get("properties", {}))
        lines.append(f"| `{t.name}` | {t.category} | {t.policy_action} | "
                     f"{t.description.replace('|', '/')} | {params} |")
    return "\n".join(lines)


def _load_modules() -> None:
    for m in ("workspace", "table_tool", "draw", "calc", "sim", "config_gen", "protocol"):
        try:
            importlib.import_module(f"{__package__}.{m}")
        except ModuleNotFoundError as e:  # module not written yet (partial builds); real import errors propagate
            if e.name != f"{__package__}.{m}":
                raise


_load_modules()
