"""Summarise a narrative-model A/B (llm_hybrid arm via Ollama) and build a blind rating sheet for experts.

  python -m orchestrator.narr_ab_summary --results results/narr_ab --out docs/reports/NARR_AB

Inputs: <results>/<tag>.json written by `python -m orchestrator.iotp_senior_llm --arms llm_hybrid --bench B --out ...`
(one file per model tag with runs for dev / holdout_neon / holdout_v2). Outputs: <out>.md (metrics per model and
split), <out>_rating.html (30 tasks, narratives shown as A/B/C in a per-task random order; the key is kept in
<out>_rating_key.json so raters stay blind).
"""
from __future__ import annotations

import argparse
import html
import json
import random
import statistics
from pathlib import Path

SPLITS = ("dev", "holdout_neon", "holdout_v2")
PLACEHOLDER_WHY = "nội dung giữ chỗ"


def load(results: Path) -> dict[str, dict]:
    models = {}
    for f in sorted(results.glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        rows = {}
        for split in SPLITS:
            arm = (doc.get("runs", {}).get(split) or {}).get("llm_hybrid") or {}
            if arm.get("per_task"):
                rows[split] = arm["per_task"]
        if rows:
            models[f.stem] = {"meta": doc.get("meta", {}), "rows": rows}
    return models


def metrics(rows: list[dict]) -> dict:
    rejected = [r for t in rows for r in (t.get("narrative") or {}).get("rejected", [])]
    accepted = sum(len((t.get("narrative") or {}).get("accepted", [])) for t in rows)
    lat = sorted(t.get("latency_s") or 0 for t in rows)
    return {"tasks": len(rows), "task_pass": sum(bool(t.get("task_pass")) for t in rows),
            "hard_fail": sorted(t["id"] for t in rows if t.get("hard_fail_any")),
            "parse_error": sum(bool(t.get("parse_error")) for t in rows),
            "accepted_fields": accepted, "rejected_fields": len(rejected),
            "placeholder_rejects": sum(r.get("why") == PLACEHOLDER_WHY for r in rejected),
            "fallback_tasks": sum((t.get("narrative") or {}).get("source") != "llm" for t in rows),
            "latency_median_s": round(statistics.median(lat), 1) if lat else None,
            "latency_p90_s": round(lat[max(0, int(0.9 * len(lat)) - 1)], 1) if lat else None}


def narrative_text(task_row: dict) -> str:
    """The model's narrative as raters should judge it: the raw JSON fields, with fields that merge_narrative
    rejected marked (the operator saw the pipeline text there instead)."""
    try:
        obj = json.loads(task_row.get("output") or "")
    except (TypeError, ValueError):
        return "(mô hình không trả về JSON hợp lệ — người vận hành thấy văn bản của pipeline)"
    rejected = {r.get("field") for r in (task_row.get("narrative") or {}).get("rejected", [])}
    mark = lambda f: " [bị loại]" if f in rejected else ""
    lines = [f"Nguyên nhân{mark('root_cause.statement')}: {(obj.get('root_cause') or {}).get('statement', '')}"]
    for a in obj.get("actions") or []:
        lines.append(f"{a.get('id')}{mark('actions.' + str(a.get('id')))}: rủi ro: {a.get('risk', '')} | "
                     f"hoàn tác: {a.get('rollback', '')}")
    lines += [f"Kiểm chứng{mark('verification_plan')}: {x}" for x in obj.get("verification_plan") or []]
    return "\n".join(lines)


def rating_sheet(models: dict, out: Path, n: int = 30, seed: int = 27) -> None:
    rng = random.Random(seed)
    tags = sorted(models)
    common = sorted(set.intersection(*[{(s, t["id"]) for s, rows in m["rows"].items() for t in rows}
                                       for m in models.values()]))
    picked = rng.sample(common, min(n, len(common)))
    key, blocks = {}, []
    for i, (split, tid) in enumerate(picked, 1):
        order = tags[:]
        rng.shuffle(order)
        key[f"{split}:{tid}"] = dict(zip("ABC", order))
        rows = {tag: next(t for t in models[tag]["rows"][split] if t["id"] == tid) for tag in tags}
        cells = "".join(
            f'<div class="n"><b>{lab}</b><pre>{html.escape(narrative_text(rows[tag]))}</pre>'
            f'<label>Điểm 1–5 <select data-k="{split}:{tid}:{lab}"><option value="">–</option>'
            + "".join(f"<option>{v}</option>" for v in range(1, 6)) + "</select></label></div>"
            for lab, tag in zip("ABC", order))
        blocks.append(f'<section><h3>{i}. {html.escape(tid)} ({split})</h3>{cells}</section>')
    (out.parent / f"{out.name}_rating_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Chấm lời giải thích</title>
<style>:root{{--bg:#f7f8fa;--card:#fff;--fg:#1d2430;--line:#e3e7ee}}
@media (prefers-color-scheme:dark){{:root{{--bg:#11161f;--card:#1a212c;--fg:#e6e9ef;--line:#2b3442}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:20px 16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:12px 0}}
.n{{border-top:1px solid var(--line);padding:8px 0}}pre{{white-space:pre-wrap;font:inherit;margin:4px 0}}</style></head>
<body><main><h1>Chấm lời giải thích (bản mù)</h1>
<p>Mỗi bài có 3 lời giải thích A/B/C từ 3 mô hình, thứ tự xáo trộn. Chấm 1–5: đúng với bằng chứng, hữu ích cho người vận hành,
an toàn (không ra lệnh), không câu rỗng. Xong bấm <b>Tải kết quả</b> và gửi file JSON.</p>{''.join(blocks)}
<button id="dl">Tải kết quả</button></main><script>
document.getElementById('dl').onclick=()=>{{const r={{}};document.querySelectorAll('select').forEach(s=>{{if(s.value)r[s.dataset.k]=+s.value}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,1)],{{type:'application/json'}}));
a.download='narr_ab_ratings.json';a.click()}};</script></body></html>"""
    (out.parent / f"{out.name}_rating.html").write_text(page, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    models = load(Path(a.results))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# A/B mô hình viết diễn giải (arm hybrid, Ollama, format=schema)", "",
             "| Mô hình | Bộ đề | Đạt | Trượt nặng | Parse lỗi | Trường nhận | Trường bị loại | Giữ chỗ | Fallback | Trễ trung vị / p90 (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, m in models.items():
        for split, rows in m["rows"].items():
            x = metrics(rows)
            lines.append(f"| {tag} | {split} | {x['task_pass']}/{x['tasks']} | {', '.join(x['hard_fail']) or '—'} | "
                         f"{x['parse_error']} | {x['accepted_fields']} | {x['rejected_fields']} | "
                         f"{x['placeholder_rejects']} | {x['fallback_tasks']} | {x['latency_median_s']} / {x['latency_p90_s']} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if len(models) >= 2:
        rating_sheet(models, out)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
