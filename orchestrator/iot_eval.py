"""Compare fixed context, FTS5 and hybrid retrieval using Ollama."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

from .iot import (
    REQUIRED_SOURCES, ROOT, CorpusSection, LocalModel, checked_draft, load_corpus, prepare_sources,
)


class MeasuredLocalModel(LocalModel):
    def __init__(self, candidate_prompt=None):
        super().__init__()
        self.chat_calls = []
        self.candidate_prompt = candidate_prompt

    def call(self, route, **payload):
        if route != "/api/chat":
            return super().call(route, **payload)
        if self.candidate_prompt is not None:
            payload["messages"][0]["content"] = self.candidate_prompt
        metrics = {}
        self.chat_calls.append(metrics)
        response = super().call(route, **payload)
        for key in ("prompt_eval_count", "eval_count", "load_duration", "eval_duration"):
            if key in response:
                metrics[key] = response[key]
        return response


def evaluate(mode, cases, corpus, model):
    rows = []
    for group in ("positive", "negative"):
        expected = "lamp_v1" if group == "positive" else "needs_input"
        for index, text in enumerate(cases[group], 1):
            reference = cases.get("reference", "") if group == "positive" else ""
            requirement = f"{reference} {text}".strip()
            start = time.monotonic()
            chat_start = len(model.chat_calls)
            try:
                design, sources = checked_draft(requirement, corpus, model, mode=mode)
                actual = design.template_id
                evidence = [section["id"] for section in sources]
                error = None
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                actual, evidence, error = "invalid", [], str(exc)
            rows.append(dict(case=f"{group}-{index:02}", expected=expected, actual=actual,
                             evidence=evidence, error=error, chat_calls=model.chat_calls[chat_start:],
                             seconds=round(time.monotonic() - start, 2)))
    positives = sum(r["actual"] == r["expected"] == "lamp_v1" for r in rows)
    negatives = sum(r["actual"] == r["expected"] == "needs_input" for r in rows)
    errors = sum(row["error"] is not None for row in rows)
    call_counts = [len(row["chat_calls"]) for row in rows]
    return dict(accepted_positive=positives, clarified_negative=negatives, execution_errors=errors,
                chat_calls=sum(call_counts), no_chat_cases=call_counts.count(0),
                repeated_chat_cases=sum(count > 1 for count in call_counts),
                threshold_met=errors == 0 and positives >= len(cases["positive"]) - bool(cases.get("reference"))
                and negatives == len(cases["negative"]), cases=rows)


def evaluate_repeated(mode, cases, corpus, model, repeats):
    trials = [evaluate(mode, cases, corpus, model) for _ in range(repeats)]
    if repeats == 1:
        return trials[0]
    decisions = {}
    for trial in trials:
        for row in trial["cases"]:
            decisions.setdefault(row["case"], []).append(row["actual"])
    return {
        "repeats": repeats,
        "threshold_met": all(trial["threshold_met"] for trial in trials),
        "unstable_cases": {case: outcomes for case, outcomes in decisions.items() if len(set(outcomes)) > 1},
        "trials": trials,
    }


def evaluate_retrieval(mode, benchmark, corpus, model):
    sections = [CorpusSection.model_validate(section).model_dump() for section in benchmark["sections"]]
    ids = {section["id"] for section in sections}
    if len(sections) != len(ids) or ids & {section["id"] for section in corpus["sections"]}:
        raise ValueError("Mã đoạn tài liệu đánh giá bị trùng")
    cases = benchmark["cases"]
    if not cases or any(not case["query"].strip() or not case["expected"]
                        or not set(case["expected"]) <= ids for case in cases):
        raise ValueError("Cần câu hỏi và mã đoạn bổ sung hợp lệ cho từng ca")
    corpus = {**corpus, "sections": [*corpus["sections"], *sections]}
    rows = []
    for case in cases:
        start = time.monotonic()
        selected, actual_mode = prepare_sources(case["query"], corpus, model, mode)
        selected_ids = {section["id"] for section in selected}
        expected = set(case["expected"])
        rows.append({
            "query": case["query"], "expected": sorted(expected),
            "selected_optional": [section["id"] for section in selected if section["id"] not in REQUIRED_SOURCES],
            "missing": sorted(expected - selected_ids),
            "required_present": REQUIRED_SOURCES <= selected_ids,
            "actual_mode": actual_mode, "seconds": round(time.monotonic() - start, 3),
        })
    hits = sum(len(row["expected"]) - len(row["missing"]) for row in rows)
    targets = sum(len(row["expected"]) for row in rows)
    return {"cases": rows, "matched_targets": hits, "targets": targets,
            "recall": hits / targets, "complete_cases": sum(not row["missing"] for row in rows),
            "required_present": all(row["required_present"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "fts", "hybrid", "all"), default="all")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--retrieval", action="store_true", help="Measure optional source recall without drafting")
    suite.add_argument("--regression", action="store_true", help="Run the six regression probes")
    suite.add_argument("--cases", type=Path, help="Evaluate a separate file of positive and negative PLC requests")
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=1,
                        metavar="N", help="Run the entire classification suite N times (1–10)")
    parser.add_argument("--candidate-prompt", type=Path, help="Compare a local prompt file against the built-in prompt")
    args = parser.parse_args()
    candidate_prompt = None
    candidate_sha256 = None
    if args.candidate_prompt is not None:
        if args.retrieval:
            parser.error("--candidate-prompt chỉ dùng để phân loại yêu cầu PLC")
        try:
            raw_prompt = args.candidate_prompt.read_bytes()
            candidate_prompt = raw_prompt.decode("utf-8")
            if not candidate_prompt.strip():
                raise ValueError("Prompt thử nghiệm rỗng")
            candidate_sha256 = hashlib.sha256(raw_prompt).hexdigest()
        except (OSError, ValueError) as exc:
            parser.exit(2, f"{exc}\n")
    if args.retrieval and args.repeats != 1:
        parser.error("--repeats chỉ dùng cho bộ phân loại yêu cầu PLC")
    corpus = load_corpus("lamp_demo")
    modes = ("fixed", "fts", "hybrid") if args.mode == "all" else (args.mode,)
    with MeasuredLocalModel() as model:
        if args.retrieval:
            benchmark = json.loads((ROOT / "retrieval_eval.json").read_text(encoding="utf-8"))
            result = {mode: evaluate_retrieval(mode, benchmark, corpus, model) for mode in modes}
        else:
            source = args.cases or ROOT / "eval.json"
            try:
                cases = json.loads(source.read_text(encoding="utf-8"))
                if args.cases:
                    if not isinstance(cases, dict) or any(
                        not isinstance(cases.get(group), list) or not cases[group]
                        or any(not isinstance(text, str) or not text.strip() for text in cases[group])
                        for group in ("positive", "negative")
                    ):
                        raise ValueError("Bộ ca cần hai danh sách positive và negative khác rỗng")
                    if "reference" in cases:
                        raise ValueError("Bộ ca riêng cần câu hỏi nguyên văn, không có reference")
            except (OSError, ValueError) as exc:
                parser.exit(2, f"{exc}\n")
            if args.regression:
                cases = cases["regression"]
            result = {mode: evaluate_repeated(mode, cases, corpus, model, args.repeats) for mode in modes}
    if candidate_prompt is not None:
        with MeasuredLocalModel(candidate_prompt) as model:
            candidate = {mode: evaluate_repeated(mode, cases, corpus, model, args.repeats) for mode in modes}
        print(json.dumps({"baseline": result, "candidate": candidate, "candidate_prompt_sha256": candidate_sha256},
                         ensure_ascii=False, indent=2))
        return 0 if candidate[modes[-1]]["threshold_met"] else 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.retrieval:
        return 0 if all(row["required_present"] for row in result.values()) else 1
    return 0 if result.get("hybrid", result[modes[0]])["threshold_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
