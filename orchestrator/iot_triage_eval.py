"""Evaluate the local charger question classifier against reviewed topic sets."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

from .iot_triage import DEFAULT_TRIAGE_MODEL, RULES, TriageQuestion, select_topics


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Cần ít nhất một ca kiểm thử")
    validated = []
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict) or not {"question", "expected"} <= case.keys():
            raise ValueError(f"Ca {number} thiếu câu hỏi hoặc kết quả kỳ vọng")
        query = TriageQuestion(question=case["question"],
                               available_topics=case.get("available_topics", set(RULES)))
        expected = case["expected"]
        if (not isinstance(expected, list)
                or any(not isinstance(topic, str) or topic not in query.available_topics for topic in expected)
                or len(set(expected)) != len(expected)):
            raise ValueError(f"Ca {number} có tập chủ đề kỳ vọng không hợp lệ")
        validated.append((query, sorted(expected)))
    return validated


def evaluate(cases, *, strict=False, model_name=None):
    rows = []
    for query, expected in cases:
        started = perf_counter()
        try:
            predicted = select_topics(query, model_name=model_name) if model_name else select_topics(query)
            error = None
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            predicted, error = None, type(exc).__name__
        rows.append({"question": query.question, "available_topics": sorted(query.available_topics),
                     "expected": expected, "predicted": predicted,
                     "correct": expected == predicted, "error": error,
                     "elapsed_ms": round((perf_counter() - started) * 1000, 1)})
    abstentions = [row for row in rows if not row["expected"]]
    total = sum(row["correct"] for row in rows)
    correct_abstentions = sum(row["correct"] for row in abstentions)
    errors = sum(row["error"] is not None for row in rows)
    successful = [row for row in rows if row["error"] is None]
    by_topic = {
        topic: {
            "expected_cases": sum(topic in row["expected"] for row in rows),
            "misses": sum(topic in row["expected"] and topic not in row["predicted"] for row in successful),
            "execution_errors": sum(topic in row["expected"] and row["error"] is not None for row in rows),
            "false_positives": sum(topic in row["predicted"] and topic not in row["expected"] for row in successful),
        }
        for topic in RULES
    }
    required = len(rows) if strict else max(1, len(rows) - 2)
    model_timings = [row["elapsed_ms"] for row in successful if row["available_topics"]]
    return {"model": model_name or DEFAULT_TRIAGE_MODEL,
            "median_successful_model_case_ms": median(model_timings) if model_timings else None,
            "cases": len(rows), "exact_matches": total, "required_exact_matches": required,
            "abstention_cases": len(abstentions), "correct_abstentions": correct_abstentions,
            "execution_errors": errors, "by_topic": by_topic, "results": rows,
            "passed": errors == 0 and total >= required and correct_abstentions == len(abstentions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "iot" / "triage_eval.json"
    parser.add_argument("--cases", type=Path, default=default)
    parser.add_argument("--strict", action="store_true", help="Require every case to match exactly")
    parser.add_argument("--model", action="append", metavar="OLLAMA_TAG",
                        help="Evaluate an Ollama tag; repeat to compare models on the same cases")
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    reports = [evaluate(cases, strict=args.strict, model_name=model) for model in args.model or [None]]
    report = reports[0] if len(reports) == 1 else {
        "passed": all(result["passed"] for result in reports), "models": reports,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
