"""Topological executor for deterministic IoT analysis DAGs."""
from __future__ import annotations

from typing import Any, Callable

from .analysis_planner import AnalysisStep


def _toposort(steps: list[AnalysisStep]) -> list[AnalysisStep]:
    by_id = {s.id: s for s in steps}
    if len(by_id) != len(steps):
        raise ValueError("trùng ID bước trong analysis DAG")
    state: dict[str, int] = {}  # 0/missing=unvisited, 1=visiting, 2=done
    ordered: list[AnalysisStep] = []

    def visit(step: AnalysisStep) -> None:
        st = state.get(step.id, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"chu trình phụ thuộc trong analysis DAG tại '{step.id}'")
        state[step.id] = 1
        for dep in step.depends_on:
            if dep not in by_id:
                raise ValueError(f"bước '{step.id}' phụ thuộc vào nút không tồn tại '{dep}'")
            visit(by_id[dep])
        state[step.id] = 2
        ordered.append(step)

    for s in steps:
        visit(s)
    return ordered


def execute_analysis_plan(
    steps: list[AnalysisStep],
    execute_fn: Callable[[str, dict[str, Any]], Any],
) -> list[tuple[AnalysisStep, Any]]:
    """Run DAG steps in dependency order via execute_fn(operator, args), preserving policy gates & cache."""
    ordered = _toposort(steps)
    results_by_id: dict[str, Any] = {}
    executed: list[tuple[AnalysisStep, Any]] = []
    for step in ordered:
        args = step.arg_builder(results_by_id) if step.arg_builder is not None else dict(step.args)
        if args is None:
            continue
        res = execute_fn(step.operator, args)
        results_by_id[step.id] = res
        executed.append((step, res))
    return executed
