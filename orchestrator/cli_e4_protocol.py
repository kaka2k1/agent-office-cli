"""E4 Deterministic Verification-and-Commit Protocol (Round 6b blueprint).

Core design principle:
    Separate code generation (LLM), correctness evidence (deterministic
    SHA-256 receipts + frozen contract-first boundary probes), and termination
    authority (harness-controlled COMMIT / FINALIZE with 0 post-commit tokens).

Flag-gated behind ``AO_CLI_E4_PROTOCOL=1`` (default OFF so frozen D0/E3
benchmarks remain 100% unchanged).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    ".tox",
}

_EXCEPTION_RE = re.compile(
    r"\b(ValueError|TypeError|KeyError|IndexError|ZeroDivisionError|FileNotFoundError|RuntimeError)\b"
)
_BOUNDARY_RE = re.compile(
    r"\b(empty|zero|negative|none|null|duplicate|whitespace|unicode|overflow|underflow|invalid|missing)\b",
    re.I,
)


def e4_protocol_enabled() -> bool:
    """Return True only when AO_CLI_E4_PROTOCOL=1 is explicitly set."""
    return os.environ.get("AO_CLI_E4_PROTOCOL", "0").strip() == "1"


def e4_min_tests_for_commit() -> int:
    """Minimum passing test count before E4 auto-commits without agent-authored tests (default 0=off; set e.g. 4 for E4.1)."""
    raw = os.environ.get("AO_CLI_E4_MIN_TESTS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def unittest_counts(text: str) -> tuple[int, int, int] | None:
    """unittest's Ran includes skips and expected failures, unlike pytest's passed."""
    summaries = list(re.finditer(r"(?m)^Ran (\d+) tests?\b[^\n]*", text))
    if not summaries:
        return None
    summary = summaries[-1]
    tail = text[summary.end():]
    skipped = re.search(r"\bskipped=(\d+)", tail)
    xfailed = re.search(r"\bexpected failures=(\d+)", tail)
    skips = int(skipped[1]) if skipped else 0
    expected = int(xfailed[1]) if xfailed else 0
    return max(0, int(summary[1]) - skips - expected), skips, expected


def _parse_tests_passed(receipt: dict[str, Any]) -> int | None:
    val = receipt.get("tests_passed")
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    txt = str(receipt.get("stdout") or "") + "\n" + str(receipt.get("stderr") or "")
    m = re.search(r"\b(\d+)\s+passed\b", txt)
    if m:
        return int(m.group(1))
    summary = unittest_counts(txt)
    return summary[0] if summary else None


def _count_provably_trivial_tests(repo: Path) -> int:
    """Count test functions whose body is provably trivial (empty/pass or only literal-constant assert True / 1==1).

    Follows Round 8 red-team rules:
    - Never classifies arbitrary `a == a` as trivial (NaN / overloaded __eq__ counterexamples).
    - Never applies a global veto; each trivial test is simply discounted (weight 0) from `tests_passed`.
    """
    trivial = 0
    for p in sorted(repo.rglob("*.py")):
        parts = set(p.relative_to(repo).parts)
        if parts & _IGNORE_DIRS:
            continue
        if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
                if not body or all(isinstance(s, ast.Pass) for s in body):
                    trivial += 1
                    continue
                if all(isinstance(s, ast.Assert) and _is_constant_tautology(s.test) for s in body):
                    trivial += 1
    return trivial


def _is_constant_tautology(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        if isinstance(expr.ops[0], ast.Eq) and isinstance(expr.left, ast.Constant) and isinstance(expr.comparators[0], ast.Constant):
            return expr.left.value == expr.comparators[0].value
    return False


@dataclass(frozen=True)
class ContractClause:
    clause_id: str
    kind: str  # "exception" | "boundary"
    keyword: str
    verbatim_quote: str


@dataclass(frozen=True)
class FrozenContract:
    task_sha256: str
    clauses: tuple[ContractClause, ...]
    public_symbols: tuple[str, ...]
    contract_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_sha256": self.task_sha256,
            "clauses": [
                {
                    "clause_id": c.clause_id,
                    "kind": c.kind,
                    "keyword": c.keyword,
                    "verbatim_quote": c.verbatim_quote,
                }
                for c in self.clauses
            ],
            "public_symbols": list(self.public_symbols),
        }


def _collect_public_symbols(repo: Path, max_files: int = 80) -> tuple[str, ...]:
    symbols: list[str] = []
    seen: set[str] = set()
    count = 0
    for p in sorted(repo.rglob("*.py")):
        if count >= max_files:
            break
        parts = set(p.relative_to(repo).parts)
        if parts & _IGNORE_DIRS:
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            continue
        count += 1
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        rel = p.relative_to(repo).as_posix()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_"):
                    sym = f"{rel}::{node.name}"
                    if sym not in seen:
                        seen.add(sym)
                        symbols.append(sym)
    return tuple(symbols[:64])


def extract_frozen_contract(task: str, repo: Path, out_dir: Path | None = None) -> FrozenContract:
    """Deterministically extract spec-cited contract clauses and freeze outside the editable repo."""
    clauses: list[ContractClause] = []
    seen: set[tuple[str, str]] = set()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", task or "") if s.strip()]
    idx = 0
    for sent in sentences:
        quote = sent[:220]
        for m in _EXCEPTION_RE.finditer(sent):
            kw = m.group(1)
            key = ("exception", kw)
            if key not in seen:
                seen.add(key)
                idx += 1
                clauses.append(ContractClause(f"C{idx}", "exception", kw, quote))
        for m in _BOUNDARY_RE.finditer(sent):
            kw = m.group(1).lower()
            key = ("boundary", kw)
            if key not in seen and len(clauses) < 24:
                seen.add(key)
                idx += 1
                clauses.append(ContractClause(f"C{idx}", "boundary", kw, quote))

    task_sha = hashlib.sha256((task or "").encode("utf-8", errors="replace")).hexdigest()
    symbols = _collect_public_symbols(repo)
    contract_path: Path | None = None
    contract = FrozenContract(
        task_sha256=task_sha,
        clauses=tuple(clauses),
        public_symbols=symbols,
        contract_path=None,
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        contract_path = out_dir / "frozen_contract.json"
        contract_path.write_text(
            json.dumps(contract.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            os.chmod(contract_path, 0o444)
        except OSError:
            pass
        contract = FrozenContract(
            task_sha256=task_sha,
            clauses=tuple(clauses),
            public_symbols=symbols,
            contract_path=contract_path,
        )
    return contract


@dataclass
class ProbeReport:
    status: str  # "pass" | "violation" | "advisory"
    probes_run: int = 0
    violations: list[dict[str, str]] = field(default_factory=list)
    advisories: list[dict[str, str]] = field(default_factory=list)
    elapsed_s: float = 0.0


def _copy_workspace_files(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in _IGNORE_DIRS]
        rel_root = Path(root).relative_to(src)
        target_dir = dst / rel_root
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in files:
            src_f = Path(root) / fn
            if src_f.is_symlink():
                continue
            dst_f = target_dir / fn
            shutil.copy2(src_f, dst_f)


def run_deterministic_probes(
    repo: Path,
    contract: FrozenContract,
    files_edited: list[str],
    *,
    max_probes: int = 16,
    timeout_s: float = 10.0,
) -> ProbeReport:
    """Run up to ``max_probes`` deterministic zero-GPU probes in an isolated temp copy.

    Only unambiguous structural/import failures (e.g. SyntaxError, ImportError on
    an edited Python module) produce a blocking ``violation``. Heuristic or
    ambiguous checks are recorded strictly as ``advisory`` and never block COMMIT.
    """
    t0 = time.monotonic()
    py_targets: list[str] = []
    for rel in files_edited:
        if not rel.endswith(".py"):
            continue
        p = (repo / rel)
        if p.is_file():
            py_targets.append(rel)
    py_targets = py_targets[: max(1, max_probes)]

    if not py_targets:
        return ProbeReport(status="pass", probes_run=0, elapsed_s=round(time.monotonic() - t0, 3))

    violations: list[dict[str, str]] = []
    advisories: list[dict[str, str]] = []
    probes_run = 0

    tmp = Path(tempfile.mkdtemp(prefix="ao_e4_probe_"))
    try:
        _copy_workspace_files(repo, tmp)

        # Probe 1..K: AST parse + compile check on every edited Python file (deterministic, fast)
        for rel in py_targets:
            if probes_run >= max_probes or (time.monotonic() - t0) >= timeout_s:
                break
            probes_run += 1
            fp = tmp / rel
            try:
                src = fp.read_text(encoding="utf-8", errors="replace")
                compile(src, rel, "exec")
            except SyntaxError as exc:
                violations.append({
                    "probe": f"syntax:{rel}",
                    "detail": f"SyntaxError in {rel} line {exc.lineno}: {exc.msg}",
                    "clause": "structural_validity",
                })

        # Probe K+1..M: isolated import check for non-test edited Python modules
        non_test = [
            r for r in py_targets
            if not Path(r).name.startswith("test_") and not Path(r).name.endswith("_test.py")
        ]
        if non_test and not violations and probes_run < max_probes:
            rem = max(1.0, timeout_s - (time.monotonic() - t0))
            probe_targets = non_test[: max(1, max_probes - probes_run)]
            probes_run += len(probe_targets)
            script = (
                "import importlib.util, json, pathlib, sys\n"
                "sys.path.insert(0, str(pathlib.Path.cwd()))\n"
                "errs = []\n"
                "for rel in sys.argv[1:]:\n"
                "    try:\n"
                "        spec = importlib.util.spec_from_file_location('_e4_probe', rel)\n"
                "        mod = importlib.util.module_from_spec(spec)\n"
                "        spec.loader.exec_module(mod)\n"
                "    except Exception as e:\n"
                "        errs.append({'probe': f'import:{rel}', 'detail': f'{type(e).__name__}: {e}', 'clause': 'module_import'})\n"
                "print(json.dumps(errs))\n"
            )
            try:
                argv = [sys.executable, "-c", script, *probe_targets]
                try:   # security audit 16/12 (2): importing agent-edited modules runs their code — sandbox it
                    from . import sandbox as ao_sandbox
                    from .cli_tools import _sandbox_mount_args
                    usable, bw = ao_sandbox.bwrap_usable()
                except Exception:  # noqa: BLE001
                    usable, bw = False, ""
                if usable:
                    argv = [bw, *_sandbox_mount_args(Path(tmp)), "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                            "--bind", str(tmp), str(tmp), "--chdir", str(tmp), "--unshare-all", "--die-with-parent",
                            "--", *argv]
                elif os.environ.get("AO_CLI_E4_UNSANDBOXED_IMPORT") != "1":
                    raise OSError("no sandbox: import probe skipped")
                proc = subprocess.run(
                    argv,
                    cwd=str(tmp),
                    capture_output=True,
                    text=True,
                    timeout=rem,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    errs = json.loads(proc.stdout.strip().splitlines()[-1])
                    if isinstance(errs, list):
                        for err in errs:
                            # Import errors from missing optional deps or relative imports are advisory
                            # unless it's a NameError/SyntaxError/IndentationError.
                            detail = str(err.get("detail") or "")
                            if any(k in detail for k in ("SyntaxError", "IndentationError", "NameError")):
                                violations.append(err)
                            else:
                                advisories.append(err)
            except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
                advisories.append({"probe": "import_runner", "detail": str(exc)[:160], "clause": "timeout"})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    status = "violation" if violations else ("advisory" if advisories else "pass")
    return ProbeReport(
        status=status,
        probes_run=probes_run,
        violations=violations,
        advisories=advisories,
        elapsed_s=round(time.monotonic() - t0, 3),
    )


@dataclass
class SnapshotRecord:
    snap_id: int
    workspace_hash: str
    receipt: dict[str, Any]
    files_edited: list[str]
    snap_dir: Path
    eligible: bool = True
    ineligible_reason: str = ""


class VerifiedSnapshotStore:
    """Preserves immutable verified workspace snapshots outside the editable repo."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.root = Path(tempfile.mkdtemp(prefix="ao_e4_snaps_"))
        self.records: list[SnapshotRecord] = []

    def capture(self, workspace_hash: str, receipt: dict[str, Any], files_edited: list[str]) -> SnapshotRecord:
        for rec in reversed(self.records):
            if rec.workspace_hash == workspace_hash:
                return rec
        snap_id = len(self.records) + 1
        snap_dir = self.root / f"snap_{snap_id}"
        _copy_workspace_files(self.repo, snap_dir)
        rec = SnapshotRecord(
            snap_id=snap_id,
            workspace_hash=workspace_hash,
            receipt=copy.deepcopy(receipt),
            files_edited=list(files_edited),
            snap_dir=snap_dir,
            eligible=True,
        )
        self.records.append(rec)
        return rec

    def mark_ineligible(self, workspace_hash: str, reason: str) -> None:
        for rec in self.records:
            if rec.workspace_hash == workspace_hash:
                rec.eligible = False
                rec.ineligible_reason = reason

    def is_ineligible(self, workspace_hash: str) -> bool:
        return any(r.workspace_hash == workspace_hash and not r.eligible for r in self.records)

    def latest_eligible(self) -> SnapshotRecord | None:
        for rec in reversed(self.records):
            if rec.eligible:
                return rec
        return None

    def restore(self, rec: SnapshotRecord) -> None:
        """Restore editable workspace files to match immutable snapshot ``rec``."""
        # Remove non-ignored files that do not exist in the snapshot
        snap_files: set[Path] = set()
        for root, dirs, files in os.walk(rec.snap_dir):
            dirs[:] = [d for d in dirs if d not in _IGNORE_DIRS]
            rel_root = Path(root).relative_to(rec.snap_dir)
            for fn in files:
                snap_files.add(rel_root / fn)

        for root, dirs, files in os.walk(self.repo):
            dirs[:] = [d for d in dirs if d not in _IGNORE_DIRS]
            rel_root = Path(root).relative_to(self.repo)
            for fn in files:
                rel_p = rel_root / fn
                if rel_p not in snap_files:
                    target = self.repo / rel_p
                    if not target.is_symlink():
                        try:
                            target.unlink()
                        except OSError:
                            pass

        _copy_workspace_files(rec.snap_dir, self.repo)

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class E4ProtocolController:
    """Deterministic verification-and-commit FSM (Round 6b E4 spec).

    States: CONTRACT -> SOLVE -> VERIFY -> PROBE -> (REPAIR once | COMMIT -> ACCEPT)
            Global interrupts -> FINALIZE -> (COMMIT -> ACCEPT | REJECT)
    """

    REPAIR_COMPLETION_CAP = 2048

    def __init__(self, task: str, repo: Path) -> None:
        self.repo = repo
        self.snapshots = VerifiedSnapshotStore(repo)
        self.state = "CONTRACT"
        self.contract = extract_frozen_contract(task, repo, out_dir=self.snapshots.root)
        self.state = "SOLVE"
        self.internal_status = "UNVERIFIED"  # ACCEPTED | VERIFIED_WEAK | UNVERIFIED | FAILED
        self.repair_used = 0
        self.weak_suite_nudges = 0
        self.weak_suite_min_tests = e4_min_tests_for_commit()
        self.evidence_policy_passed = False
        self.last_tests_passed: int | None = None
        self.last_trivial_discounted = 0
        self.commit_gate_failures: list[str] = []
        self.probed_hashes: set[str] = set()
        self.probes_run = 0
        self.advisories: list[dict[str, str]] = []
        self.commit_reason: str | None = None
        self.snapshot_restored = False
        self.post_commit_tokens = 0
        self.transitions: list[str] = ["CONTRACT", "SOLVE"]

    def _go(self, new_state: str) -> None:
        self.state = new_state
        self.transitions.append(new_state)

    def on_verified(
        self,
        workspace_hash: str,
        receipt: dict[str, Any],
        files_edited: list[str],
        *,
        probe_fn: Callable[[Path, FrozenContract, list[str]], ProbeReport] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Handle a verified workspace (fresh SHA-256 receipt + passing tests).

        Returns ``(action, payload)`` where action is one of:
        - ``"commit"``: harness seals artifact immediately (0 extra LLM tokens)
        - ``"repair"``: single bounded repair (<= 2048 completion tokens)
        - ``"continue"``: repair already used and violation persists
        """
        self._go("VERIFY")
        self.snapshots.capture(workspace_hash, receipt, files_edited)

        # Round 8 P0: execution_complete checks runner completion/errors, NOT global skip/xfail ban
        if receipt.get("execution_complete") is False or int(receipt.get("tests_errors") or 0) > 0:
            self.snapshots.mark_ineligible(workspace_hash, "execution_incomplete")
            self.internal_status = "UNVERIFIED"
            self.commit_gate_failures.append("execution_incomplete")
            self._go("SOLVE")
            return "continue", {"reason": "execution_incomplete", "workspace_hash": workspace_hash}

        tests_passed = _parse_tests_passed(receipt)
        trivial_discounted = _count_provably_trivial_tests(self.repo) if (self.weak_suite_min_tests > 0 and tests_passed is not None) else 0
        # An unrecognized runner summary supplies no evidence for an explicit minimum.
        # Keep the raw count as None in telemetry, distinct from a measured zero.
        effective_passed = max(0, (tests_passed or 0) - trivial_discounted)
        self.last_tests_passed = tests_passed
        self.last_trivial_discounted = trivial_discounted

        # Round 8 P0: remove test-file-edit bypass AND mark weak snapshots ineligible so FINALIZE never promotes them!
        if (
            self.weak_suite_min_tests > 0
            and effective_passed < self.weak_suite_min_tests
        ):
            self.evidence_policy_passed = False
            self.internal_status = "VERIFIED_WEAK"
            self.snapshots.mark_ineligible(
                workspace_hash,
                f"verified_weak:effective_passed={effective_passed}<{self.weak_suite_min_tests}",
            )
            self.commit_gate_failures.append(f"weak_evidence:{effective_passed}<{self.weak_suite_min_tests}")
            if self.weak_suite_nudges < 1:
                self.weak_suite_nudges += 1
                self._go("EXPAND_TESTS")
                return "expand_tests", {
                    "workspace_hash": workspace_hash,
                    "tests_passed": effective_passed,
                    "raw_tests_passed": tests_passed,
                    "trivial_discounted": trivial_discounted,
                    "min_tests": self.weak_suite_min_tests,
                }
            self._go("SOLVE")
            return "continue", {
                "workspace_hash": workspace_hash,
                "reason": "verified_weak_after_expansion",
                "tests_passed": effective_passed,
            }

        self.evidence_policy_passed = True
        self._go("PROBE")
        runner = probe_fn or run_deterministic_probes
        report = runner(self.repo, self.contract, files_edited)
        self.probed_hashes.add(workspace_hash)
        self.probes_run += report.probes_run
        if report.advisories:
            self.advisories.extend(report.advisories[:8])

        if report.status == "incomplete":
            self.snapshots.mark_ineligible(workspace_hash, "incomplete_task_examples")
            self.internal_status = "UNVERIFIED"
            self.evidence_policy_passed = False
            self.commit_gate_failures.append("incomplete_task_examples")
            self._go("SOLVE")
            return "continue", {"reason": "incomplete_task_examples"}

        if report.status != "violation":
            self.internal_status = "ACCEPTED"
            self._go("COMMIT")
            self._go("ACCEPT")
            self.commit_reason = "auto_commit_verified"
            return "commit", {
                "workspace_hash": workspace_hash,
                "probes_run": report.probes_run,
                "advisories": len(report.advisories),
            }

        # Confirmed unambiguous violation -> mark snapshot ineligible
        reason = "; ".join(v.get("detail", "") for v in report.violations[:2])[:200]
        self.snapshots.mark_ineligible(workspace_hash, reason)
        if self.repair_used < 1:
            self.repair_used += 1
            self._go("REPAIR")
            return "repair", {
                "violations": report.violations[:4],
                "num_predict": self.REPAIR_COMPLETION_CAP,
                "reason": reason,
            }
        self._go("SOLVE")
        return "continue", {"violations": report.violations[:4], "reason": reason}

    def finalize(
        self,
        reason: str,
        current_hash: str,
        current_verified: bool,
        revalidate_fn: Callable[[], tuple[bool, str]],
    ) -> tuple[bool, dict[str, Any]]:
        """Interrupt-driven FINALIZE: commit current verified state or restore latest eligible snapshot."""
        self._go("FINALIZE")
        # Interrupts can arrive before on_verified has checked the configured minimum.
        evidence_checked = not self.weak_suite_min_tests or any(
            rec.workspace_hash == current_hash and rec.eligible for rec in self.snapshots.records
        )
        if current_verified and current_hash and evidence_checked and not self.snapshots.is_ineligible(current_hash):
            self.internal_status = "ACCEPTED"
            self._go("COMMIT")
            self._go("ACCEPT")
            self.commit_reason = f"finalize_{reason}_current"
            return True, {"reason": self.commit_reason, "workspace_hash": current_hash, "restored": False}

        snap = self.snapshots.latest_eligible()
        if snap is not None:
            self.snapshots.restore(snap)
            ok, new_hash = revalidate_fn()
            if ok and new_hash == snap.workspace_hash:
                self.snapshot_restored = True
                self.internal_status = "ACCEPTED"
                self._go("COMMIT")
                self._go("ACCEPT")
                self.commit_reason = f"finalize_{reason}_restored_snap_{snap.snap_id}"
                return True, {
                    "reason": self.commit_reason,
                    "workspace_hash": new_hash,
                    "restored": True,
                    "snap_id": snap.snap_id,
                }
        if self.internal_status != "VERIFIED_WEAK":
            self.internal_status = "FAILED"
        self._go("REJECT")
        self.commit_reason = f"reject_{reason}"
        return False, {"reason": self.commit_reason, "restored": False, "internal_status": self.internal_status}

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "e4_state": self.state,
            "e4_internal_status": self.internal_status,
            "e4_evidence_policy_passed": self.evidence_policy_passed,
            "e4_tests_passed": self.last_tests_passed,
            "e4_trivial_discounted": self.last_trivial_discounted,
            "e4_commit_reason": self.commit_reason,
            "e4_commit_gate_failures": list(self.commit_gate_failures[:8]),
            "e4_post_commit_tokens": self.post_commit_tokens,
            "e4_probes_run": self.probes_run,
            "e4_repair_used": self.repair_used,
            "e4_weak_suite_nudges": self.weak_suite_nudges,
            "e4_snapshot_restored": self.snapshot_restored,
            "e4_snapshots_captured": len(self.snapshots.records),
            "e4_contract_clauses": len(self.contract.clauses),
            "e4_transitions": list(self.transitions),
        }

    def cleanup(self) -> None:
        self.snapshots.cleanup()
