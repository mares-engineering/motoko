"""Code-owned scope and cumulative execution limits for durable goals."""

from __future__ import annotations

import datetime as dt
import pathlib
import math
import threading
import time

from motoko_core.agentic import AgenticValidationError


GOAL_BUDGET_SCHEMA = "goal-execution-budget-v2"


def canonical_path(value: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(value).expanduser().resolve(strict=False)


def path_within(path: pathlib.Path, root: pathlib.Path) -> bool:
    return path == root or path.is_relative_to(root)


def require_goal_scope(path, scope, *, worktrees=()) -> None:
    """Apply a declared scope; empty legacy scopes retain global policy.

    Worktree mappings come from code-owned registry entries or validated create
    proposals, never from a model's assertion that a path belongs to a project.
    Mapping preserves the relative path, so a subtree scope stays a subtree.
    """
    roots = [canonical_path(root) for root in scope or []]
    if not roots:
        return
    candidate = canonical_path(path)
    if any(path_within(candidate, root) for root in roots):
        return
    for worktree, repo in worktrees:
        wt = canonical_path(worktree)
        if path_within(candidate, wt):
            mapped = canonical_path(repo) / candidate.relative_to(wt)
            if any(path_within(mapped, root) for root in roots):
                return
    raise AgenticValidationError("action path is outside the declared goal scope")


class GoalBudgetExceeded(AgenticValidationError):
    pass


def upgrade_goal_budget(run: dict) -> bool:
    """Add accounting without resetting previously recorded spending.

    Old records did not preserve every failed attempt. In-flight legacy runs
    therefore conservatively consume the relevant remaining allowance rather
    than pretending an interrupted request was free.
    """
    if run.get("budget_schema") == GOAL_BUDGET_SCHEMA:
        return False
    budgets = run.get("budgets") or {}
    action_rows = list(run.get("action_results") or []) + list(run.get("apply_results") or [])
    attempted = sum(row.get("status") not in {None, "pending"} for row in action_rows if isinstance(row, dict))
    run["tool_calls"] = max(int(run.get("tool_calls") or 0), attempted)
    model_done = bool(run.get("model_result") or run.get("readonly_result"))
    run["model_calls"] = max(int(run.get("model_calls") or 0), int(model_done))
    if run.get("status") not in {None, "queued", "draft", "completed", "applied"}:
        # Legacy checkpoints omitted failed/retried requests, including ones
        # stopped before an output record. Neither restart nor migration may
        # manufacture a fresh allowance from that missing evidence.
        for key in ("model_calls", "tool_calls"):
            run[key] = max(run[key], int(budgets.get("max_" + key) or 0))
        run["steps_used"] = max(int(run.get("steps_used") or 0), int(budgets.get("max_steps") or 0))
        run["budget_migration_note"] = "legacy spending is uncertain; remaining allowance conservatively consumed; review a new goal to continue"
    run["steps_used"] = max(int(run.get("steps_used") or 0), run["tool_calls"] + 3 * int(model_done))
    run["scope"] = [str(canonical_path(root)) for root in run.get("scope", [])]
    if run.get("status") not in {None, "queued", "draft"}:
        run.setdefault("budget_started_at", run.get("created") or run.get("updated"))
    run["budget_schema"] = GOAL_BUDGET_SCHEMA
    return True


class GoalBudget:
    """Thread-safe reservations persisted before any request/action starts.

    Time is a wall-clock deadline from first execution. Pauses, review waits,
    process downtime and retries consume that same deadline; resume cannot
    renew a goal's authority. A monotonic bound protects the live invocation
    from wall-clock adjustment.
    """

    def __init__(self, run, save, cancel_event=None):
        self.run = run
        self.save = save
        self.parent = cancel_event
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.prepaid = 0
        upgrade_goal_budget(run)
        for key in ("model_calls", "tool_calls", "steps_used"):
            value = run.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GoalBudgetExceeded("invalid persisted goal spending")
        for key in ("max_model_calls", "max_tool_calls", "max_steps", "max_minutes"):
            value = run.get("budgets", {}).get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise GoalBudgetExceeded("invalid goal budget limit")
        stamp = run.get("budget_started_at")
        if not stamp:
            stamp = dt.datetime.now(dt.timezone.utc).isoformat()
            run["budget_started_at"] = stamp
        try:
            start = dt.datetime.fromisoformat(str(stamp))
            if start.tzinfo is None:
                start = start.replace(tzinfo=dt.timezone.utc)
            self.deadline = start.timestamp() + float(run["budgets"]["max_minutes"]) * 60
        except (ValueError, TypeError, KeyError) as exc:
            raise GoalBudgetExceeded("invalid goal time budget or start timestamp") from exc
        self.monotonic_deadline = time.monotonic() + max(0, self.deadline - time.time())
        save(run)

    def remaining_seconds(self):
        return max(0.0, min(self.deadline - time.time(), self.monotonic_deadline - time.monotonic()))

    def is_set(self):
        return self.cancelled.is_set() or bool(self.parent is not None and self.parent.is_set()) or self.remaining_seconds() <= 0

    def set(self):
        self.cancelled.set()
        if self.parent is not None:
            self.parent.set()

    def wait(self, timeout=None):
        end = time.monotonic() + (float(timeout) if timeout is not None else self.remaining_seconds())
        while not self.is_set():
            left = end - time.monotonic()
            if left <= 0:
                break
            self.cancelled.wait(min(0.05, left, self.remaining_seconds()))
        return self.is_set()

    def check_time(self):
        if self.remaining_seconds() <= 0:
            raise GoalBudgetExceeded("goal elapsed-time budget exhausted (pause and review time count)")

    def ensure_available(self, *, model=0, tool=0, steps=0):
        with self.lock:
            self.check_time()
            increments = {"model_calls": model, "tool_calls": tool, "steps_used": steps}
            limits = {"model_calls": "max_model_calls", "tool_calls": "max_tool_calls", "steps_used": "max_steps"}
            for key, increment in increments.items():
                if not isinstance(increment, int) or increment < 0:
                    raise GoalBudgetExceeded("invalid goal reservation")
                if int(self.run.get(key) or 0) + increment > int(self.run["budgets"][limits[key]]):
                    raise GoalBudgetExceeded(f"goal {limits[key]} budget exhausted")

    def reserve(self, *, model=0, tool=0, steps=0):
        with self.lock:
            self.ensure_available(model=model, tool=tool, steps=steps)
            increments = {"model_calls": model, "tool_calls": tool, "steps_used": steps}
            for key, increment in increments.items():
                self.run[key] = int(self.run.get(key) or 0) + increment
            self.save(self.run)

    def prepay_model(self, *, steps=0):
        with self.lock:
            self.reserve(model=1, steps=steps)
            self.prepaid += 1

    def model_request(self):
        with self.lock:
            self.check_time()
            if self.prepaid:
                self.prepaid -= 1
            else:
                self.reserve(model=1)
