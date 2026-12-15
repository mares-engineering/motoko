"""Adversarial goal scope and durable budget integration checks."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("goal_regression_helpers", ROOT / "tests/motoko_regression.py")
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
helpers.SOURCE = ROOT / "motoko"

from motoko_core.goal_execution import GoalBudget, GoalBudgetExceeded, require_goal_scope, upgrade_goal_budget
from motoko_core.agentic import AgenticValidationError


class GoalExecutionTests(unittest.TestCase):
    def setUp(self):
        self.isolation = helpers.isolated_state()
        self.tmp = self.isolation.__enter__()
        self.addCleanup(self.isolation.__exit__, None, None, None)
        self.m = helpers.load_motoko()
        self.a = self.tmp / "project-a"
        self.b = self.tmp / "project-b"
        self.a.mkdir()
        self.b.mkdir()
        self.m.add_allowed_dir(str(self.a))
        self.m.add_allowed_dir(str(self.b))

    def action(self, target=None):
        return {"schema": "motoko-action-v1", "kind": "project_file_write", "path": str(target or self.a / "note.txt"), "mode": "create", "content": "synthetic\n"}

    def run_record(self, *, actions=None, planner=None, calls=2, tools=2, steps=4):
        goal = self.m.make_goal_loop_record("Synthetic bounded work", scope=[str(self.a)], planner=planner,
            allowed_effects=["read_context", "read_allowed_files", "propose_project_changes", "write_allowed_project"],
            budgets={"max_steps": steps, "max_model_calls": calls, "max_tool_calls": tools, "max_minutes": 1}, actions=actions)
        run = self.m.make_goal_run_record(goal)
        self.m.write_goal_run_record(run)
        return run

    def model_run(self, calls=1):
        run = self.run_record(planner=self.m.GOAL_LOOP_PLANNER_MODEL_CONFIRMED, calls=calls)
        self.m.build_goal_readonly_context = lambda *args, **kwargs: ("synthetic", [], {})
        return run

    def test_explicit_scope_rejects_other_allowlisted_project(self):
        target = self.b / "outside.txt"
        run = self.run_record(actions=[self.action(target)])
        output = self.m.execute_goal_run_record(run, yes=True)
        self.assertIn("outside the declared goal scope", output)
        self.assertFalse(target.exists())

    def test_proposal_and_apply_both_enforce_scope(self):
        target = self.b / "outside.txt"
        run = self.model_run()
        self.m.call_model = lambda *args, **kwargs: json.dumps({"proposed_actions": [self.action(target)]})
        self.m.execute_goal_readonly_run_record(run, yes=True)
        self.assertEqual(run["model_result"]["proposed_action_validations"][0]["status"], "rejected")
        output = self.m.apply_goal_proposals_text(run["id"], yes=True)
        self.assertIn("outside the declared goal scope", output)
        self.assertFalse(target.exists())

    def test_scope_canonicalizes_symlink_escape(self):
        (self.a / "link").symlink_to(self.b, target_is_directory=True)
        run = self.run_record(actions=[self.action(self.a / "link" / "outside.txt")])
        self.assertIn("outside the declared goal scope", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse((self.b / "outside.txt").exists())

    def test_scoped_write_completes_and_reserves_before_execution(self):
        run = self.run_record(actions=[self.action()])
        original = self.m.execute_action_record
        seen = []
        def execute(action, **kwargs):
            saved = self.m.find_goal_run_record(run["id"])
            seen.append((saved["tool_calls"], saved["steps_used"]))
            return original(action, **kwargs)
        self.m.execute_action_record = execute
        self.assertIn("status: completed", self.m.execute_goal_run_record(run, yes=True))
        self.assertEqual(seen, [(1, 1)])
        self.assertTrue((self.a / "note.txt").exists())

    def test_worktree_mapping_preserves_subtree_scope(self):
        wt = self.tmp / "managed"
        require_goal_scope(wt / "src/a.py", [self.a / "src"], worktrees=[(wt, self.a)])
        with self.assertRaises(AgenticValidationError):
            require_goal_scope(wt / "elsewhere/a.py", [self.a / "src"], worktrees=[(wt, self.a)])
        with self.assertRaises(AgenticValidationError):
            require_goal_scope(wt / "src/a.py", [self.a], worktrees=[(wt, self.b)])

    def test_exhausted_model_budget_survives_resume(self):
        run = self.model_run()
        run.update(status="interrupted", model_calls=1)
        self.m.write_goal_run_record(run)
        calls = []
        self.m.call_model = lambda *args, **kwargs: calls.append(1) or "{}"
        output = self.m.execute_goal_readonly_run_record(run, yes=True)
        self.assertIn("budget_exhausted", output)
        self.assertEqual(calls, [])
        self.assertEqual(run["model_calls"], 1)

    def test_failed_model_call_is_reserved_durably(self):
        run = self.model_run()
        seen = []
        def fail(*args, **kwargs):
            seen.append(self.m.find_goal_run_record(run["id"])["model_calls"])
            raise SystemExit("synthetic failed model")
        self.m.call_model = fail
        self.m.execute_goal_readonly_run_record(run, yes=True)
        self.assertEqual(seen, [1])
        self.assertIn("budget_exhausted", self.m.execute_goal_readonly_run_record(run, yes=True))
        self.assertEqual(seen, [1])

    def test_failed_tool_attempt_consumes_budget_on_retry(self):
        run = self.run_record(actions=[self.action()], tools=1)
        calls = []
        self.m.execute_action_record = lambda *args, **kwargs: (calls.append(1) or {"kind": "project_file_write"}, {"status": "failed", "error": "synthetic"})
        self.m.execute_goal_run_record(run, yes=True)
        self.assertIn("budget_exhausted", self.m.execute_goal_run_record(run, yes=True))
        self.assertEqual(calls, [1])

    def test_deadline_is_not_renewed_by_resume(self):
        run = self.run_record(actions=[self.action()])
        run.update(status="paused", budget_started_at="2000-01-01T00:00:00+00:00")
        self.m.write_goal_run_record(run)
        self.assertIn("budget_exhausted", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse((self.a / "note.txt").exists())

    def test_only_one_executor_can_spend_run_budget(self):
        run = self.run_record(actions=[self.action()])
        lock = self.m.goal_run_path(run["id"]).with_suffix(".lock")
        with self.m.exclusive_file_lock(lock):
            self.assertIn("already executing", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse((self.a / "note.txt").exists())

    def test_deadline_token_observes_parent_and_elapsed_time(self):
        import threading
        run = self.run_record(actions=[self.action()])
        parent = threading.Event()
        budget = GoalBudget(run, self.m.write_goal_run_record, parent)
        self.assertFalse(budget.is_set())
        parent.set()
        self.assertTrue(budget.is_set())
        parent.clear()
        budget.monotonic_deadline = 0
        self.assertTrue(budget.is_set())
        with self.assertRaises(GoalBudgetExceeded):
            budget.reserve(tool=1)

    def test_legacy_upgrade_preserves_spending_and_uncertainty(self):
        run = {"budgets": {"max_model_calls": 2, "max_tool_calls": 3}, "status": "running", "planner": "model_confirmed", "model_calls": 1}
        self.assertTrue(upgrade_goal_budget(run))
        self.assertEqual(run["model_calls"], 2)
        self.assertIn("uncertain", run["budget_migration_note"])
        self.assertFalse(upgrade_goal_budget(run))

    def test_direct_apply_requires_confirmation_without_changing_record(self):
        run = self.model_run()
        run.update(status="awaiting_confirmation", model_result={"proposed_actions": [self.action()]})
        self.m.write_goal_run_record(run)
        before = self.m.goal_run_path(run["id"]).read_bytes()
        self.assertIn("refused", self.m.apply_goal_run_record(run, yes=False))
        self.assertFalse((self.a / "note.txt").exists())
        self.assertEqual(before, self.m.goal_run_path(run["id"]).read_bytes())

    def test_planning_reserves_retrieve_plan_and_audit_then_apply(self):
        run = self.model_run()
        self.m.call_model = lambda *args, **kwargs: json.dumps({"proposed_actions": [self.action()]})
        self.m.execute_goal_readonly_run_record(run, yes=True)
        self.assertEqual(run["steps_used"], 3)
        self.assertEqual([row["phase"] for row in run["planner_steps"]], ["retrieve", "plan", "audit"])
        self.assertIn("completed", self.m.apply_goal_run_record(run, yes=True))
        self.assertEqual((run["steps_used"], run["tool_calls"], run["model_calls"]), (4, 1, 1))

    def test_three_step_planner_cannot_borrow_apply_steps(self):
        run = self.model_run()
        run["budgets"]["max_steps"] = 3
        self.m.write_goal_run_record(run)
        self.m.call_model = lambda *args, **kwargs: json.dumps({"proposed_actions": [self.action()]})
        self.m.execute_goal_readonly_run_record(run, yes=True)
        self.assertIn("budget_exhausted", self.m.apply_goal_run_record(run, yes=True))
        self.assertFalse((self.a / "note.txt").exists())
        self.assertEqual(run["model_calls"], 1)

    def test_confirmation_does_not_override_current_effect_or_permission(self):
        for restriction in ("effect", "permission"):
            with self.subTest(restriction=restriction):
                run = self.run_record(actions=[self.action()])
                if restriction == "effect":
                    run["allowed_effects"] = ["read_context"]
                    self.m.write_goal_run_record(run)
                with patch.dict(os.environ, {"MOTOKO_PERMISSIONS": "chat-only" if restriction == "permission" else "repo-read"}):
                    output = self.m.execute_goal_run_record(run, yes=True)
                self.assertIn("stopped", output)
                self.assertFalse((self.a / "note.txt").exists())
                self.assertEqual(run["tool_calls"], 0)

    def test_proposals_reject_missing_effects_and_malformed_actions(self):
        run = self.model_run()
        run["allowed_effects"].remove("write_allowed_project")
        rows = self.m.goal_proposed_action_validations(run, {"proposed_actions": [self.action(), "shell please"]})
        self.assertEqual([row["status"] for row in rows], ["rejected", "rejected"])

    def test_tool_catalog_identity_and_effects_are_intersected(self):
        self.m._agentic_eval_write_reader_tool()
        action = {"schema": "motoko-action-v1", "kind": "skill_tool_run", "skill": "eval-reader", "tool": "reader", "arguments": {"path": str(self.a / "input.txt")}}
        for allowed, effects, expected in ((["different/reader"], ["read_allowed_files", "write_motoko_state"], "allowed_tools"),
                                           (["eval-reader/reader"], ["read_allowed_files"], "effects")):
            run = self.run_record(actions=[action])
            run.update(allowed_tools=allowed, allowed_effects=effects)
            self.m.write_goal_run_record(run)
            self.assertIn(expected, self.m.execute_goal_run_record(run, yes=True))
            self.assertEqual(run["tool_calls"], 0)

    def test_missing_or_corrupt_checkpoint_cannot_replay_caller_snapshot(self):
        for corrupt in (False, True):
            run = self.run_record(actions=[self.action()])
            path = self.m.goal_run_path(run["id"])
            path.write_text("{") if corrupt else path.unlink()
            self.assertIn("refusing stale state", self.m.execute_goal_run_record(run, yes=True))
            self.assertFalse((self.a / "note.txt").exists())

    def test_stale_snapshot_cannot_rewind_durable_spending(self):
        run = self.run_record(actions=[self.action()], tools=1)
        stale = dict(run)
        run.update(tool_calls=1, status="interrupted")
        self.m.write_goal_run_record(run)
        self.assertIn("budget_exhausted", self.m.execute_goal_run_record(stale, yes=True))
        self.assertFalse((self.a / "note.txt").exists())

    @unittest.skipUnless(hasattr(os, "fork"), "requires process isolation")
    def test_process_crash_after_reservation_cannot_replay_spending(self):
        run = self.run_record(actions=[self.action()], tools=1)
        pid = os.fork()
        if pid == 0:
            self.m.execute_action_record = lambda *args, **kwargs: os._exit(0)
            self.m.execute_goal_run_record(run, yes=True)
            os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        self.assertEqual(self.m.find_goal_run_record(run["id"])["tool_calls"], 1)
        self.assertIn("budget_exhausted", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse((self.a / "note.txt").exists())

    def test_light_migration_is_bounded_and_eventually_visits_unlocked_records(self):
        records = [self.run_record(actions=[self.action()]) for _ in range(12)]
        for run in records:
            run.pop("budget_schema")
            run.update(status="interrupted", model_calls=0)
            self.m.write_goal_run_record(run)
        lock = self.m.goal_run_path(records[0]["id"]).with_suffix(".lock")
        with self.m.exclusive_file_lock(lock):
            self.m.upgrade_goal_run_budgets(limit=2)
            upgraded = [self.m.find_goal_run_record(run["id"]).get("budget_schema") for run in records]
            self.assertLessEqual(sum(bool(item) for item in upgraded), 2)
        for _ in range(40):
            self.m.upgrade_goal_run_budgets(limit=2)
        for run in records:
            saved = self.m.find_goal_run_record(run["id"])
            self.assertTrue(saved.get("budget_schema"))
            self.assertEqual(saved["model_calls"], saved["budgets"]["max_model_calls"])
        if self.m._GOAL_BUDGET_UPGRADE_SCAN is not None:
            self.m._GOAL_BUDGET_UPGRADE_SCAN[1].close()
            self.m._GOAL_BUDGET_UPGRADE_SCAN = None

    def test_scoped_managed_worktree_lifecycle_and_revoked_source(self):
        def git(*args, cwd=self.a):
            return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
        git("init", "-b", "master")
        git("config", "user.name", "Synthetic Test")
        git("config", "user.email", "test@example.invalid")
        git("config", "commit.gpgsign", "false")
        (self.a / "seed.txt").write_text("seed\n")
        git("add", "seed.txt")
        git("commit", "-m", "Initialize synthetic project")
        wt = self.m.default_git_worktree_path(self.a, "scoped")
        create = {"schema": "motoko-action-v1", "kind": "git_worktree_create", "repo": str(self.a), "path": str(wt), "branch": "scoped", "base": "master"}
        commit = {"schema": "motoko-action-v1", "kind": "git_commit", "repo": str(wt), "paths": ["note.txt"], "message": "Add scoped note"}
        run = self.run_record(actions=[create, self.action(wt / "note.txt"), commit], tools=3)
        self.assertIn("status: completed", self.m.execute_goal_run_record(run, yes=True))
        self.assertEqual(git("show", "HEAD:note.txt", cwd=wt).stdout, "synthetic\n")
        revoked = self.run_record(actions=[self.action(wt / "revoked.txt")])
        with patch.object(self.m, "allowed_dirs", return_value=[self.b]):
            self.assertIn("stopped", self.m.execute_goal_run_record(revoked, yes=True))
        self.assertFalse((wt / "revoked.txt").exists())
        merge = {"schema": "motoko-action-v1", "kind": "git_worktree_merge", "repo": str(self.a), "path": str(wt), "branch": "scoped", "target_branch": "master"}
        remove = {"schema": "motoko-action-v1", "kind": "git_worktree_remove", "path": str(wt)}
        run = self.run_record(actions=[merge, remove])
        self.assertIn("status: completed", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse(wt.exists())
        self.assertEqual((self.a / "note.txt").read_text(), "synthetic\n")

    def test_goal_retrieval_does_not_expand_subtree_scope_to_repo(self):
        src = self.a / "src"
        src.mkdir()
        run = self.model_run()
        run["scope"] = [str(src), str(self.b)]
        with patch.object(self.m, "project_scope_for_request", return_value={"roots": [str(self.a)], "project": {"root": str(self.a)}}):
            scope = self.m.goal_readonly_project_scope(run)
        self.assertEqual(self.m.project_scope_roots(scope), {str(src), str(self.b)})

    def test_resume_interrupted_apply_preserves_proposals_and_call_count(self):
        import threading
        run = self.model_run()
        run["budgets"]["max_steps"] = 5
        self.m.write_goal_run_record(run)
        self.m.call_model = lambda *args, **kwargs: json.dumps({"proposed_actions": [self.action(), self.action(self.a / "second.txt")]})
        self.m.execute_goal_run_record(run, yes=True)
        original = self.m.execute_action_record
        token = threading.Event()
        def interrupt_after_one(action, **kwargs):
            result = original(action, **kwargs)
            token.set()
            return result
        with patch.object(self.m, "execute_action_record", interrupt_after_one):
            self.assertIn("interrupted", self.m.apply_goal_run_record(run, yes=True, cancel_event=token))
        self.m.call_model = lambda *args, **kwargs: self.fail("resume must not replan reviewed actions")
        self.assertIn("completed", self.m.resume_goal_run_text(run["id"], yes=True))
        saved = self.m.find_goal_run_record(run["id"])
        self.assertEqual((saved["steps_used"], saved["model_calls"], saved["tool_calls"]), (5, 1, 2))
        self.assertTrue((self.a / "second.txt").exists())

    def test_scope_root_replacement_does_not_retarget_authority(self):
        run = self.run_record(actions=[self.action(self.a / "nested" / "outside.txt")])
        self.a.rmdir()
        self.a.symlink_to(self.b, target_is_directory=True)
        (self.b / "nested").mkdir()
        self.assertIn("scope changed", self.m.execute_goal_run_record(run, yes=True))
        self.assertFalse((self.b / "nested" / "outside.txt").exists())

    def test_existing_worktree_cannot_be_claimed_by_a_new_proposal(self):
        wt = self.m.default_git_worktree_path(self.b, "foreign")
        wt.mkdir(parents=True)
        self.m.register_managed_git_worktree(repo=self.b, path=wt, branch="foreign", base="master", status="active")
        create = {"schema": "motoko-action-v1", "kind": "git_worktree_create", "repo": str(self.a), "path": str(wt), "branch": "claimed", "base": "master"}
        run = self.model_run()
        rows = self.m.goal_proposed_action_validations(run, {"proposed_actions": [create, self.action(wt / "claim.txt")]})
        self.assertTrue(all(row["status"] == "rejected" for row in rows))

    def test_negative_or_nonfinite_accounting_is_refused(self):
        for field, value in (("tool_calls", -1), ("steps_used", -2), ("max_minutes", float("nan"))):
            run = self.run_record(actions=[self.action()])
            if field.startswith("max_"):
                run["budgets"][field] = value
            else:
                run[field] = value
            self.m.write_goal_run_record(run)
            self.assertIn("budget_exhausted", self.m.execute_goal_run_record(run, yes=True))
            self.assertFalse((self.a / "note.txt").exists())

    def test_goal_deadline_interrupts_real_stalled_model_and_releases_residency(self):
        from motoko_io import stalled_model

        for transport in ("tcp", "unix"):
            for phase in ("headers", "json"):
                with self.subTest(transport=transport, phase=phase), stalled_model(transport, phase) as (route, ready):
                    run = self.model_run()
                    run["budgets"]["max_minutes"] = 0.02
                    self.m.write_goal_run_record(run)
                    outputs, errors = [], []
                    def execute():
                        try:
                            outputs.append(self.m.execute_goal_run_record(run, yes=True))
                        except BaseException as exc:
                            errors.append(exc)
                    with patch.multiple(self.m,
                        model_route_for_request=lambda *a, **k: (route, {}),
                        model_route=lambda *a, **k: route,
                        prepare_route_residency_for_request=lambda *a, **k: [],
                    ):
                        worker = threading.Thread(target=execute, daemon=True)
                        started = time.monotonic()
                        worker.start()
                        self.assertTrue(ready.wait(2), errors)
                        worker.join(2)
                        self.assertFalse(worker.is_alive(), "goal deadline left model worker stalled")
                        self.assertLess(time.monotonic() - started, 2.5)
                        self.assertEqual(errors, [])
                        self.assertIn("budget_exhausted", outputs[0])
                        saved = self.m.find_goal_run_record(run["id"])
                        self.assertEqual(saved["model_calls"], 1)
                        self.assertEqual(saved["status"], "budget_exhausted")
                        self.assertIn("budget_exhausted", self.m.resume_goal_run_text(run["id"], yes=True))
                        # A separate request succeeds under the same route lease.
                        with self.m.open_model_response(route, {"stream": False}, timeout=1,
                                                        socket_activation_min_timeout=0) as response:
                            self.assertEqual(self.m.read_json_response(response), "hello")

    def test_goal_deadline_interrupts_backpressured_approved_tool_and_keeps_receipt(self):
        helpers.write_demo_tool(self.m)
        scripts = self.m.skills_dir() / "tool-backed-skill" / "scripts"
        metadata_path = scripts / "demo.tool.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update(allowed_effects=["write_motoko_state"],
                        argument_schema={"type": "object", "properties": {"payload": {"type": "string"}}},
                        timeout_seconds=20, max_stdout_bytes=100, max_stderr_bytes=100)
        metadata_path.write_text(json.dumps(metadata))
        (scripts / "demo.py").write_text("import time\ntime.sleep(20)\n")
        self.m.approve_skill_tool_text("tool-backed-skill", "demo", yes=True)
        action = {"schema": "motoko-action-v1", "kind": "skill_tool_run", "skill": "tool-backed-skill",
                  "tool": "demo", "arguments": {"payload": "x" * 2000000}}
        run = self.run_record(actions=[action], tools=1)
        run["allowed_effects"].extend(["write_motoko_state", "external_process"])
        run["budgets"]["max_minutes"] = 0.02
        self.m.write_goal_run_record(run)
        start = time.monotonic()
        output = self.m.execute_goal_run_record(run, yes=True)
        self.assertIn("budget_exhausted", output)
        self.assertLess(time.monotonic() - start, 2.5)
        saved = self.m.find_goal_run_record(run["id"])
        self.assertEqual(saved["tool_calls"], 1)
        receipts = list((self.m.state_root() / "tool-runs").glob("*/result.json"))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())["status"], "interrupted")
        self.assertIn("budget_exhausted", self.m.resume_goal_run_text(run["id"], yes=True))
        self.assertEqual(len(list((self.m.state_root() / "tool-runs").glob("*/result.json"))), 1)


if __name__ == "__main__":
    unittest.main()
