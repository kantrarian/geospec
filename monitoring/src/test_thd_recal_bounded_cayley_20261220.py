#!/usr/bin/env python
"""Offline tests for the bounded THD recalibration (cayley 2026-12-20; codex 8dc76c2e9).

No network, no provider, no host. The recalibration is replaced by a stand-in child process that behaves the way
the real one did on 2026-12-20 (still running at the budget) and in the neighbouring cases. What these tests can
show: the wrapper returns within the budget plus a short reap allowance; the whole process tree is gone; nothing
incomplete is left under a selectable name; every baseline that existed before is byte-identical with the same
modification time; and the report names the newest complete file with its actual age. What they cannot show:
anything about the host's launcher, its nested job, or a real provider.

Run: python -m unittest test_thd_recal_bounded_cayley_20261220   (from monitoring/src)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import station_baselines as SB                     # noqa: E402
import thd_recal_bounded_cayley_20261220 as W      # noqa: E402

WINDOWS = os.name == "nt"
NOW = datetime(2026, 12, 20, 12, 20, 0, tzinfo=timezone.utc)     # fixture clock; no test reads the wall clock for ages
PRIOR_NAME = "thd_baselines_20261212.json"
NEW_NAME = "thd_baselines_20261220.json"
PRIOR_MTIME = datetime(2026, 12, 13, 1, 38, 26, tzinfo=timezone.utc).timestamp()
BUDGET = 4.0
ALLOWANCE = 12.0     # reap + process start; far below anything that matters against a 3,600 s launcher window


def _file(mean, period, day):
    return {"IU.TUC": {"station": "IU.TUC", "mean_thd": mean, "std_thd": 0.06, "n_samples": 91,
                       "calibration_period": period, "calibration_date": day},
            "_recal_attempts": [{"station": "IU.TUC", "outcome": "VALUE", "disposition": "RECALIBRATED"}]}


PRIOR = _file(0.371, "2026-08-14 to 2026-11-12", "2026-12-12")
NEW = _file(0.402, "2026-08-22 to 2026-11-20", "2026-12-20")

STANDIN = r'''
import json, os, subprocess, sys, time
mode, bdir, name, pidfile, grandchild, payload = sys.argv[1:7]
pids = {"child": os.getpid()}
if grandchild == "1":
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    pids["grandchild"] = g.pid
with open(pidfile + ".tmp", "w") as fh:
    json.dump(pids, fh)
os.replace(pidfile + ".tmp", pidfile)
final = os.path.join(bdir, name)
text = open(payload[1:], encoding="utf-8").read() if payload.startswith("@") else payload
if mode == "hang_truncated":            # the pre-patch writer, killed mid-write: half a file under the final name
    with open(final, "w") as fh:
        fh.write(text[: len(text) // 2]); fh.flush(); os.fsync(fh.fileno())
    time.sleep(600)
elif mode == "hang_partial":            # the patched writer, killed mid-write: half a file under the partial name
    with open(final + ".partial-%d" % os.getpid(), "w") as fh:
        fh.write(text[: len(text) // 2]); fh.flush(); os.fsync(fh.fileno())
    time.sleep(600)
elif mode == "hang_after_complete":     # finished and renamed, then never returned
    part = final + ".partial-%d" % os.getpid()
    with open(part, "w") as fh:
        fh.write(text)
    os.replace(part, final)
    time.sleep(600)
elif mode == "hang_nothing":            # 2026-12-20 as observed: still fetching, nothing written
    time.sleep(600)
elif mode == "ok_complete":
    part = final + ".partial-%d" % os.getpid()
    with open(part, "w") as fh:
        fh.write(text)
    os.replace(part, final)
    sys.exit(0)
elif mode == "fail":
    sys.exit(3)
elif mode == "ok_nothing":              # exit 0 and no baseline file: what run_recal did before r3 when no station calibrated
    sys.exit(0)
elif mode == "change_prior":
    with open(os.path.join(bdir, payload), "ab") as fh:
        fh.write(b" ")
    sys.exit(0)
elif mode == "touch_prior":             # same bytes, new modification time: the daily script's trigger reads mtime
    os.utime(os.path.join(bdir, payload), (1800000000, 1800000000))
    sys.exit(0)
else:
    sys.exit(99)
'''


def _alive(pid):
    if not WINDOWS:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == 259   # STILL_ACTIVE
    finally:
        k.CloseHandle(h)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="thdbound-"))
        self.bdir = self.tmp / "baselines"
        self.bdir.mkdir()
        self.standin = self.tmp / "standin.py"
        self.standin.write_text(STANDIN, encoding="utf-8")
        self.pidfile = self.tmp / "pids.json"
        self._started = []

    def tearDown(self):
        for pid in self._started:      # only processes these tests started, by id
            if _alive(pid):
                if WINDOWS:
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
                else:
                    os.kill(pid, 9)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def put_prior(self, name=PRIOR_NAME, content=PRIOR):
        p = self.bdir / name
        p.write_text(json.dumps(content, indent=2), encoding="utf-8")
        os.utime(p, (PRIOR_MTIME, PRIOR_MTIME))
        return p

    def argv(self, mode, grandchild=True, name=NEW_NAME, payload=None):
        return [sys.executable, str(self.standin), mode, str(self.bdir), name, str(self.pidfile),
                "1" if grandchild else "0", json.dumps(NEW, indent=2) if payload is None else payload]

    def run_bounded(self, mode, scored_day="2026-12-18", budget=BUDGET, **kw):
        t0 = time.monotonic()
        status, receipt = W.run_bounded(self.argv(mode, **kw), budget, self.bdir, lambda: NOW, scored_day=scored_day)
        self.elapsed = time.monotonic() - t0
        self.pids = json.loads(self.pidfile.read_text()) if self.pidfile.exists() else {}
        self._started.extend(self.pids.values())
        return status, receipt

    def selectable(self):
        return sorted(p.name for p in self.bdir.glob(W.GLOB))

    def assert_tree_gone(self):
        self.assertIn("child", self.pids, "the stand-in never recorded its pids; the test proves nothing")
        for role, pid in self.pids.items():
            self.assertFalse(_alive(pid), "%s (pid %d) is still running" % (role, pid))


class SlowCalibration(Base):
    """The 2026-12-20 case: the recalibration is still running at the budget."""

    def test_valid_prior_is_preserved_with_its_actual_age(self):
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        status, r = self.run_bounded("hang_truncated")
        # stopped at the budget, with time left for the rest of the run
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assertEqual(r["outcome"], "BUDGET_REACHED")
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_WITH_DATED_PRIOR"))
        self.assertEqual(set(r["continuation"]["checks"].values()), {True})
        self.assertGreaterEqual(self.elapsed, BUDGET)
        self.assertLess(self.elapsed, BUDGET + ALLOWANCE)
        # the whole tree, not just the direct child
        self.assert_tree_gone()
        self.assertIn("grandchild", self.pids)
        self.assertIs(r["kill_group"]["tree_reaped"], True)
        if WINDOWS:
            self.assertGreaterEqual(r["kill_group"]["total_processes_ever"], 2)
            self.assertGreaterEqual(r["kill_group"]["active_processes_when_ended"], 2)
        # the half-written file is not selectable any more, and was not deleted
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual(len(r["rejected_files"]), 1)
        rejected = self.bdir / r["rejected_files"][0]
        self.assertTrue(rejected.exists())
        self.assertEqual(rejected.read_text(), json.dumps(NEW, indent=2)[: len(json.dumps(NEW, indent=2)) // 2])
        rec = [x for x in r["baseline_files"] if x["name"] == NEW_NAME][0]
        self.assertEqual((rec["state"], rec["reason"]), ("NEW_INCOMPLETE_REJECTED", "UNREADABLE_AS_JSON"))
        # the prior baseline: same bytes, same modification time
        self.assertEqual(_sha(prior), sha)
        self.assertEqual(prior.stat().st_mtime_ns, mtime_ns)
        rec = [x for x in r["baseline_files"] if x["name"] == PRIOR_NAME][0]
        self.assertEqual((rec["state"], rec["mtime_unchanged"]), ("UNCHANGED", True))
        self.assertIs(r["prior_file_changed"], False)
        # its actual age, three ways, against the fixture clock
        n = r["prior"]["newest_complete_file"]
        self.assertEqual((n["name"], n["sha256"], n["name_day"], n["window_end"]),
                         (PRIOR_NAME, sha, "2026-12-12", "2026-11-12"))
        self.assertEqual(n["mtime_utc"], "2026-12-13T01:38:26Z")
        self.assertEqual(n["age_days_by_name"], 8.514)
        self.assertEqual(n["age_days_by_mtime"], 7.446)
        self.assertEqual(n["age_days_by_window_end"], 38.514)
        # and the scored-day selector still lands on it
        self.assertEqual(r["prior"]["in_force_for_scored_day"]["name"], PRIOR_NAME)
        got = SB.baseline_as_of("TUC", "IU", "2026-12-18", bdir=self.bdir)
        self.assertEqual((got.source_file, got.mean_thd), (PRIOR_NAME, 0.371))

    def test_nothing_written_matches_the_observed_incident(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("hang_nothing")
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assert_tree_gone()
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual((r["rejected_files"], r["new_complete_files"], r["leftovers_after"]), ([], [], []))
        self.assertEqual(_sha(prior), sha)

    def test_no_prior_at_all(self):
        status, r = self.run_bounded("hang_truncated")
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assertLess(self.elapsed, BUDGET + ALLOWANCE)
        self.assert_tree_gone()
        self.assertEqual(self.selectable(), [])                     # the truncated file did not become the baseline
        self.assertEqual(len(r["rejected_files"]), 1)
        self.assertIsNone(r["prior"]["newest_complete_file"])       # nothing invented
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_NO_DATED_PRIOR"))
        self.assertIsNone(r["prior"]["in_force_for_scored_day"]["name"])
        self.assertIn("NO_DATED_FILE_ON_OR_BEFORE_THE_SCORED_DAY", r["prior"]["in_force_for_scored_day"]["note"])
        # the selector falls back to the built-in default, exactly as it would with an empty directory
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-18", bdir=self.bdir),
                         SB._BUILTIN_BASELINES.get("IU.TUC"))

    def test_prior_exists_but_none_is_eligible_for_the_scored_day(self):
        self.put_prior(name="thd_baselines_20261219.json")          # complete, but named after the scored day
        status, r = self.run_bounded("hang_truncated", scored_day="2026-12-18")
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assert_tree_gone()
        self.assertEqual(r["prior"]["newest_complete_file"]["name"], "thd_baselines_20261219.json")
        self.assertIsNone(r["prior"]["in_force_for_scored_day"]["name"])     # newest complete is NOT what is in force
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_NO_DATED_PRIOR"))
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-18", bdir=self.bdir),
                         SB._BUILTIN_BASELINES.get("IU.TUC"))

    def test_patched_writer_leaves_only_an_unselectable_partial(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("hang_partial")
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assert_tree_gone()
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual(r["rejected_files"], [])                    # nothing selectable appeared, so nothing to reject
        self.assertEqual(len(r["leftovers_after"]), 1)
        self.assertIn(W.PARTIAL_MARK, r["leftovers_after"][0])
        self.assertTrue((self.bdir / r["leftovers_after"][0]).exists())      # reported, not removed
        self.assertEqual(_sha(prior), sha)

    def test_complete_file_then_hang_is_kept_but_not_used_for_an_earlier_scored_day(self):
        self.put_prior()
        status, r = self.run_bounded("hang_after_complete")
        self.assertEqual(status, W.EXIT_TIMEOUT)                     # still a timeout: the step did not finish
        self.assert_tree_gone()
        self.assertEqual(r["new_complete_files"], [NEW_NAME])
        self.assertEqual(self.selectable(), [PRIOR_NAME, NEW_NAME])
        self.assertEqual(r["prior"]["newest_complete_file"]["name"], NEW_NAME)
        # the scored-day selector: a file named after the scored day is never used for it
        self.assertEqual(r["prior"]["in_force_for_scored_day"]["name"], PRIOR_NAME)
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-18", bdir=self.bdir).mean_thd, 0.371)
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-19", bdir=self.bdir).mean_thd, 0.371)
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-20", bdir=self.bdir).mean_thd, 0.402)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_WITH_DATED_PRIOR"))
        self.assertIs(r["continuation"]["checks"]["effective_baseline_unchanged"], True)
        # r3: a complete file exists, but the step did not finish, so nothing is claimed as refreshed -- no station either
        self.assertEqual((r["continuation"]["refreshed"], r["refresh"]["refreshed"], r["refresh"]["new_complete_files"]), (False, False, [NEW_NAME]))
        self.assertEqual(r["refresh"]["stations"], dict(refreshed=[], carried_forward_or_unavailable=[]))

    def test_budget_reached_is_not_safe_when_the_baseline_in_force_changed_under_it(self):
        # the same run, judged for a scored day the new file IS in force for: stopped at the budget, tree reaped,
        # exit 124 -- and still a HALT, because the baseline for that day changed without a completed recalibration
        self.put_prior()
        status, r = self.run_bounded("hang_after_complete", scored_day="2026-12-20")
        self.assertEqual(status, W.EXIT_TIMEOUT)
        self.assert_tree_gone()
        self.assertEqual(r["prior_before"]["in_force_for_scored_day"]["name"], PRIOR_NAME)
        self.assertEqual(r["prior"]["in_force_for_scored_day"]["name"], NEW_NAME)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("HALT", "EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION"))


class OrdinaryEndings(Base):
    def test_completed_in_time(self):
        self.put_prior()
        status, r = self.run_bounded("ok_complete", grandchild=False)
        self.assertEqual((status, r["outcome"], r["child_exit_status"]), (0, "CHILD_EXITED", 0))
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]), ("CONTINUE", "COMPLETED_REFRESHED_WITH_DATED_PRIOR"))
        self.assertLess(self.elapsed, BUDGET)
        self.assertEqual(r["new_complete_files"], [NEW_NAME])
        self.assertEqual(r["leftovers_after"], [])

    def test_exit_0_with_no_new_file_is_not_refreshed_and_continues_on_the_unchanged_prior(self):
        """codex c2562ad2f item 2: the old wrapper called this COMPLETED_WITH_DATED_PRIOR."""
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        status, r = self.run_bounded("ok_nothing", grandchild=False)
        self.assertEqual((status, r["outcome"], r["child_exit_status"]), (0, "CHILD_EXITED", 0))
        c = r["continuation"]
        self.assertEqual((c["decision"], c["class"], c["refreshed"], c["calibration_basis"]),
                         ("CONTINUE", "NOT_REFRESHED_CHILD_EXIT_0_NO_NEW_COMPLETE_FILE_WITH_DATED_PRIOR", False, "CARRIED_FORWARD_PRIOR_NOT_REFRESHED"))
        self.assertEqual((r["new_complete_files"], r["refresh"]["refreshed"], r["refresh"]["stations"]["refreshed"]), ([], False, []))
        self.assertEqual((_sha(prior), prior.stat().st_mtime_ns, self.selectable()), (sha, mtime_ns, [PRIOR_NAME]))

    def test_a_real_refresh_names_its_stations(self):
        self.put_prior()
        status, r = self.run_bounded("ok_complete", grandchild=False)
        c = r["continuation"]
        self.assertEqual((status, c["class"], c["refreshed"], c["calibration_basis"]), (0, "COMPLETED_REFRESHED_WITH_DATED_PRIOR", True, "NEW_COMPLETE_FILE_WRITTEN"))
        self.assertEqual((r["refresh"]["refreshed"], r["refresh"]["new_complete_files"]), (True, [NEW_NAME]))
        self.assertTrue(r["refresh"]["stations"]["refreshed"])
        self.assertTrue(all(x["disposition"] == "RECALIBRATED" and x["file"] == NEW_NAME for x in r["refresh"]["stations"]["refreshed"]))
        self.assertTrue(all(x["disposition"] != "RECALIBRATED" for x in r["refresh"]["stations"]["carried_forward_or_unavailable"]))

    def test_start_failure_with_a_possibly_live_child_is_a_halt(self):
        """codex c2562ad2f ruling 2: 123 continues only for a CONFIRMED non-start."""
        self.put_prior()

        class Group:
            method = "STAND_IN"

            def start(self, argv, cwd):
                raise W.NotStarted("resume failed and the kill could not be confirmed", no_live_child=False)

            def close(self):
                pass

        with mock.patch.object(W, "_group", return_value=Group()):
            status, r = W.run_bounded(self.argv("ok_complete", grandchild=False), BUDGET, self.bdir, lambda: NOW, scored_day="2026-12-18")
        self.assertEqual((status, r["outcome"], r["no_live_child_confirmed"]), (W.EXIT_NOT_STARTED, "NOT_STARTED", False))
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]), ("HALT", "TREE_NOT_CONFIRMED_GONE"))

    def test_failed_in_time_passes_its_status_through(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("fail", grandchild=False)
        self.assertEqual((status, r["outcome"]), (3, "CHILD_EXITED"))
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "CHILD_FAILED_IN_TIME_NOT_REFRESHED_WITH_DATED_PRIOR"))
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual(_sha(prior), sha)

    def test_child_exits_but_leaves_a_descendant_running(self):
        self.put_prior()
        status, r = self.run_bounded("ok_complete", grandchild=True)
        self.assertEqual(r["outcome"], "CHILD_EXITED")
        self.assert_tree_gone()
        if WINDOWS:
            self.assertEqual(status, 0)
            self.assertIs(r["kill_group"]["tree_reaped"], True)

    def test_changed_prior_file_is_reported_and_left_alone(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("change_prior", grandchild=False, payload=PRIOR_NAME)
        self.assertEqual(status, W.EXIT_PRIOR_CHANGED)
        self.assertIs(r["prior_file_changed"], True)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("HALT", "PREEXISTING_FILE_CHANGED_OR_MISSING"))
        rec = [x for x in r["baseline_files"] if x["name"] == PRIOR_NAME][0]
        self.assertEqual((rec["state"], rec["sha256_before"]), ("PRIOR_FILE_CHANGED", sha))
        self.assertEqual(_sha(prior), rec["sha256_after"])           # the wrapper did not touch it
        self.assertEqual(self.selectable(), [PRIOR_NAME])

    def test_completed_recalibration_may_bring_in_its_own_new_file(self):
        self.put_prior()
        status, r = self.run_bounded("ok_complete", grandchild=False, scored_day="2026-12-20")
        self.assertEqual(status, 0)
        self.assertEqual(r["prior"]["in_force_for_scored_day"]["name"], NEW_NAME)
        self.assertIs(r["continuation"]["checks"]["effective_baseline_unchanged"], False)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]), ("CONTINUE", "COMPLETED_REFRESHED_WITH_DATED_PRIOR"))

    def test_changed_modification_time_alone_is_a_halt(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("touch_prior", grandchild=False, payload=PRIOR_NAME)
        self.assertEqual(_sha(prior), sha)                           # the bytes really are the same
        self.assertEqual(status, W.EXIT_PRIOR_CHANGED)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]), ("HALT", "PREEXISTING_FILE_MTIME_CHANGED"))

    def test_tree_not_confirmed_gone_is_125_and_a_halt(self):
        self.put_prior()
        real = W._group

        def stubborn():
            g = real()
            g.counts = lambda: (1, 2)                                # the job never reports empty
            return g

        with mock.patch.object(W, "_group", stubborn), mock.patch.object(W, "REAP_WAIT_SECONDS", 0.5):
            status, r = self.run_bounded("hang_nothing")
        self.assertEqual(status, W.EXIT_NOT_REAPED)
        self.assertIs(r["kill_group"]["tree_reaped"], False)
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]), ("HALT", "TREE_NOT_CONFIRMED_GONE"))

    def test_kill_group_unavailable_starts_nothing_and_changes_nothing(self):
        # e.g. the host refuses a nested job: the recalibration must not run unbounded as a fallback
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        with mock.patch.object(W, "_group", side_effect=OSError("AssignProcessToJobObject failed: 5")):
            status, r = W.run_bounded(self.argv("ok_complete", grandchild=False), BUDGET, self.bdir, lambda: NOW,
                                      scored_day="2026-12-18")
        self.assertEqual((status, r["outcome"]), (W.EXIT_NOT_STARTED, "NOT_STARTED"))
        self.assertIn("AssignProcessToJobObject failed: 5", r["not_started_reason"])
        self.assertFalse(self.pidfile.exists())                      # the child was never started
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual((_sha(prior), prior.stat().st_mtime_ns), (sha, mtime_ns))
        self.assertEqual((r["continuation"]["decision"], r["continuation"]["class"]),
                         ("CONTINUE", "NOT_STARTED_NO_LIVE_CHILD_NOT_REFRESHED_WITH_DATED_PRIOR"))

    def test_budget_must_be_positive(self):
        for bad in (0, -1, None, "5"):
            with self.assertRaises(ValueError):
                W.run_bounded(self.argv("fail", grandchild=False), bad, self.bdir, lambda: NOW)


class Classification(unittest.TestCase):
    """classify() is pure; every row is a decision a reader can recompute from a receipt."""
    U = dict(name=PRIOR_NAME, state="UNCHANGED", mtime_unchanged=True)
    P = (PRIOR_NAME, "aa")
    N = (NEW_NAME, "bb")

    def decide(self, outcome, child, reaped, records, before, after, no_live_child=None):
        c = W.classify(outcome, child, reaped, records, before, after, no_live_child=no_live_child)
        return c["decision"], c["class"]

    def test_refreshed_and_basis_are_never_a_success_claim_without_new_output(self):
        U, P, N = self.U, self.P, self.N
        newc = dict(name=NEW_NAME, state="NEW_COMPLETE")
        c = W.classify("CHILD_EXITED", 0, True, [U, newc], P, P)
        self.assertEqual((c["refreshed"], c["calibration_basis"]), (True, "NEW_COMPLETE_FILE_WRITTEN"))
        for args, basis in [(("CHILD_EXITED", 0, True, [U], P, P), "CARRIED_FORWARD_PRIOR_NOT_REFRESHED"),
                            (("CHILD_EXITED", 3, True, [U], P, P), "CARRIED_FORWARD_PRIOR_NOT_REFRESHED"),
                            (("BUDGET_REACHED", None, True, [U], P, P), "CARRIED_FORWARD_PRIOR_NOT_REFRESHED"),
                            (("BUDGET_REACHED", None, True, [], None, None), "DEGRADED_NO_DATED_PRIOR_NOT_CALIBRATED"),
                            (("CHILD_EXITED", 0, True, [], None, None), "DEGRADED_NO_DATED_PRIOR_NOT_CALIBRATED")]:
            with self.subTest(args=args[:3], basis=basis):
                c = W.classify(*args)
                self.assertEqual((c["decision"], c["refreshed"], c["calibration_basis"]), ("CONTINUE", False, basis))
        # a HALT never carries refreshed=True, even when a new complete file exists
        c = W.classify("CHILD_EXITED", 0, False, [U, newc], P, P)
        self.assertEqual((c["decision"], c["refreshed"]), ("HALT", False))

    def test_table(self):
        U, P, N = self.U, self.P, self.N
        newc = dict(name=NEW_NAME, state="NEW_COMPLETE")
        rows = [
            (("BUDGET_REACHED", None, True, [U], P, P), ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_WITH_DATED_PRIOR")),
            (("BUDGET_REACHED", None, True, [], None, None), ("CONTINUE", "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_NO_DATED_PRIOR")),
            (("BUDGET_REACHED", None, False, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
            (("BUDGET_REACHED", None, None, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
            (("BUDGET_REACHED", None, True, [U, newc], P, N), ("HALT", "EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION")),
            (("CHILD_EXITED", 0, True, [U, newc], P, N), ("CONTINUE", "COMPLETED_REFRESHED_WITH_DATED_PRIOR")),
            (("CHILD_EXITED", 0, True, [U], P, N), ("HALT", "EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION")),
            (("CHILD_EXITED", 3, True, [U, newc], P, N), ("HALT", "EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION")),
            (("CHILD_EXITED", 3, True, [U], P, P), ("CONTINUE", "CHILD_FAILED_IN_TIME_NOT_REFRESHED_WITH_DATED_PRIOR")),
            (("CHILD_EXITED", 0, False, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
            (("CHILD_EXITED", 0, True, [dict(name=PRIOR_NAME, state="PRIOR_FILE_CHANGED")], P, P), ("HALT", "PREEXISTING_FILE_CHANGED_OR_MISSING")),
            (("CHILD_EXITED", 0, True, [dict(name=PRIOR_NAME, state="PRIOR_FILE_MISSING")], P, None), ("HALT", "PREEXISTING_FILE_CHANGED_OR_MISSING")),
            (("CHILD_EXITED", 0, True, [dict(U, mtime_unchanged=False)], P, P), ("HALT", "PREEXISTING_FILE_MTIME_CHANGED")),
            (("NOT_STARTED", None, None, [U], P, P, True), ("CONTINUE", "NOT_STARTED_NO_LIVE_CHILD_NOT_REFRESHED_WITH_DATED_PRIOR")),
            (("NOT_STARTED", None, None, [U], P, P, False), ("HALT", "TREE_NOT_CONFIRMED_GONE")),      # a child may be alive
            (("NOT_STARTED", None, None, [U], P, P, None), ("HALT", "TREE_NOT_CONFIRMED_GONE")),       # not stated is not confirmed
            (("NOT_STARTED", None, None, [dict(U, mtime_unchanged=False)], P, P, True), ("HALT", "PREEXISTING_FILE_MTIME_CHANGED")),
            # r3 (codex c2562ad2f): a started child needs reaped is True; None used to pass for CHILD_EXITED
            (("CHILD_EXITED", 0, None, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
            (("CHILD_EXITED", 3, None, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
            # r3: exit 0 with no new complete file is NOT a completed recalibration
            (("CHILD_EXITED", 0, True, [U], P, P), ("CONTINUE", "NOT_REFRESHED_CHILD_EXIT_0_NO_NEW_COMPLETE_FILE_WITH_DATED_PRIOR")),
            (("CHILD_EXITED", 0, True, [], None, None), ("CONTINUE", "NOT_REFRESHED_CHILD_EXIT_0_NO_NEW_COMPLETE_FILE_NO_DATED_PRIOR")),
            (("CHILD_EXITED", 0, True, [U, newc], P, P), ("CONTINUE", "COMPLETED_REFRESHED_WITH_DATED_PRIOR")),
            (("SOMETHING_NEW", 0, True, [U], P, P), ("HALT", "TREE_NOT_CONFIRMED_GONE")),
        ]
        for args, want in rows:
            with self.subTest(args=args[:3], after=args[5], no_live_child=args[6:]):
                self.assertEqual(self.decide(*args), want)


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
HARNESS = r"""$ErrorActionPreference = "Stop"
$ThdNeedsRecal = $true
$ThdRecalBudgetSeconds = __BUDGET__
$ExpectDate = "__SCORED_DAY__"
function python {
    $own = @(); $i = 0
    while ($i -lt $args.Count -and $args[$i] -ne "--") { $own += $args[$i]; $i++ }
    if ("__KIND__" -eq "real") {
        # the script's own arguments to the real wrapper; only the baseline directory, the clock and the child are stood in
        $own = $own[2..($own.Count - 1)]
        & "__PY__" -B "__WRAPPER__" @own --baseline-dir "__BDIR__" --now-utc 2026-12-20T12:20:00Z -- "__PY__" "__STANDIN__" "__MODE__" "__BDIR__" "__NAME__" "__PIDFILE__" "__GRAND__" "__PAYLOAD__"
        return
    }
    $receipt = $null; $token = $null
    for ($j = 0; $j -lt $own.Count; $j++) {
        if ($own[$j] -eq "--receipt") { $receipt = $own[$j + 1] }
        if ($own[$j] -eq "--run-token") { $token = $own[$j + 1] }
    }
    if (Test-Path -LiteralPath "__TEMPLATE__") {
        $text = [System.IO.File]::ReadAllText("__TEMPLATE__")
        [System.IO.File]::WriteAllText($receipt, $text.Replace("@@TOKEN@@", $token))
    }
    $global:LASTEXITCODE = __SYNTH_EXIT__
}
__BLOCK__
[System.IO.File]::WriteAllText("__SENTINEL__", "SCORING_REACHED")
exit 0
"""


@unittest.skipUnless(WINDOWS and POWERSHELL, "needs Windows PowerShell; the host is Windows")
class CallerGate(Base):
    """The daily script's own [2b] text, executed unedited, followed by a scoring sentinel (codex a89d024c9).

    The text between THD-RECAL-STEP-BEGIN and THD-RECAL-STEP-END is cut from run_and_publish.ps1 and run with a
    stand-in `python`. In the "real" cases the stand-in passes the script's own arguments to the real wrapper (with
    a temporary baseline directory and a stand-in recalibration); in the "synthetic" cases it writes a prepared
    receipt, or none, and sets the exit code -- for outcomes that cannot be produced on demand, and for receipts
    that lie. Exit 20 and no sentinel = halted before scoring."""

    def setUp(self):
        super().setUp()
        text = (HERE.parent.parent / "run_and_publish.ps1").read_text(encoding="utf-8")
        a, b = text.index("# THD-RECAL-STEP-BEGIN"), text.index("# THD-RECAL-STEP-END")
        self.block = text[a:b]
        self.assertIn("exit 20", self.block)
        self.sentinel = self.tmp / "SCORING_REACHED.txt"
        self.payload = self.tmp / "payload.json"
        self.payload.write_text(json.dumps(NEW, indent=2), encoding="utf-8")

    def harness(self, kind, mode="", scored_day="2026-12-18", grandchild=True, payload=None, template=None,
                synth_exit=0, budget=4):
        tpl = self.tmp / "template.json"
        if template is not None:
            tpl.write_text(template, encoding="utf-8")
        elif tpl.exists():
            tpl.unlink()
        sub = {"__BUDGET__": str(budget), "__SCORED_DAY__": scored_day, "__KIND__": kind, "__PY__": sys.executable,
               "__WRAPPER__": str(HERE / "thd_recal_bounded_cayley_20261220.py"), "__BDIR__": str(self.bdir),
               "__STANDIN__": str(self.standin), "__MODE__": mode, "__NAME__": NEW_NAME,
               "__PIDFILE__": str(self.pidfile), "__GRAND__": "1" if grandchild else "0",
               "__PAYLOAD__": ("@" + str(self.payload)) if payload is None else payload,
               "__TEMPLATE__": str(tpl), "__SYNTH_EXIT__": str(synth_exit), "__SENTINEL__": str(self.sentinel),
               "__BLOCK__": self.block}
        body = HARNESS
        for k, v in sub.items():
            body = body.replace(k, v)
        path = self.tmp / "harness.ps1"
        path.write_text(body, encoding="utf-8-sig")
        if self.sentinel.exists():
            self.sentinel.unlink()
        out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(path)],
                             capture_output=True, text=True)
        if self.pidfile.exists():
            self.pids = json.loads(self.pidfile.read_text())
            self._started.extend(self.pids.values())
        return out.returncode, self.sentinel.exists(), out.stdout + out.stderr

    def assert_halted(self, got, needle):
        rc, reached, text = got
        self.assertEqual((rc, reached), (20, False), text)
        self.assertIn("HALTING before scoring and publication", text)
        self.assertIn(needle, text)

    def assert_reached(self, got, needle):
        rc, reached, text = got
        self.assertEqual((rc, reached), (0, True), text)
        self.assertIn(needle, text)

    # ---- real wrapper under the script's own arguments ----
    def test_124_with_cleanup_and_unchanged_prior_reaches_scoring(self):
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        got = self.harness("real", "hang_truncated")
        self.assert_reached(got, "exit 124, BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_WITH_DATED_PRIOR")
        self.assert_tree_gone()
        self.assertEqual((_sha(prior), prior.stat().st_mtime_ns), (sha, mtime_ns))
        self.assertEqual(self.selectable(), [PRIOR_NAME])

    def test_126_changed_prior_never_reaches_scoring(self):
        self.put_prior()
        self.assert_halted(self.harness("real", "change_prior", grandchild=False, payload=PRIOR_NAME), "exit 126")

    def test_126_changed_mtime_never_reaches_scoring(self):
        self.put_prior()
        self.assert_halted(self.harness("real", "touch_prior", grandchild=False, payload=PRIOR_NAME), "exit 126")

    def test_124_with_a_changed_baseline_in_force_never_reaches_scoring(self):
        self.put_prior()
        got = self.harness("real", "hang_after_complete", scored_day="2026-12-20")
        self.assert_halted(got, "RECEIPT_SAYS_HALT:EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION")
        self.assertIn("exit 124", got[2])

    def test_exit_0_without_new_output_reaches_scoring_but_is_reported_not_refreshed(self):
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        got = self.harness("real", "ok_nothing", grandchild=False)
        self.assert_reached(got, "NOT REFRESHED (exit 0, NOT_REFRESHED_CHILD_EXIT_0_NO_NEW_COMPLETE_FILE_WITH_DATED_PRIOR, basis CARRIED_FORWARD_PRIOR_NOT_REFRESHED)")
        self.assertNotIn("completed and REFRESHED", got[2])
        self.assertEqual((_sha(prior), prior.stat().st_mtime_ns, self.selectable()), (sha, mtime_ns, [PRIOR_NAME]))

    def test_an_exit_0_receipt_that_does_not_say_refreshed_is_never_printed_as_a_success(self):
        for name, cont in [("no refreshed field", {"decision": "CONTINUE", "class": "X"}), ("refreshed false", {"decision": "CONTINUE", "class": "X", "refreshed": False}),
                           ("refreshed as text", {"decision": "CONTINUE", "class": "X", "refreshed": "true"})]:
            with self.subTest(name):
                t = json.dumps({"schema": "geospec.thd-recal-bounded.v3", "run_token": "@@TOKEN@@", "exit_status": 0, "continuation": cont})
                got = self.harness("synthetic", template=t, synth_exit=0)
                self.assert_reached(got, "NOT REFRESHED (exit 0, X")
                self.assertNotIn("completed and REFRESHED", got[2])
        t = json.dumps({"schema": "geospec.thd-recal-bounded.v3", "run_token": "@@TOKEN@@", "exit_status": 0,
                        "continuation": {"decision": "CONTINUE", "class": "X", "refreshed": True}})
        self.assert_reached(self.harness("synthetic", template=t, synth_exit=0), "completed and REFRESHED (X)")     # positive control
        t = json.dumps({"schema": "geospec.thd-recal-bounded.v3", "run_token": "@@TOKEN@@", "exit_status": 124,
                        "continuation": {"decision": "CONTINUE", "class": "X", "refreshed": True}})
        got = self.harness("synthetic", template=t, synth_exit=124)                                                  # refreshed but nonzero exit
        self.assert_reached(got, "NOT REFRESHED (exit 124, X")
        self.assertNotIn("completed and REFRESHED", got[2])

    def test_a_v2_receipt_is_refused(self):
        t = self.GOOD.replace("geospec.thd-recal-bounded.v3", "geospec.thd-recal-bounded.v2")
        self.assert_halted(self.harness("synthetic", template=t, synth_exit=124), "RECEIPT_SCHEMA_UNKNOWN")

    def test_completed_and_failed_in_time_reach_scoring(self):
        self.put_prior()
        self.assert_reached(self.harness("real", "fail", grandchild=False), "exit 3, CHILD_FAILED_IN_TIME_NOT_REFRESHED_WITH_DATED_PRIOR")
        self.assert_reached(self.harness("real", "ok_complete", grandchild=False), "completed and REFRESHED (COMPLETED_REFRESHED_WITH_DATED_PRIOR)")

    # ---- prepared receipts ----
    GOOD = json.dumps({"schema": "geospec.thd-recal-bounded.v3", "run_token": "@@TOKEN@@", "exit_status": 124,
                       "continuation": {"decision": "CONTINUE", "class": "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_WITH_DATED_PRIOR"}})

    def variant(self, **change):
        d = json.loads(self.GOOD)
        for k, v in change.items():
            if k == "decision":
                d["continuation"]["decision"] = v
            elif v is None:
                d.pop(k)
            else:
                d[k] = v
        return json.dumps(d)

    def test_prepared_receipt_can_pass(self):
        # without this the halts below could all be the harness failing for some other reason
        self.assert_reached(self.harness("synthetic", template=self.GOOD, synth_exit=124), "exit 124")

    def test_125_never_reaches_scoring_even_if_the_receipt_says_continue(self):
        honest = self.variant(exit_status=125, decision="HALT")
        lying = self.variant(exit_status=125)
        self.assert_halted(self.harness("synthetic", template=honest, synth_exit=125), "exit 125")
        self.assert_halted(self.harness("synthetic", template=lying, synth_exit=125), "EXIT_125_IS_NEVER_SAFE")

    def test_126_never_reaches_scoring_even_if_the_receipt_says_continue(self):
        self.assert_halted(self.harness("synthetic", template=self.variant(exit_status=126), synth_exit=126), "EXIT_126_IS_NEVER_SAFE")

    def test_missing_or_invalid_receipt_never_implies_success(self):
        cases = [
            ("no receipt, exit 0", None, 0, "NO_RECEIPT"),
            ("no receipt, exit 124", None, 124, "NO_RECEIPT"),
            ("not JSON", "{ this is not json", 0, "RECEIPT_UNREADABLE"),
            ("empty file", "", 0, "RECEIPT_"),
            ("another run's token", self.GOOD.replace("@@TOKEN@@", "0" * 32), 124, "RECEIPT_TOKEN_MISMATCH"),
            ("no token", self.variant(run_token=None), 124, "RECEIPT_TOKEN_MISMATCH"),
            ("exit status differs", self.variant(exit_status=0), 124, "RECEIPT_EXIT_STATUS_MISMATCH"),
            ("says 0, script saw 0, but no decision", json.dumps({"schema": "geospec.thd-recal-bounded.v3", "run_token": "@@TOKEN@@", "exit_status": 0}), 0, "RECEIPT_SAYS_HALT"),
            ("old schema", self.variant(schema="geospec.thd-recal-bounded.v1"), 124, "RECEIPT_SCHEMA_UNKNOWN"),
            ("decision in the wrong case", self.variant(decision="continue"), 124, "RECEIPT_SAYS_HALT"),
            ("decision HALT", self.variant(decision="HALT"), 124, "RECEIPT_SAYS_HALT"),
            ("a JSON list", "[]", 0, "RECEIPT_"),
        ]
        for label, template, code, needle in cases:
            with self.subTest(label):
                self.assert_halted(self.harness("synthetic", template=template, synth_exit=code), needle)


class Controls(Base):
    """Checks that the assertions above can fail."""

    @unittest.skipUnless(WINDOWS, "the host is Windows; this control is about Windows process trees")
    def test_plain_timeout_does_not_reap_the_tree(self):
        # The same stand-in under an ordinary subprocess timeout: the direct child is killed, the grandchild is not.
        # If this ever stops being true the tree assertion above no longer distinguishes the wrapper from a plain
        # timeout, and this test says so.
        proc = subprocess.Popen(self.argv("hang_nothing"))
        try:
            proc.wait(timeout=BUDGET)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        pids = json.loads(self.pidfile.read_text())
        self._started.extend(pids.values())
        self.assertFalse(_alive(pids["child"]))
        self.assertTrue(_alive(pids["grandchild"]), "a plain kill reaped the grandchild; the tree test proves less")

    def test_completeness_rejects_what_the_loader_would_still_half_accept(self):
        # a JSON-valid file with a station but no attempts record is what a hand-made or foreign file looks like
        p = self.bdir / NEW_NAME
        body = {k: v for k, v in NEW.items() if k != "_recal_attempts"}
        p.write_text(json.dumps(body), encoding="utf-8")
        self.assertEqual(W.completeness(p), (False, "NO_RECAL_ATTEMPTS_RECORD"))
        self.assertTrue(SB._file_baselines(p))                       # the loader alone would have read it
        p.write_text(json.dumps(dict(body, _recal_attempts=[{"station": "IU.TUC", "disposition": "PRIOR_RECORD_PRESERVED"}])),
                     encoding="utf-8")
        self.assertEqual(W.completeness(p), (False, "NO_RECALIBRATED_STATION"))
        p.write_text(json.dumps(NEW), encoding="utf-8")
        self.assertEqual(W.completeness(p), (True, "COMPLETE"))

    def test_report_skips_a_newer_file_that_is_not_a_complete_recalibration(self):
        # present BEFORE the run, so the wrapper does not rename it; the report must still not call it the baseline
        self.put_prior()
        foreign = {k: v for k, v in NEW.items() if k != "_recal_attempts"}
        (self.bdir / NEW_NAME).write_text(json.dumps(foreign), encoding="utf-8")
        rep = W.prior_report(self.bdir, NOW, "2026-12-21")
        self.assertEqual(rep["newest_complete_file"]["name"], PRIOR_NAME)
        # the selector's own rule is reported as it is, not as the wrapper would like it: it reads the newer file
        self.assertEqual(rep["in_force_for_scored_day"]["name"], NEW_NAME)
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-21", bdir=self.bdir).source_file, NEW_NAME)

    def test_rejected_and_partial_names_are_outside_the_loader_glob(self):
        for name in (NEW_NAME + W.PARTIAL_MARK + "123", NEW_NAME + W.REJECT_MARK + "20261220T130000Z"):
            (self.bdir / name).write_text(json.dumps(NEW), encoding="utf-8")    # complete content, unselectable name
        self.assertEqual(self.selectable(), [])
        self.assertIsNone(SB._load_newest_baseline_file(self.bdir))
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-25", bdir=self.bdir), SB._BUILTIN_BASELINES.get("IU.TUC"))


class WriterIsAtomic(unittest.TestCase):
    """run_thd_recal.run_recal with the calibrator replaced: the file appears complete or not at all."""

    def setUp(self):
        import types
        self.tmp = Path(tempfile.mkdtemp(prefix="thdbound-w-"))
        fake = types.ModuleType("calibrate_thd_baselines")
        fake.calibrate_station = lambda **kw: dict(mean_thd=0.402, std_thd=0.06, n_samples=91,
                                                   calibration_period="2026-08-22 to 2026-11-20")
        self._patches = [mock.patch.dict(sys.modules, {"calibrate_thd_baselines": fake})]
        import run_thd_recal as R
        self.R = R
        self._patches.append(mock.patch.object(R, "BASELINE_DIR", self.tmp))
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_success_leaves_one_complete_file_and_no_partial(self):
        path = self.R.run_recal(["IU.TUC"], end_date=datetime(2026, 12, 20))
        self.assertEqual(path.name, NEW_NAME)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), [NEW_NAME])
        self.assertEqual(W.completeness(path), (True, "COMPLETE"))

    def test_interrupted_write_leaves_nothing_selectable(self):
        prior = self.tmp / PRIOR_NAME
        prior.write_text(json.dumps(PRIOR), encoding="utf-8")
        sha = _sha(prior)
        real_dump = json.dump

        def half_then_die(obj, fh, **kw):
            import io
            buf = io.StringIO()
            real_dump(obj, buf, **kw)
            fh.write(buf.getvalue()[: len(buf.getvalue()) // 2])
            fh.flush()
            raise KeyboardInterrupt("stand-in for a kill in the middle of the write")

        with mock.patch.object(self.R.json, "dump", half_then_die):
            with self.assertRaises(KeyboardInterrupt):
                self.R.run_recal(["IU.TUC"], end_date=datetime(2026, 12, 20))
        self.assertEqual(sorted(p.name for p in self.tmp.glob(W.GLOB)), [PRIOR_NAME])
        self.assertEqual(len(W.leftovers(self.tmp)), 1)
        self.assertEqual(_sha(prior), sha)
        self.assertEqual(SB.baseline_as_of("TUC", "IU", "2026-12-20", bdir=self.tmp).mean_thd, 0.371)


class RecalCliStatus(unittest.TestCase):
    """codex c2562ad2f item 2, at the child: the REAL `run_thd_recal` entry. Only the per-station calibration is stood in
    (it returns no baseline, as a provider outage does) and the baseline directory is a temporary one, so nothing is
    fetched, no scientific package is needed, and no real baseline is touched. A forced run that writes nothing must
    not exit 0; a dry run and a cadence skip still do."""

    STUB = ("import types\n"
            "fake = types.ModuleType('calibrate_thd_baselines')\n"
            "fake.calibrate_station = lambda **kw: dict(mean_thd=None, error='offline-empty')\n"
            "sys.modules[fake.__name__] = fake\n")

    def cli(self, argv, extra=""):
        tmp = tempfile.mkdtemp(prefix="thdcli-")
        self.addCleanup(shutil.rmtree, tmp, True)
        code = ("import sys\n" + self.STUB + "sys.path.insert(0, %r)\nimport run_thd_recal as R\nfrom pathlib import Path\n"
                "R.BASELINE_DIR = Path(%r)\n%s\nsys.argv = ['run_thd_recal'] + %r\nrc = R.main()\nsys.exit(0 if rc is None else rc)\n"
                % (str(HERE), tmp, extra, argv))
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=str(HERE.parent), timeout=120)
        return out, sorted(os.listdir(tmp))

    def test_forced_run_with_no_station_calibrated_exits_not_refreshed(self):
        out, files = self.cli(["--force", "--stations", "IU.TUC"])
        self.assertEqual(out.returncode, 3, out.stderr[-600:])
        self.assertIn("NOT writing", out.stderr)
        self.assertIn("NOT REFRESHED", out.stderr)
        self.assertEqual(files, [])

    def test_dry_run_and_cadence_skip_still_exit_zero(self):
        out, files = self.cli(["--force", "--dry-run", "--stations", "IU.TUC"])
        self.assertEqual((out.returncode, files), (0, []), out.stderr[-600:])
        out, files = self.cli(["--if-due", "--stations", "IU.TUC"], "R._newest_baseline_age_days = lambda: 1")
        self.assertEqual((out.returncode, files), (0, []), out.stderr[-600:])
        self.assertIn("skipped", out.stderr)

    def test_entry_point_passes_the_status_to_the_process(self):
        text = (HERE / "run_thd_recal.py").read_text(encoding="utf-8")
        self.assertIn("sys.exit(main())", text)
        self.assertNotIn("\n    main()\n", text)


class DailyScriptCallsTheBoundedStep(unittest.TestCase):
    """Static checks on run_and_publish.ps1. The script is NOT executed here."""

    def setUp(self):
        self.path = HERE.parent.parent / "run_and_publish.ps1"
        self.text = self.path.read_text(encoding="utf-8")

    def test_no_unbounded_thd_recalibration_call_remains(self):
        lines = [ln.strip() for ln in self.text.splitlines() if "src.run_thd_recal" in ln and not ln.strip().startswith("#")]
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('"--", "python", "-m", "src.run_thd_recal", "--force"', lines[0])
        self.assertNotIn("python -m src.run_thd_recal", self.text.replace("# ", ""))
        self.assertIn('"src.thd_recal_bounded_cayley_20261220", "--budget-seconds", "$ThdRecalBudgetSeconds", "--run-token", $ThdToken, "--receipt", $ThdReceiptPath', self.text)
        self.assertIn("[int]$ThdRecalBudgetSeconds", self.text)

    def test_script_still_parses(self):
        exe = shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            self.skipTest("no PowerShell on this machine")
        cmd = ("$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('%s',[ref]$t,[ref]$e);"
               "if($e.Count){$e|%%{$_.Message};exit 1}else{'PARSE_OK'}" % str(self.path).replace("'", "''"))
        out = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True)
        self.assertEqual((out.returncode, out.stdout.strip()), (0, "PARSE_OK"), out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
