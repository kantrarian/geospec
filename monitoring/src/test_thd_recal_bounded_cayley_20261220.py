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
text = payload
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
elif mode == "change_prior":
    with open(os.path.join(bdir, payload), "ab") as fh:
        fh.write(b" ")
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


class OrdinaryEndings(Base):
    def test_completed_in_time(self):
        self.put_prior()
        status, r = self.run_bounded("ok_complete", grandchild=False)
        self.assertEqual((status, r["outcome"], r["child_exit_status"]), (0, "CHILD_EXITED", 0))
        self.assertLess(self.elapsed, BUDGET)
        self.assertEqual(r["new_complete_files"], [NEW_NAME])
        self.assertEqual(r["leftovers_after"], [])

    def test_failed_in_time_passes_its_status_through(self):
        prior = self.put_prior()
        sha = _sha(prior)
        status, r = self.run_bounded("fail", grandchild=False)
        self.assertEqual((status, r["outcome"]), (3, "CHILD_EXITED"))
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
        rec = [x for x in r["baseline_files"] if x["name"] == PRIOR_NAME][0]
        self.assertEqual((rec["state"], rec["sha256_before"]), ("PRIOR_FILE_CHANGED", sha))
        self.assertEqual(_sha(prior), rec["sha256_after"])           # the wrapper did not touch it
        self.assertEqual(self.selectable(), [PRIOR_NAME])

    def test_kill_group_unavailable_starts_nothing_and_changes_nothing(self):
        # e.g. the host refuses a nested job: the recalibration must not run unbounded as a fallback
        prior = self.put_prior()
        sha, mtime_ns = _sha(prior), prior.stat().st_mtime_ns
        with mock.patch.object(W, "_group", side_effect=OSError("AssignProcessToJobObject failed: 5")):
            with self.assertRaises(OSError):
                W.run_bounded(self.argv("ok_complete", grandchild=False), BUDGET, self.bdir, lambda: NOW)
        self.assertFalse(self.pidfile.exists())                      # the child was never started
        self.assertEqual(self.selectable(), [PRIOR_NAME])
        self.assertEqual((_sha(prior), prior.stat().st_mtime_ns), (sha, mtime_ns))
        # and through the command line that is an ordinary nonzero exit, which the daily script treats as "continue"
        out = subprocess.run([sys.executable, "-c",
                              "import sys; sys.path.insert(0, %r); import thd_recal_bounded_cayley_20261220 as W\n"
                              "def boom(): raise OSError('no job')\n"
                              "W._group = boom\n"
                              "raise SystemExit(W.main(['--budget-seconds', '2', '--baseline-dir', %r, '--', sys.executable, '-c', 'pass']))"
                              % (str(HERE), str(self.bdir))], capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertEqual(self.selectable(), [PRIOR_NAME])

    def test_budget_must_be_positive(self):
        for bad in (0, -1, None, "5"):
            with self.assertRaises(ValueError):
                W.run_bounded(self.argv("fail", grandchild=False), bad, self.bdir, lambda: NOW)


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
        self.assertIn('"src.thd_recal_bounded_cayley_20261220", "--budget-seconds", "$ThdRecalBudgetSeconds"', self.text)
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
