#!/usr/bin/env python
"""thd_recal_bounded_cayley_20261220.py -- run the THD recalibration under a time budget (cayley 2026-12-20).

Why (agent-framework a71f60c11, codex 8dc76c2e9): the daily run's step [2b] started `run_thd_recal --force` with no
bound. On 2026-12-20 a slow provider held it for the whole launcher window and scored day 2026-12-18 was not
published. The script comment says a recalibration failure must never stop the daily publish; a recalibration that
never returns is not a failure the script can see. This wrapper turns "still running at the budget" into an
ordinary nonzero exit, and makes sure nothing the child left behind can be taken for a baseline.

What it does, in order:
  1. Records the dated baseline files that exist (name, size, sha256, mtime).
  2. Starts the child in its own kill group (a Windows job object; a process group elsewhere) and waits at most
     --budget-seconds on a monotonic clock.
  3. On the budget: terminates the WHOLE child tree and confirms nothing in the group is left.
  4. Compares the baseline directory with step 1. A new selectable file (`thd_baselines_<YYYYMMDD>.json`) is kept
     only if it is complete as the loader reads it; an incomplete one is RENAMED aside (never deleted) to a name the
     loader's glob cannot match. A file that existed at step 1 must be byte-identical; if not, that is reported and
     nothing is touched.
  5. Reports the newest complete dated file and its actual age three ways (by name, by modification time, by
     calibration window end), and, when --scored-day is given, the file the scored-day selector would use.

It never writes a baseline, never edits one, never deletes anything, and never changes a modification time.

Exit status: the child's own status when it ended in time (0 = done); 123 the kill group could not be set up and
the child never ran; 124 the budget was reached and the tree was reaped; 125 the tree could NOT be confirmed
reaped; 126 a file that existed before the run changed (bytes, modification time, or presence).

The exit status alone never tells the caller to go on (codex a89d024c9). The receipt carries `continuation`:
decision CONTINUE or HALT, a class, and the checks behind it. CONTINUE requires ALL of: the tree confirmed gone (or
never started); every pre-existing dated file byte-identical with the same modification time; and the baseline in
force for the scored day (the newest complete file when no scored day is given) the same before and after -- except
that a recalibration that ENDED WITH STATUS 0 may bring in its own new complete file. 125 and 126 are always HALT.
The caller must also match `run_token` and `exit_status` against what it passed and saw; a missing, unreadable,
stale or mismatched receipt is a halt.

usage: python -m src.thd_recal_bounded_cayley_20261220 --budget-seconds N [--scored-day YYYY-MM-DD]
           [--receipt PATH] [--run-token TEXT] [--baseline-dir DIR] [--now-utc YYYY-MM-DDTHH:MM:SSZ]
           -- <child argv...>
  --baseline-dir and --now-utc exist for tests; production passes neither.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "geospec.thd-recal-bounded.v3"
GLOB = "thd_baselines_*.json"
PARTIAL_MARK = ".partial-"       # run_thd_recal writes `<final name>.partial-<pid>` and renames it when complete
REJECT_MARK = ".rejected-"       # this wrapper's own rename of an incomplete selectable file
EXIT_NOT_STARTED, EXIT_TIMEOUT, EXIT_NOT_REAPED, EXIT_PRIOR_CHANGED = 123, 124, 125, 126
REAP_WAIT_SECONDS = 20.0


# ----------------------------------------------------------------------------------------------------------------
# kill group
# ----------------------------------------------------------------------------------------------------------------
class NotStarted(OSError):
    """The child did not start running. `no_live_child` is True only when that is confirmed."""

    def __init__(self, message, no_live_child):
        super().__init__(message)
        self.no_live_child = bool(no_live_child)


class _WindowsJob:
    """A job object holding the child and everything it starts. The child is created suspended, assigned, then
    resumed, so no descendant can be created outside the job."""
    method = "WINDOWS_JOB_OBJECT"

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k = k
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.AssignProcessToJobObject.restype = wintypes.BOOL
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.TerminateJobObject.restype = wintypes.BOOL
        k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
                                                wintypes.LPDWORD]
        k.QueryInformationJobObject.restype = wintypes.BOOL
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k.SetInformationJobObject.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k.OpenThread.restype = wintypes.HANDLE
        k.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.ResumeThread.argtypes = [wintypes.HANDLE]
        k.ResumeThread.restype = wintypes.DWORD
        self.job = k.CreateJobObjectW(None, None)
        if not self.job:
            raise OSError("CreateJobObjectW failed: %d" % ctypes.get_last_error())

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                          "OtherOperationCount", "ReadTransferCount",
                                                          "WriteTransferCount", "OtherTransferCount")]

        class EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("SetInformationJobObject failed: %d" % ctypes.get_last_error())

    def start(self, argv, cwd):
        """Start the child inside the job. Every failure raises NotStarted with `no_live_child` saying whether the
        absence of a live child was CONFIRMED (never created, or killed and waited for while still suspended)."""
        ctypes = self.ct
        try:
            proc = subprocess.Popen(argv, cwd=cwd, creationflags=0x00000004)   # CREATE_SUSPENDED
        except OSError as exc:
            raise NotStarted("Popen failed: %s" % exc, no_live_child=True) from None
        try:
            if not self.k.AssignProcessToJobObject(self.job, int(proc._handle)):
                raise OSError("AssignProcessToJobObject failed: %d" % ctypes.get_last_error())
            self._resume(proc.pid)
        except OSError as exc:
            gone = False
            try:
                proc.kill()
                proc.wait(timeout=10)
                gone = proc.returncode is not None
            except Exception:   # noqa: BLE001 -- not confirmed gone is the answer
                gone = False
            raise NotStarted(str(exc), no_live_child=gone) from None
        return proc

    def _resume(self, pid):
        ctypes, wintypes = self.ct, self.wt

        class THREADENTRY32(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD),
                        ("th32OwnerProcessID", wintypes.DWORD), ("tpBasePri", wintypes.LONG),
                        ("tpDeltaPri", wintypes.LONG), ("dwFlags", wintypes.DWORD)]

        self.k.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        self.k.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        snap = self.k.CreateToolhelp32Snapshot(0x00000004, 0)   # TH32CS_SNAPTHREAD
        if not snap or snap == wintypes.HANDLE(-1).value:
            raise OSError("CreateToolhelp32Snapshot failed: %d" % ctypes.get_last_error())
        resumed = 0
        try:
            entry = THREADENTRY32()
            entry.dwSize = ctypes.sizeof(THREADENTRY32)
            more = self.k.Thread32First(snap, ctypes.byref(entry))
            while more:
                if entry.th32OwnerProcessID == pid:
                    handle = self.k.OpenThread(0x0002, False, entry.th32ThreadID)   # THREAD_SUSPEND_RESUME
                    if handle:
                        self.k.ResumeThread(handle)
                        self.k.CloseHandle(handle)
                        resumed += 1
                more = self.k.Thread32Next(snap, ctypes.byref(entry))
        finally:
            self.k.CloseHandle(snap)
        if not resumed:
            raise OSError("no thread of the suspended child could be resumed")

    def counts(self):
        ctypes, wintypes = self.ct, self.wt

        class ACCT(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong),
                        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                        ("ThisPeriodTotalKernelTime", ctypes.c_longlong), ("TotalPageFaultCount", wintypes.DWORD),
                        ("TotalProcesses", wintypes.DWORD), ("ActiveProcesses", wintypes.DWORD),
                        ("TotalTerminatedProcesses", wintypes.DWORD)]

        acct = ACCT()
        if not self.k.QueryInformationJobObject(self.job, 1, ctypes.byref(acct), ctypes.sizeof(acct), None):
            raise OSError("QueryInformationJobObject failed: %d" % ctypes.get_last_error())
        return int(acct.ActiveProcesses), int(acct.TotalProcesses)

    def terminate(self):
        self.k.TerminateJobObject(self.job, 1)

    def close(self):
        if self.job:
            self.k.CloseHandle(self.job)   # KILL_ON_JOB_CLOSE: a second line of defence
            self.job = None


class _PosixGroup:
    """A new session; the whole process group is signalled. Not exercised by the Windows host or by the tests run
    on it (the tests skip their tree assertions off Windows)."""
    method = "POSIX_PROCESS_GROUP"

    def __init__(self):
        self.pgid = None

    def start(self, argv, cwd):
        try:
            proc = subprocess.Popen(argv, cwd=cwd, start_new_session=True)
        except OSError as exc:
            raise NotStarted("Popen failed: %s" % exc, no_live_child=True) from None
        self.pgid = proc.pid
        return proc

    def counts(self):
        try:
            os.killpg(self.pgid, 0)
            return 1, None
        except (ProcessLookupError, PermissionError, TypeError):
            return 0, None

    def terminate(self):
        import signal
        try:
            os.killpg(self.pgid, signal.SIGKILL)
        except (ProcessLookupError, TypeError):
            pass

    def close(self):
        pass


def _group():
    return _WindowsJob() if os.name == "nt" else _PosixGroup()


# ----------------------------------------------------------------------------------------------------------------
# baseline directory
# ----------------------------------------------------------------------------------------------------------------
def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def snapshot(bdir):
    """{name: {size, sha256, mtime_ns}} for every selectable dated file. mtime is recorded because the daily
    script's own staleness trigger reads it."""
    out = {}
    for p in sorted(Path(bdir).glob(GLOB), key=lambda q: q.name):
        st = p.stat()
        out[p.name] = dict(size=st.st_size, sha256=_sha256(p), mtime_ns=st.st_mtime_ns)
    return out


def leftovers(bdir):
    """Names in the directory that carry the partial or rejected mark. Reported, never selectable, never removed."""
    return sorted(p.name for p in Path(bdir).iterdir()
                  if p.is_file() and (PARTIAL_MARK in p.name or REJECT_MARK in p.name))


def completeness(path):
    """(complete?, reason). Complete means: the loader's own parser reads at least one station from it, and it
    carries the recalibration's `_recal_attempts` list with at least one RECALIBRATED station (run_recal writes
    that list last and refuses to write a file with none)."""
    import station_baselines as SB
    held = SB._file_baselines(path)
    if held is None:
        return False, "UNREADABLE_AS_JSON"
    if not held:
        return False, "NO_VALID_STATION_ENTRY"
    try:
        with open(path, "rb") as fh:
            data = json.loads(fh.read())
    except Exception:   # noqa: BLE001 -- already read once; a change between reads is itself incompleteness
        return False, "UNREADABLE_AS_JSON"
    attempts = data.get("_recal_attempts") if isinstance(data, dict) else None
    if not isinstance(attempts, list):
        return False, "NO_RECAL_ATTEMPTS_RECORD"
    if not any(isinstance(a, dict) and a.get("disposition") == "RECALIBRATED" for a in attempts):
        return False, "NO_RECALIBRATED_STATION"
    return True, "COMPLETE"


def _window_end(path):
    """The latest calibration window end among the file's stations ('YYYY-MM-DD'), or None. Read from the
    `calibration_period` text the calibrator wrote ('<start> to <end>'); never inferred from the file name."""
    import station_baselines as SB
    held = SB._file_baselines(path) or {}
    ends = []
    for b in held.values():
        text = b.calibration_period if isinstance(b.calibration_period, str) else ""
        tail = text.split(" to ")[-1].strip()[:10]
        try:
            ends.append(datetime.strptime(tail, "%Y-%m-%d").strftime("%Y-%m-%d"))
        except ValueError:
            continue
    return max(ends) if ends else None


def prior_report(bdir, now_utc, scored_day=None):
    """The newest COMPLETE dated file and its actual age, plus what the scored-day selector would use.

    Ages are whole and fractional days as of `now_utc`: by the date in the name, by modification time (what the
    daily script's trigger reads), and by calibration window end. Nothing here decides eligibility: `in_force_for_
    scored_day` is the loader's own rule (newest readable file named on or before the scored day)."""
    import station_baselines as SB
    files = sorted(Path(bdir).glob(GLOB), key=lambda q: q.name, reverse=True)
    newest = None
    for p in files:
        ok, _ = completeness(p)
        if ok:
            newest = p
            break
    report = dict(newest_complete_file=None, in_force_for_scored_day=None, scored_day=scored_day)
    if newest is not None:
        st = newest.stat()
        name_day = SB.calibration_date_from_name(newest.name)
        window_end = _window_end(newest)
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)

        def _age(day):
            if day is None:
                return None
            start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return round((now_utc - start).total_seconds() / 86400.0, 3)

        report["newest_complete_file"] = dict(
            name=newest.name, sha256=_sha256(newest), size=st.st_size, name_day=name_day,
            mtime_utc=mtime.strftime("%Y-%m-%dT%H:%M:%SZ"), window_end=window_end,
            age_days_by_name=_age(name_day),
            age_days_by_mtime=round((now_utc - mtime).total_seconds() / 86400.0, 3),
            age_days_by_window_end=_age(window_end))
    if scored_day is not None:
        day = SB._scored_day(scored_day)
        for p in files:
            file_day = SB.calibration_date_from_name(p.name)
            if file_day is None or file_day > day:
                continue
            if not SB._file_baselines(p):   # the selector's own skip: unreadable, or no valid entry
                continue
            report["in_force_for_scored_day"] = dict(name=p.name, sha256=_sha256(p), name_day=file_day,
                                                    window_end=_window_end(p))
            break
        if report["in_force_for_scored_day"] is None:
            report["in_force_for_scored_day"] = dict(name=None, note="NO_DATED_FILE_ON_OR_BEFORE_THE_SCORED_DAY: "
                                                     "the selector falls back to the built-in defaults")
    return report


def reconcile(bdir, before, stamp):
    """Compare the directory with the pre-run snapshot. Returns (records, prior_changed?).

    * existed before, same bytes ........ UNCHANGED
    * existed before, different bytes ... PRIOR_FILE_CHANGED (reported; not touched)
    * existed before, now absent ........ PRIOR_FILE_MISSING (reported)
    * new and complete .................. NEW_COMPLETE (kept)
    * new and incomplete ................ NEW_INCOMPLETE_REJECTED (renamed to `<name>.rejected-<stamp>`)
    """
    after = snapshot(bdir)
    records, prior_changed = [], False
    for name, was in before.items():
        now = after.get(name)
        if now is None:
            records.append(dict(name=name, state="PRIOR_FILE_MISSING", sha256_before=was["sha256"]))
            prior_changed = True
        elif now["sha256"] != was["sha256"]:
            records.append(dict(name=name, state="PRIOR_FILE_CHANGED", sha256_before=was["sha256"],
                                sha256_after=now["sha256"]))
            prior_changed = True
        else:
            records.append(dict(name=name, state="UNCHANGED", sha256=was["sha256"],
                                mtime_unchanged=(now["mtime_ns"] == was["mtime_ns"])))
    for name, now in after.items():
        if name in before:
            continue
        path = Path(bdir) / name
        ok, reason = completeness(path)
        if ok:
            records.append(dict(name=name, state="NEW_COMPLETE", sha256=now["sha256"], size=now["size"]))
            continue
        target = Path(bdir) / (name + REJECT_MARK + stamp)
        n = 0
        while target.exists():
            n += 1
            target = Path(bdir) / (name + REJECT_MARK + stamp + "-%d" % n)
        os.replace(path, target)
        records.append(dict(name=name, state="NEW_INCOMPLETE_REJECTED", reason=reason, sha256=now["sha256"],
                            size=now["size"], renamed_to=target.name))
    return records, prior_changed


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------
def refresh_report(bdir, records, continuation):
    """What was refreshed and what was carried forward, station by station, read from the new complete file's own
    `_recal_attempts` (RECALIBRATED = refreshed in this run; any other disposition = carried forward or unavailable).
    When nothing was refreshed, no station was: the list is empty and the prior stays in force."""
    new_complete = [r["name"] for r in records if r["state"] == "NEW_COMPLETE"]
    stations = dict(refreshed=[], carried_forward_or_unavailable=[])
    if continuation.get("refreshed"):
        for name in new_complete:
            try:
                with open(os.path.join(bdir, name), "rb") as fh:
                    attempts = json.loads(fh.read()).get("_recal_attempts") or []
            except Exception:   # noqa: BLE001 -- the file was judged complete a moment ago; report what can be read
                attempts = []
            for a in attempts:
                if isinstance(a, dict):
                    key = "refreshed" if a.get("disposition") == "RECALIBRATED" else "carried_forward_or_unavailable"
                    stations[key].append(dict(file=name, station=a.get("station"), disposition=a.get("disposition")))
    return dict(refreshed=bool(continuation.get("refreshed")), new_complete_files=new_complete,
                calibration_basis=continuation.get("calibration_basis"), stations=stations)


def _effective(report):
    """The identity of the baseline a run would use: the scored-day selection when a scored day was given, else the
    newest complete file. (name, sha256) or None."""
    pick = report.get("in_force_for_scored_day") if report.get("scored_day") is not None else report.get("newest_complete_file")
    if not pick or not pick.get("name"):
        return None
    return (pick["name"], pick["sha256"])


def classify(outcome, child_status, reaped, records, before_effective, after_effective, no_live_child=None):
    """The continuation decision. Pure: every input is in the receipt, so a reader can recompute it.

    Returns dict(decision, class, checks, reasons, refreshed, calibration_basis). Anything not explicitly classified
    safe is HALT. r3 (codex c2562ad2f):
      * a STARTED child (it exited, or the budget was reached) is safe only with reaped is True -- None is not enough;
      * NOT_STARTED is safe only with no_live_child is True (never created, or killed and waited for);
      * `refreshed` is True ONLY when the child exited 0 AND at least one new complete baseline file exists. An exit 0
        with no new complete file is NOT_REFRESHED: the run goes on, on the unchanged prior, and nothing may call it
        a completed recalibration;
      * with no dated prior the run goes on only on the runner's existing guarded fallback, and the basis says
        DEGRADED: it is never called calibrated."""
    pre = [r for r in records if r["state"] in ("UNCHANGED", "PRIOR_FILE_CHANGED", "PRIOR_FILE_MISSING")]
    bytes_ok = all(r["state"] == "UNCHANGED" for r in pre)
    mtime_ok = all(r.get("mtime_unchanged") is True for r in pre if r["state"] == "UNCHANGED")
    new_complete = [r["name"] for r in records if r["state"] == "NEW_COMPLETE"]
    tree_ok = ((outcome == "NOT_STARTED" and no_live_child is True)
               or (outcome in ("CHILD_EXITED", "BUDGET_REACHED") and reaped is True))
    same_effective = before_effective == after_effective
    exited_ok = outcome == "CHILD_EXITED" and child_status == 0
    completed = exited_ok and bool(new_complete)        # a success claim needs actual complete new output
    # a completed recalibration may change the effective baseline, but only to a file it has just written whole
    effective_ok = same_effective or (completed and after_effective is not None and after_effective[0] in new_complete)
    checks = dict(tree_confirmed_gone=bool(tree_ok), preexisting_bytes_unchanged=bool(bytes_ok),
                  preexisting_mtime_unchanged=bool(mtime_ok), effective_baseline_unchanged=bool(same_effective),
                  effective_baseline_acceptable=bool(effective_ok))
    reasons = []
    if not tree_ok:
        reasons.append("TREE_NOT_CONFIRMED_GONE")
    if not bytes_ok:
        reasons.append("PREEXISTING_FILE_CHANGED_OR_MISSING")
    if not mtime_ok:
        reasons.append("PREEXISTING_FILE_MTIME_CHANGED")
    if not effective_ok:
        reasons.append("EFFECTIVE_BASELINE_CHANGED_WITHOUT_A_COMPLETED_RECALIBRATION")
    basis = ("NEW_COMPLETE_FILE_WRITTEN" if completed else
             "CARRIED_FORWARD_PRIOR_NOT_REFRESHED" if after_effective is not None else "DEGRADED_NO_DATED_PRIOR_NOT_CALIBRATED")
    extra = dict(refreshed=bool(completed), calibration_basis=basis)
    if reasons:
        return dict(decision="HALT", checks=checks, reasons=reasons, **{"class": reasons[0]}, **dict(extra, refreshed=False))
    prior = "WITH_DATED_PRIOR" if after_effective is not None else "NO_DATED_PRIOR"
    if outcome == "NOT_STARTED":
        cls = "NOT_STARTED_NO_LIVE_CHILD_NOT_REFRESHED_" + prior
    elif outcome == "BUDGET_REACHED":
        cls = "BUDGET_REACHED_TREE_REAPED_NOT_REFRESHED_" + prior
    elif completed:
        cls = "COMPLETED_REFRESHED_" + prior
    elif exited_ok:
        cls = "NOT_REFRESHED_CHILD_EXIT_0_NO_NEW_COMPLETE_FILE_" + prior
    elif outcome == "CHILD_EXITED":
        cls = "CHILD_FAILED_IN_TIME_NOT_REFRESHED_" + prior
    else:   # an outcome this function does not know is never safe
        return dict(decision="HALT", checks=checks, reasons=["UNCLASSIFIED_OUTCOME"], **{"class": "UNCLASSIFIED_OUTCOME"},
                    **dict(extra, refreshed=False))
    return dict(decision="CONTINUE", checks=checks, reasons=[], **{"class": cls}, **extra)


def run_bounded(child_argv, budget_seconds, bdir, now_utc_fn, scored_day=None, cwd=None,
                monotonic=time.monotonic, sleep=time.sleep, run_token=None):
    """Run `child_argv` under the budget and return (exit status, receipt). See the module docstring."""
    if not (isinstance(budget_seconds, (int, float)) and budget_seconds > 0):
        raise ValueError("BUDGET_NOT_POSITIVE: %r" % (budget_seconds,))
    before = snapshot(bdir)
    left_before = leftovers(bdir)
    started_utc = now_utc_fn()
    prior_before = prior_report(bdir, started_utc, scored_day)
    t0 = monotonic()
    outcome, child_status, reaped = None, None, None
    active_at_budget = total_processes = None
    method, not_started_reason, no_live_child = None, None, None
    group = proc = None
    try:
        group = _group()
        method = group.method
        proc = group.start(list(child_argv), cwd)
    except OSError as exc:
        # no kill group (nothing was created), or start() refused: only NotStarted can confirm no child is alive
        outcome, not_started_reason = "NOT_STARTED", "%s: %s" % (type(exc).__name__, exc)
        no_live_child = True if group is None else bool(getattr(exc, "no_live_child", False))
        if group is not None:
            group.close()
            group = None
    if outcome is None:
        try:
            try:
                child_status = proc.wait(timeout=budget_seconds)
                outcome = "CHILD_EXITED"
            except subprocess.TimeoutExpired:
                outcome = "BUDGET_REACHED"
                active_at_budget, _ = group.counts()
                group.terminate()
                deadline = monotonic() + REAP_WAIT_SECONDS
                while True:
                    active, total_processes = group.counts()
                    if active == 0:
                        reaped = True
                        break
                    if monotonic() >= deadline:
                        reaped = False
                        break
                    sleep(0.05)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    reaped = False
            else:
                # the child ended in time; anything it left running would outlive the step, so the group is ended too
                active, total_processes = group.counts()
                if active:
                    active_at_budget = active
                    group.terminate()
                    deadline = monotonic() + REAP_WAIT_SECONDS
                    while group.counts()[0] and monotonic() < deadline:
                        sleep(0.05)
                    reaped = group.counts()[0] == 0
                else:
                    reaped = True
        finally:
            group.close()
    elapsed = round(monotonic() - t0, 3)
    ended_utc = now_utc_fn()
    records, prior_changed = reconcile(bdir, before, ended_utc.strftime("%Y%m%dT%H%M%SZ"))
    mtime_changed = any(r["state"] == "UNCHANGED" and r.get("mtime_unchanged") is not True for r in records)
    prior_after = prior_report(bdir, ended_utc, scored_day)
    continuation = classify(outcome, child_status, reaped, records, _effective(prior_before), _effective(prior_after),
                            no_live_child=no_live_child)
    if prior_changed or mtime_changed:
        status = EXIT_PRIOR_CHANGED
    elif outcome == "NOT_STARTED":
        status = EXIT_NOT_STARTED
    elif reaped is False:
        status = EXIT_NOT_REAPED
    elif outcome == "BUDGET_REACHED":
        status = EXIT_TIMEOUT
    else:
        status = int(child_status)
    if status in (EXIT_NOT_REAPED, EXIT_PRIOR_CHANGED) and continuation["decision"] != "HALT":
        raise AssertionError("125/126 must classify as HALT: %r" % (continuation,))
    receipt = dict(
        schema=SCHEMA, run_token=run_token, child_argv=list(child_argv), budget_seconds=budget_seconds,
        elapsed_seconds=elapsed,
        started_utc=started_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), ended_utc=ended_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        outcome=outcome, not_started_reason=not_started_reason, no_live_child_confirmed=no_live_child,
        child_exit_status=child_status, exit_status=status,
        continuation=continuation, refresh=refresh_report(bdir, records, continuation),
        kill_group=dict(method=method, active_processes_when_ended=active_at_budget,
                        total_processes_ever=total_processes, tree_reaped=reaped),
        baseline_files=records, prior_file_changed=bool(prior_changed or mtime_changed),
        new_complete_files=[r["name"] for r in records if r["state"] == "NEW_COMPLETE"],
        rejected_files=[r["renamed_to"] for r in records if r["state"] == "NEW_INCOMPLETE_REJECTED"],
        leftovers_before=left_before, leftovers_after=leftovers(bdir),
        prior_before=prior_before, prior=prior_after,
        note="read-only on every baseline that existed before the run; an incomplete new file is renamed aside, "
             "never deleted; no modification time is changed")
    return status, receipt


def _parse_now(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args:
        print(__doc__)
        return 2
    cut = args.index("--")
    own, child = args[:cut], args[cut + 1:]
    ap = argparse.ArgumentParser(description="Run the THD recalibration under a time budget")
    ap.add_argument("--budget-seconds", type=float, required=True)
    ap.add_argument("--scored-day")
    ap.add_argument("--receipt")
    ap.add_argument("--run-token")
    ap.add_argument("--baseline-dir")
    ap.add_argument("--now-utc")
    ns = ap.parse_args(own)
    if not child:
        print("no child argv after --")
        return 2
    if ns.baseline_dir:
        bdir = Path(ns.baseline_dir)
    else:
        import station_baselines as SB
        bdir = SB.BASELINE_DIR
    fixed = _parse_now(ns.now_utc) if ns.now_utc else None
    now_fn = (lambda: fixed) if fixed is not None else (lambda: datetime.now(timezone.utc))
    status, receipt = run_bounded(child, ns.budget_seconds, bdir, now_fn, scored_day=ns.scored_day,
                                  run_token=ns.run_token)
    text = json.dumps(receipt, sort_keys=True)
    print("THD_RECAL_BOUNDED " + text, flush=True)
    if ns.receipt:
        tmp = ns.receipt + PARTIAL_MARK + str(os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, ns.receipt)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
