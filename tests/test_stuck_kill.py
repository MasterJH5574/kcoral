"""A killed worker tree that will not exit: bounded waits, GPU quarantine, reply-first."""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from support.programs import harness_call, python_call
from support.runtime import fake_runtime_factory

from kcoral.runtime import worker as worker_module
from kcoral.runtime.pool import PoolBusy, WorkerPool
from kcoral.runtime.python import cpu_runtime_factory
from kcoral.runtime.worker import RequestCancelled, Worker, WorkerTimeout
from kcoral.schemas import Program, Ref, Return
from kcoral.server.events import EventLogger
from kcoral.support import platform

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and pidfds")

# Loaded by every interpreter the test starts, including worker supervisors: their
# cleanup signals skip the PIDs listed in the mask file.
_UNKILLABLE_HOOK = """\
import os
if os.environ.get("KCORAL_TEST_UNKILLABLE"):
    from kcoral.support import platform
    _real_signal = platform._signal
    def _signal(pid, sig):
        try:
            with open(os.environ["KCORAL_TEST_UNKILLABLE"]) as mask:
                masked = {int(word) for word in mask.read().split()}
        except (OSError, ValueError):
            masked = set()
        if pid not in masked:
            _real_signal(pid, sig)
    platform._signal = _signal
"""

_SPAWN_UNKILLABLE_CHILD = """\
import subprocess, time
def main(mask, seconds):
    child = subprocess.Popen(["sleep", "1000"])
    with open(mask, "a") as out:
        out.write(f" {child.pid}")
    time.sleep(float(seconds))
"""


class Mask:
    """PIDs standing in for processes stuck in D state.

    No cleanup signal reaches them, from a supervisor or from the server. The GPU
    check reports them ``dying`` (a SIGKILL pending, as on a real stuck process
    after the server's kill) and ``holds_gpu`` as set here, unless it is ``AS_READ``.
    """

    AS_READ = object()

    def __init__(self, path: Path) -> None:
        self.path = path
        self.dying = True
        self.holds_gpu: object = Mask.AS_READ
        self.seen: set[int] = set()

    def pids(self) -> set[int]:
        pids = {int(word) for word in self.path.read_text().split()}
        self.seen |= pids
        return pids

    def release(self) -> None:
        self.pids()
        self.path.write_text("")


@pytest.fixture
def mask(tmp_path, monkeypatch):
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(_UNKILLABLE_HOOK)
    package = Path(worker_module.__file__).parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(hook), str(package)]))
    stuck = Mask(tmp_path / "unkillable")
    stuck.path.write_text("")
    monkeypatch.setenv("KCORAL_TEST_UNKILLABLE", str(stuck.path))
    real_signal, real_info = worker_module._signal, worker_module._process_info

    def server_signal(pid, sig, ancestor=None):
        if pid not in stuck.pids():
            real_signal(pid, sig, ancestor)

    def process_info(pid):
        info = real_info(pid)
        if info is not None and pid in stuck.pids():
            info["dying"] = stuck.dying
            if stuck.holds_gpu is not Mask.AS_READ:
                info["holds_gpu"] = stuck.holds_gpu
        return info

    monkeypatch.setattr(worker_module, "_signal", server_signal)
    monkeypatch.setattr(worker_module, "_process_info", process_info)
    yield stuck
    for pid in stuck.seen | stuck.pids():  # sleepers a failed test left behind
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class Recorder(EventLogger):
    def __init__(self):
        super().__init__(None)
        self.events = []

    def emit(self, event, **fields):
        self.events.append({"event": event, **fields})

    def named(self, event):
        return [entry for entry in self.events if entry["event"] == event]


def make_pool(events, **options):
    return WorkerPool(
        [0],
        fake_runtime_factory,
        termination_grace_seconds=0.2,
        max_requests_per_worker=0,
        events=events,
        sandbox="none",
        kill_wait_seconds=1.0,
        quarantine_recheck_seconds=0.2,
        **options,
    )


def successful_program():
    return Program(instructions=[*harness_call("x", "structural", []), Return("value", Ref("x"))])


def sleeping_program():
    return Program(instructions=harness_call("s", "sleep", [30]))


def wait_until(predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition did not become true"
        time.sleep(0.02)


def time_out_into_a_stuck_kill(pool, mask):
    source, args = _SPAWN_UNKILLABLE_CHILD, [str(mask.path), 30]
    started = time.monotonic()
    with pytest.raises(WorkerTimeout):
        pool.submit(Program(instructions=python_call("spawn", source, args)), 1.0, 30)
    return time.monotonic() - started


def slow_initialization(monkeypatch, seconds=5):
    initialize = Worker._initialize_process

    def initialize_slowly(self):
        time.sleep(seconds)
        initialize(self)

    monkeypatch.setattr(Worker, "_initialize_process", initialize_slowly)


def test_a_killed_stuck_tree_without_the_gpu_releases_the_lease(mask):
    events = Recorder()
    pool = make_pool(events)
    try:
        replied_in = time_out_into_a_stuck_kill(pool, mask)
        wait_until(lambda: events.named("worker_kill_stuck"))
        # One seat on the GPU: this request needs both the lease and a replacement.
        recovered = pool.submit(successful_program(), timeout=10, worker_wait_timeout=30)
        stuck = pool.health()["workers"][0]["stuck_process_trees"]

        mask.release()
        wait_until(lambda: events.named("worker_quarantine_cleared"))
        cleared = pool.health()["workers"][0]
    finally:
        pool.shutdown()

    assert replied_in < 2.0
    assert recovered.execution.status == "COMPLETED"
    (event,) = events.named("worker_kill_stuck")
    assert event["action"] == "lease_released"
    assert event["waited_s"] < 2.5  # grace plus kill wait, not the tree's lifetime
    sleeper = next(info for info in event["pids"] if info["comm"] == "sleep")
    assert sleeper["holds_gpu"] is False and {"pid", "ppid", "state", "wchan"} <= set(sleeper)
    assert not stuck[0]["gpu_quarantined"]
    assert "stuck_process_trees" not in cleared


@pytest.mark.parametrize(
    ("holds_gpu", "dying"),
    [(True, True), (None, True), (False, False)],
    ids=["holds-gpu", "inconclusive", "not-yet-killed"],
)
def test_a_tree_that_may_take_the_gpu_quarantines_it_until_a_check_clears(mask, holds_gpu, dying):
    """``not-yet-killed``: a live process with no GPU open could still open one."""
    events = Recorder()
    pool = make_pool(events)
    mask.holds_gpu, mask.dying = holds_gpu, dying
    try:
        time_out_into_a_stuck_kill(pool, mask)
        wait_until(lambda: events.named("worker_kill_stuck"))
        started = time.monotonic()
        with pytest.raises(PoolBusy):
            pool.submit(successful_program(), timeout=10, worker_wait_timeout=30)
        refused_in = time.monotonic() - started
        health, load, closing = pool.health(), pool.load(), pool.closing

        mask.holds_gpu, mask.dying = False, True  # killed, nothing open; the tree still lives
        wait_until(lambda: events.named("gpu_quarantine_lifted"))
        # The seat skipped its respawn while quarantined; it restarts without a request.
        wait_until(lambda: pool.health()["workers"][0]["state"] == "idle")
        started = time.monotonic()
        recovered = pool.submit(successful_program(), timeout=10, worker_wait_timeout=30)
        recovered_in = time.monotonic() - started
        mask.release()
        wait_until(lambda: events.named("worker_quarantine_cleared"))
    finally:
        pool.shutdown()

    assert events.named("worker_kill_stuck")[0]["action"] == "gpu_quarantined"
    assert refused_in < 2.0 and not closing
    assert health["gpus"][0]["quarantined"] == "stuck_process"
    assert health["workers"][0]["stuck_process_trees"][0]["gpu_quarantined"]
    assert load["request_capacity"] == 0
    assert recovered.execution.status == "COMPLETED"
    assert recovered_in < 1.0  # no worker start on the request's path


def test_a_lost_supervisor_keeps_the_gpu_quarantined(mask):
    """Without the supervisor, leftover descendants can no longer be found."""
    events = Recorder()
    pool = make_pool(events)
    mask.holds_gpu = True
    try:
        time_out_into_a_stuck_kill(pool, mask)
        wait_until(lambda: events.named("worker_kill_stuck"))
        (tree,) = pool._workers[0]._stuck_trees
        os.kill(tree._root, signal.SIGKILL)
        wait_until(lambda: events.named("worker_supervisor_lost"))
        mask.holds_gpu = False
        time.sleep(1.0)  # five re-checks
        quarantined = pool.health()["gpus"][0]["quarantined"]
    finally:
        pool.shutdown()

    assert quarantined == "stuck_process"
    assert not events.named("gpu_quarantine_lifted")


def test_a_seat_with_two_stuck_trees_turns_requests_away(mask):
    events = Recorder()
    pool = make_pool(events)
    try:
        time_out_into_a_stuck_kill(pool, mask)
        wait_until(lambda: events.named("worker_kill_stuck"))
        time_out_into_a_stuck_kill(pool, mask)
        wait_until(lambda: pool.health()["workers"][0]["state"] == "parked")
        started = time.monotonic()
        with pytest.raises(PoolBusy):
            pool.submit(successful_program(), timeout=10, worker_wait_timeout=30)
        refused_in = time.monotonic() - started
        capacity = pool.load()["request_capacity"]

        mask.release()
        wait_until(lambda: not pool._workers[0].parked)
        recovered = pool.submit(successful_program(), timeout=10, worker_wait_timeout=30)
    finally:
        pool.shutdown()

    assert refused_in < 2.0
    assert capacity == 0
    assert recovered.execution.status == "COMPLETED"


def test_a_surviving_bubblewrap_tree_is_handed_off_not_fatal(monkeypatch):
    """Bubblewrap kills from this process; before, a survivor shut the pool down."""
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap is not installed")
    monkeypatch.setattr(worker_module, "_terminate_process_tree", lambda process, grace: None)
    monkeypatch.setattr(worker_module, "_signal", lambda pid, sig, ancestor=None: None)
    events = Recorder()
    worker = Worker(
        None,
        cpu_runtime_factory,
        termination_grace_seconds=0.2,
        events=events,
        kill_wait_seconds=1.0,
        quarantine_recheck_seconds=0.2,
    )
    started = time.monotonic()
    worker._kill()
    returned_in = time.monotonic() - started
    (tree,) = worker._stuck_trees
    os.killpg(tree._root, signal.SIGKILL)
    tree.done.wait(10)

    assert returned_in < 2.5
    assert events.named("worker_kill_stuck")
    assert tree.done.is_set()


def test_a_timeout_replies_before_the_slow_kill_and_respawn(monkeypatch):
    pool = make_pool(Recorder())
    slow_initialization(monkeypatch)
    try:
        started = time.monotonic()
        with pytest.raises(WorkerTimeout):
            pool.submit(sleeping_program(), timeout=0.5)
        replied_in = time.monotonic() - started
        state = pool.health()["workers"][0]["state"]
        load = pool.load()
    finally:
        pool.shutdown()

    assert replied_in < 1.5
    assert state in ("killing", "respawning")
    assert load["requests_in_progress"] == 0 and load["request_capacity"] == 0


def test_a_cancel_replies_before_the_slow_respawn(monkeypatch):
    pool = make_pool(Recorder())
    slow_initialization(monkeypatch)
    cancelled = threading.Event()
    threading.Timer(0.5, cancelled.set).start()
    try:
        started = time.monotonic()
        with pytest.raises(RequestCancelled):
            pool.submit(sleeping_program(), timeout=30, cancelled=cancelled)
        replied_in = time.monotonic() - started
    finally:
        pool.shutdown()

    assert replied_in < 1.5


def test_a_timed_out_holder_keeps_the_lease_until_its_kill(monkeypatch):
    """No other request may take the GPU while the killed kernel may still run."""
    pool = make_pool(Recorder(), workers_per_gpu=2)
    kill = Worker._kill
    killing, proceed = threading.Event(), threading.Event()

    def held_kill(self):
        killing.set()
        proceed.wait(10)
        kill(self)

    monkeypatch.setattr(Worker, "_kill", held_kill)
    try:
        with pytest.raises(WorkerTimeout) as caught:
            pool.submit(sleeping_program(), timeout=0.5)
        killing.wait(10)
        other = threading.Thread(target=pool.submit, args=(successful_program(), 10))
        other.start()
        wait_until(lambda: pool._leases.depth(0) == 2)  # the holder, and the other waiting
        time.sleep(0.3)
        holder_during_kill = pool._leases.describe(0)["lease_holder"]
        other_finished_during_kill = not other.is_alive()
        proceed.set()
        other.join(15)
    finally:
        proceed.set()
        pool.shutdown()

    assert holder_during_kill == caught.value.worker_id
    assert not other_finished_during_kill
    assert not other.is_alive()


def test_the_kill_pass_signals_only_processes_below_the_stuck_root():
    """A PID the stuck tree freed may already belong to a healthy worker."""
    elsewhere = subprocess.Popen(["sleep", "60"])
    other_root = subprocess.Popen(["sleep", "60"])
    try:
        platform._signal(elsewhere.pid, signal.SIGKILL, ancestor=other_root.pid)
        time.sleep(0.2)
        survived = elsewhere.poll() is None
    finally:
        elsewhere.kill()
        other_root.kill()

    assert survived


_SIGKILL = 1 << (signal.SIGKILL - 1)


def _fake_task(directory, state="S", flags=0, pending=0, fds=()):
    directory.mkdir(parents=True)
    fields = [state, "1", *["0"] * 4, str(flags), *["0"] * 21, str(pending), *["0"] * 20]
    (directory / "stat").write_text(f"42 (fake) {' '.join(fields)}\n")
    (directory / "fd").mkdir()
    for number, target in enumerate(fds):
        (directory / "fd" / str(number)).symlink_to(target)


@pytest.mark.parametrize(
    ("threads", "holds_gpu", "dying"),
    [
        ([{"fds": ["/dev/nvidia0"]}], True, False),
        ([{"flags": 0x4}], True, True),
        ([{"state": "Z"}, {"fds": ["/dev/nvidiactl"]}], True, False),
        ([{"fds": ["/dev/null"], "pending": _SIGKILL}], False, True),
        ([{"unreadable": True}], None, False),
    ],
    ids=["device-open", "exiting", "zombie-leader", "killed", "unreadable"],
)
def test_process_info_reads_gpu_files_and_pending_kills(
    tmp_path, monkeypatch, threads, holds_gpu, dying
):
    if os.geteuid() == 0:
        pytest.skip("root reads unreadable directories")
    proc = tmp_path / "proc"
    for tid, thread in enumerate(threads, start=42):
        unreadable = thread.pop("unreadable", False)
        _fake_task(proc / "42" / "task" / str(tid), **thread)
        if unreadable:
            (proc / "42" / "task" / str(tid) / "fd").chmod(0)
    (proc / "42" / "stat").write_text((proc / "42" / "task" / "42" / "stat").read_text())
    monkeypatch.setattr(platform, "_PROC", proc)
    try:
        info = platform._process_info(42)
    finally:
        for task in (proc / "42" / "task").iterdir():
            (task / "fd").chmod(0o755)

    assert (info["holds_gpu"], info["dying"]) == (holds_gpu, dying)
