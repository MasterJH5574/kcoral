"""CPU or GPU worker pool with backpressure.

`submit` blocks (call it from a thread), acquires an idle worker, runs the
program, and returns a :class:`SubmitOutcome` - the execution outcome, the
worker's optional GPU id, and the queue/execution/lease timings. A worker that
crashed, timed out or was cancelled is killed and respawned on a background
thread after ``submit`` raises, so the reply does not wait for either; the raised
:class:`WorkerTimeout` / :class:`WorkerCrashed` carries the attribution
(``gpu_id``, ``queue_ms``, ``elapsed_ms``). When no worker becomes free within
``worker_wait_timeout``, or every GPU is quarantined, it raises :class:`PoolBusy`
(the front-end maps that to HTTP 503).

More workers than GPUs is the point: while one compiles, another can measure on
the GPU it is not using. They take turns through a per-GPU lease, so no two ever
run on one GPU at once - see :mod:`kcoral.runtime.lease`.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from kcoral.runtime.lease import GPULeases, GPUUnavailable, LeasePolicy, NoopLeases, Ticket
from kcoral.runtime.worker import (
    RequestCancelled,
    Worker,
    WorkerCleanupError,
    WorkerCrashed,
    WorkerTimeout,
)
from kcoral.server.events import EventLogger


class IdleWorkers:
    """The idle set, handing out a worker from the least-loaded GPU.

    A request takes a free worker from whichever GPU has fewest out; when it
    finishes the worker goes back, handed straight to the longest waiter if
    there is one. One flat FIFO queue would be GPU-blind, landing two requests
    on one GPU's workers while another GPU sits idle.
    """

    def __init__(
        self,
        workers: list[Worker],
        blocked: Callable[[int | None], bool] = lambda gpu: False,
        parked: Callable[[Worker], bool] = lambda worker: False,
    ) -> None:
        # Not handed out: workers on a quarantined device, and parked workers.
        self._blocked, self._parked = blocked, parked
        self._lock = threading.Lock()
        self._closed = False
        self._idle: dict[int | None, list[Worker]] = {}  # device -> its free workers
        self._assigned: dict[int | None, int] = {}  # device -> how many are out
        for worker in workers:
            self._idle.setdefault(worker.gpu_id, []).append(worker)
            self._assigned.setdefault(worker.gpu_id, 0)
        self._waiters: deque[Ticket] = deque()  # requests with no worker yet

    def acquire(self, timeout: float, cancelled: threading.Event | None = None) -> Worker | None:
        """A worker from the least-loaded GPU, or None if none frees up in time,
        ``cancelled`` is set first, or none can be handed out at all."""
        with self._lock:
            if self._closed:
                return None
            worker = self._claim_least_loaded()
            if worker is not None:
                return worker
            if timeout <= 0 or self._hopeless_locked():
                return None
            ticket = Ticket()
            self._waiters.append(ticket)
        if not _wait_unless(ticket.event, timeout, cancelled):
            with self._lock:
                if ticket.value is None and not self._closed:  # nothing arrived while we timed out
                    self._waiters.remove(ticket)
                    return None
        return ticket.value

    def release(self, worker: Worker) -> None:
        with self._lock:
            self._assigned[worker.gpu_id] -= 1
            worker._set_state("idle")
            if self._closed:
                return
            self._idle[worker.gpu_id].append(worker)
            self._serve_waiters_locked()

    def wake(self) -> None:
        """Re-serve waiters after a quarantine starts or lifts, or a stuck tree exits."""
        with self._lock:
            if not self._closed:
                self._serve_waiters_locked()

    def take(self, wanted: Callable[[Worker], bool]) -> list[Worker]:
        """Mark out every idle worker ``wanted`` accepts; each goes back through release."""
        with self._lock:
            if self._closed:
                return []
            taken = [w for workers in self._idle.values() for w in workers if wanted(w)]
            for worker in taken:
                self._idle[worker.gpu_id].remove(worker)
                self._assigned[worker.gpu_id] += 1
            return taken

    def _hopeless_locked(self) -> bool:
        """No worker can be handed out until a quarantine lifts or a stuck tree exits."""
        if all(map(self._blocked, self._idle)):
            return True
        return not any(self._assigned.values()) and not any(
            not self._parked(worker)
            for gpu, workers in self._idle.items()
            if not self._blocked(gpu)
            for worker in workers
        )

    def _serve_waiters_locked(self) -> None:
        """Hand waiters free workers, or turn them all away if none can be handed out."""
        while self._waiters and (worker := self._claim_least_loaded()) is not None:
            ticket = self._waiters.popleft()
            ticket.value = worker
            ticket.event.set()
        if self._hopeless_locked():
            while self._waiters:
                self._waiters.popleft().event.set()  # value None: the pool answers 503

    def close(self) -> None:
        with self._lock:
            self._closed = True
            while self._waiters:
                self._waiters.popleft().event.set()

    def _claim_least_loaded(self) -> Worker | None:
        """A free worker from the GPU with fewest out, marked out. Needs ``_lock``."""
        free = {
            gpu: [worker for worker in workers if not self._parked(worker)]
            for gpu, workers in self._idle.items()
            if not self._blocked(gpu)
        }
        with_a_free_worker = [gpu for gpu, workers in free.items() if workers]
        if not with_a_free_worker:
            return None
        gpu_id = min(with_a_free_worker, key=lambda gpu: self._assigned[gpu])
        worker = free[gpu_id][-1]
        self._idle[gpu_id].remove(worker)
        self._assigned[gpu_id] += 1
        worker._set_state("busy")
        return worker

    def snapshot(self) -> tuple[set[int], int]:
        """``id()`` of every idle worker, and the number of requests waiting."""
        with self._lock:
            idle = {id(w) for workers in self._idle.values() for w in workers}
            return idle, len(self._waiters)


def _wait_unless(event: threading.Event, timeout: float, cancelled: threading.Event | None) -> bool:
    """``event.wait(timeout)`` that also gives up once ``cancelled`` is set."""
    if cancelled is None:
        return event.wait(timeout)
    deadline = time.monotonic() + timeout
    while not cancelled.is_set():
        if event.wait(min(0.1, max(0.0, deadline - time.monotonic()))):
            return True
        if time.monotonic() >= deadline:
            return False
    return event.is_set()


class _EitherEvent:
    """Read-only ``is_set`` over two events."""

    def __init__(self, first: threading.Event, second: threading.Event | None) -> None:
        self._events = (first, second) if second is not None else (first,)

    def is_set(self) -> bool:
        return any(event.is_set() for event in self._events)


def _ids(gpu_id: int | None) -> tuple[int, ...]:
    return () if gpu_id is None else (gpu_id,)


class MixedTargets(Exception):
    """The configured GPUs do not share one compilation target."""


class PoolBusy(Exception):
    def __init__(self, message: str, queue_ms: float = 0.0):
        super().__init__(message)
        self.queue_ms = queue_ms


@dataclass
class SubmitOutcome:
    execution: object
    gpu_id: int | None
    queue_ms: float
    elapsed_ms: float
    lease_wait_ms: float = 0.0
    lease_held_ms: float = 0.0
    worker_id: str = ""
    finish_reason: str = "completed"
    interfered_request_id: str | None = None  # who held the GPU when a cpu_only call touched it
    gpu_ids: tuple[int, ...] = ()


class WorkerPool:
    def __init__(
        self,
        gpus: list[int],
        runtime_factory: Callable,
        termination_grace_seconds: float = 5.0,
        workers_per_gpu: int = 1,
        max_requests_per_worker: int = 1,
        cpu_workers: int | None = None,
        events: EventLogger | None = None,
        sandbox: str = "bubblewrap",
        sandbox_readonly_paths: tuple[Path, ...] = (),
        lease_policy: LeasePolicy = "fifo",
        kill_wait_seconds: float = 60.0,
        quarantine_recheck_seconds: float = 10.0,
    ) -> None:
        if max_requests_per_worker < 0:
            raise ValueError("max_requests_per_worker must be non-negative")
        if workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be at least 1, got {workers_per_gpu}")
        if cpu_workers is not None and cpu_workers < 1:
            raise ValueError(f"cpu_workers must be at least 1, got {cpu_workers}")
        if gpus and cpu_workers is not None:
            raise ValueError("a worker pool cannot mix CPU and GPU workers")
        if not gpus and cpu_workers is None:
            raise ValueError("a GPU worker pool needs at least one GPU")
        self._factory = runtime_factory
        self._termination_grace_seconds = termination_grace_seconds
        self._kill_options = {
            "leases": None,  # filled in below, once the leases exist
            "kill_wait_seconds": kill_wait_seconds,
            "quarantine_recheck_seconds": quarantine_recheck_seconds,
        }
        self._events = events or EventLogger(None)
        capture_dir = self._events.subdir("output")
        # (device, index) pairs: the index names a worker within its device, so a
        # CPU pool's workers stay distinguishable in the log without a GPU id.
        devices: list[tuple[int | None, int]]
        if cpu_workers is not None:
            devices = [(None, index) for index in range(cpu_workers)]
        else:
            devices = [(gpu, index) for gpu in gpus for index in range(workers_per_gpu)]
        self._closing = threading.Event()
        self._condition = threading.Condition()
        self._active = 0
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False
        self._workers = []
        self._transient_workers: set[Worker] = set()
        self._gpus = list(dict.fromkeys(gpus))
        self._leases = (
            NoopLeases() if cpu_workers is not None else GPULeases(self._gpus, lease_policy)
        )
        self._kill_options["leases"] = self._leases
        try:
            for device, index in devices:
                self._workers.append(
                    Worker(
                        device,
                        runtime_factory,
                        termination_grace_seconds=termination_grace_seconds,
                        max_requests=max_requests_per_worker,
                        index=index,
                        events=self._events,
                        capture_dir=str(capture_dir) if capture_dir is not None else None,
                        sandbox=sandbox,
                        sandbox_readonly_paths=sandbox_readonly_paths,
                        **self._kill_options,
                    )
                )
        except BaseException:
            for worker in self._workers:
                worker.close()
            raise
        self._idle = IdleWorkers(
            self._workers, lambda gpu: self._leases.blocked(_ids(gpu)), lambda w: w.parked
        )
        for worker in self._workers:
            worker._on_capacity = self._capacity_changed
        if isinstance(self._leases, GPULeases):
            self._leases.on_change = self._capacity_changed
        self._replacing: dict[threading.Thread, Worker] = {}
        self._replacing_lock = threading.Lock()  # so shutdown can copy it mid-flight
        self._require_one_target()

    def submit(
        self,
        program,
        timeout: float,
        worker_wait_timeout: float = 0.0,
        request_id: str | None = None,
        cancelled: threading.Event | None = None,
        client: str | None = None,
    ) -> SubmitOutcome:
        """Run ``program`` on a worker; setting ``cancelled`` abandons it at any
        stage with :class:`RequestCancelled`, killing the worker if it was reached."""
        gpu_count = program.options.get("gpu_count")
        if gpu_count is not None and not 1 <= gpu_count <= min(8, len(self._gpus)):
            raise ValueError("gpu_count exceeds this GPU server's configured capacity")
        with self._condition:
            if self._closing.is_set():
                raise PoolBusy("server is shutting down")
        queue_started = time.monotonic()
        worker = self._idle.acquire(worker_wait_timeout, cancelled)
        queue_ms = (time.monotonic() - queue_started) * 1000
        if worker is None:
            if cancelled is not None and cancelled.is_set():
                raise RequestCancelled("request cancelled while waiting for a worker")
            if all(self._leases.blocked(_ids(gpu)) for gpu in {w.gpu_id for w in self._workers}):
                raise PoolBusy("every GPU is quarantined", queue_ms=queue_ms)
            if all(w.parked for w in self._workers):
                raise PoolBusy("every worker waits for its killed processes", queue_ms=queue_ms)
            raise PoolBusy("all workers busy", queue_ms=queue_ms)
        with self._condition:
            if self._closing.is_set():
                self._idle.release(worker)
                raise PoolBusy("server is shutting down", queue_ms=queue_ms)
            if cancelled is not None and cancelled.is_set():  # granted as it was cancelled
                self._idle.release(worker)
                raise RequestCancelled("request cancelled while waiting for a worker")
            if gpu_count is None and self._leases.blocked(worker.gpu_ids):  # quarantined since
                self._idle.release(worker)
                raise PoolBusy("GPU quarantined", queue_ms=queue_ms)
            self._active += 1
        run_started = time.monotonic()
        retire_reason = None
        cleanup_failed = False
        slot = worker
        gpu_ids = ()
        initial_wait_ms = initial_held_ms = 0.0
        worker.request_id = request_id
        worker.client = client
        try:
            if gpu_count is not None:
                allocation = self._leases.acquire_count(
                    gpu_count, slot, cancelled=_EitherEvent(self._closing, cancelled)
                )
                if allocation is None:
                    if cancelled is not None and cancelled.is_set():
                        raise RequestCancelled("request cancelled while waiting for GPUs")
                    raise PoolBusy("server is shutting down", queue_ms)
                gpu_ids, initial_wait_ms = allocation
                initialized_at = time.monotonic()
                try:
                    if self._closing.is_set():
                        raise PoolBusy("server is shutting down", queue_ms)
                    worker = Worker(
                        gpu_ids,
                        self._factory,
                        max_requests=1,
                        termination_grace_seconds=self._termination_grace_seconds,
                        events=self._events,
                        capture_dir=slot._capture_dir,
                        sandbox=slot._sandbox_mode,
                        sandbox_readonly_paths=slot._sandbox_readonly_paths,
                        start=False,
                        **self._kill_options,
                    )
                    with self._condition:
                        self._transient_workers.add(worker)
                        if self._closing.is_set():
                            worker.begin_shutdown()
                    worker._spawn(timeout=timeout)
                    worker.request_id = request_id
                    worker.client = client
                except WorkerCleanupError:
                    self._leases.quarantine(gpu_ids)
                    raise
                finally:
                    initial_held_ms = (time.monotonic() - initialized_at) * 1000
                    self._leases.release_many(gpu_ids, slot)
                timeout -= initial_held_ms / 1000
                if timeout <= 0:
                    raise WorkerTimeout("worker initialization exceeded the execution timeout")
            self._events.emit(
                "request_routed",
                request_id=request_id,
                worker_id=worker.worker_id,
                gpu_id=worker.gpu_id,
                gpu_ids=list(worker.gpu_ids),
                generation=worker.generation,
                pid=worker.pid,
                queue_ms=queue_ms,
            )
            result = worker.run(program, timeout, self._leases, cancelled)
            retire_reason = result.retire_reason
            return SubmitOutcome(
                result.execution,
                worker.gpu_id,
                queue_ms,
                (time.monotonic() - run_started) * 1000,
                initial_wait_ms + result.lease_wait_ms,
                initial_held_ms + result.lease_held_ms,
                worker.worker_id,
                result.finish_reason,
                self._interfered_request(worker, result.execution, request_id),
                gpu_ids,
            )
        except WorkerCleanupError:
            cleanup_failed = True
            self._leases.quarantine(gpu_ids or worker.gpu_ids)
            self.begin_shutdown()
            raise
        except GPUUnavailable as exc:
            retire_reason = exc.retire_reason
            raise PoolBusy(str(exc), queue_ms) from exc
        except RequestCancelled as exc:
            retire_reason = exc.retire_reason
            raise
        except (WorkerTimeout, WorkerCrashed) as exc:
            retire_reason = exc.retire_reason
            exc.worker_id = worker.worker_id
            exc.gpu_id = worker.gpu_id
            exc.gpu_ids = gpu_ids
            exc.lease_wait_ms = initial_wait_ms + getattr(exc, "lease_wait_ms", 0.0)
            exc.lease_held_ms = initial_held_ms + getattr(exc, "lease_held_ms", 0.0)
            exc.queue_ms = queue_ms
            exc.elapsed_ms = (time.monotonic() - run_started) * 1000
            raise
        finally:
            # A worker being killed may still run on its GPU, so its lease is let go
            # only by the kill, on a background thread, after the reply.
            worker.client = slot.client = None
            try:
                if worker is not slot:
                    slot.request_id = None
                    self._in_background(self._dispose, worker, slot, cleanup_failed)
                else:
                    if retire_reason is None:
                        self._leases.abandon(worker._lease_key, worker)
                        worker.request_id = None
                    self._release_or_replace(slot, retire_reason)
            finally:
                with self._condition:
                    self._active -= 1
                    if self._closing.is_set():
                        self._events.emit("shutdown_waiting", remaining=self._active)
                    self._condition.notify_all()

    def _interfered_request(self, worker: Worker, execution, request_id: str | None) -> str | None:
        """The request holding the GPU when this one's ``cpu_only`` call touched it."""
        error = getattr(execution, "error", None)
        if not isinstance(error, dict) or error.get("kind") != "gpu_access":
            return None
        detected_at = error.pop("detected_at_ns")
        holders = {self._leases.request_at(gpu, detected_at) for gpu in worker.gpu_ids}
        holder = holders.pop() if len(holders) == 1 else None
        return None if holder == request_id else holder  # its own release may reach us late

    def _release_or_replace(self, worker: Worker, retire_reason: str | None) -> None:
        """Hand the worker back, replacing its process first if it retired.

        A retired worker stays out of the idle set until its replacement is ready.
        Killing and rebuilding it on its own thread keeps both out of the answered
        request's reply and timings.
        """
        if retire_reason is None:
            worker.request_id = None
            self._idle.release(worker)
            return
        # Even during shutdown: the kill releases the lease that requests still
        # draining may wait for. The worker skips its respawn once closing.
        self._in_background(self._replace, worker, retire_reason)

    def _in_background(self, target: Callable, worker: Worker, *args) -> None:
        """Run ``target(worker, *args)`` on a thread that shutdown waits for."""
        with self._condition:
            thread = threading.Thread(target=target, args=(worker, *args), daemon=True)
            with self._replacing_lock:
                self._replacing[thread] = worker
            try:
                thread.start()
                return
            except RuntimeError:
                with self._replacing_lock:
                    self._replacing.pop(thread, None)
        # This fallback remains tracked by the active submit.
        target(worker, *args)

    def _capacity_changed(self) -> None:
        """After a quarantine starts or lifts, or a stuck tree exits: restart the
        idle workers whose respawn was skipped, off any request's path, then
        re-serve waiters."""
        if self._closing.is_set():
            return
        for worker in self._idle.take(
            lambda w: (
                getattr(w, "_respawn_failed", False)
                and not w.parked
                and not self._leases.blocked(w.gpu_ids)
            )
        ):
            self._in_background(self._replace, worker, "dead")
        self._idle.wake()

    def _dispose(self, worker: Worker, slot: Worker, cleanup_failed: bool) -> None:
        """Kill a multi-GPU request's own worker, then free the seat it borrowed."""
        try:
            if not cleanup_failed:
                worker._kill_with_gpu_lease(self._leases)
            worker.close()
            with self._condition:
                self._transient_workers.discard(worker)
        except WorkerCleanupError:
            # Left among the transient workers, so shutdown retries its cleanup.
            self._leases.quarantine(worker.gpu_ids)
            self.begin_shutdown()
        finally:
            self._leases.abandon(worker._lease_key, worker)
            self._idle.release(slot)
            with self._replacing_lock:
                self._replacing.pop(threading.current_thread(), None)

    def _replace(self, worker: Worker, reason: str) -> None:
        try:
            worker.replace(self._leases, reason)
        except Exception as exc:
            if isinstance(exc, WorkerCleanupError):
                self._leases.quarantine(worker.gpu_ids)
                self.begin_shutdown()
            if self._closing.is_set():
                return
            # A respawn that failed leaves a dead worker; the next run revives
            # it, so unlogged this shows up only as the pool being slow.
            self._events.emit(
                "worker_replace_failed",
                level="ERROR",
                worker_id=worker.worker_id,
                gpu_id=worker.gpu_id,
                reason=reason,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            worker.request_id = None
            self._idle.release(worker)
            with self._replacing_lock:
                self._replacing.pop(threading.current_thread(), None)

    def _require_one_target(self) -> None:
        """One pool serves one target, so a client builds one library that any
        worker runs. Mixed GPUs mean two servers."""
        by_target = {}
        for worker in self._workers:
            by_target.setdefault(tuple(sorted(worker.target.items())), []).append(worker.gpu_id)
        if len(by_target) > 1:
            self.shutdown()
            grouped = "; ".join(
                f"GPU(s) {sorted(set(gpus))} are {dict(target)['arch']}"
                for target, gpus in by_target.items()
            )
            raise MixedTargets(f"a pool serves one target, but {grouped}")

    def health(self) -> dict:
        """Per-GPU lease and quarantine state, and what each worker seat is doing.

        Times are wall-clock seconds since the epoch.
        """
        _, waiting = self._idle.snapshot()
        now = time.time()
        workers = []
        for w in self._workers:
            # A failed respawn leaves a seat with no process until a request revives it.
            dead = getattr(w, "_respawn_failed", False) and w.state == "idle"
            state = "parked" if w.parked else "dead" if dead else w.state
            entry = {
                "worker_id": w.worker_id,
                "gpu_id": w.gpu_id,
                "generation": w.generation,
                "state": state,
                "state_since": w.state_since,
                "state_seconds": max(0.0, now - w.state_since),
            }
            if state in ("busy", "killing") and w.request_id is not None:
                entry["request_id"] = w.request_id
            stuck = [tree.describe() for tree in w._stuck_trees if not tree.done.is_set()]
            if stuck:
                entry["stuck_process_trees"] = stuck
            workers.append(entry)
        return {
            "queue_length": waiting,
            "target": self.target(),
            "versions": self.versions(),
            "gpus": [
                {**self._leases.describe(gpu), "lease_depth": self._leases.depth(gpu)}
                for gpu in self._gpus
            ],
            "workers": workers,
        }

    def load(self) -> dict[str, int]:
        """Read capacity and assigned/waiting request counts.

        Capacity leaves out workers being replaced and workers on a quarantined GPU.
        """
        with self._condition:
            idle_ids, waiting = self._idle.snapshot()
            with self._replacing_lock:
                replacing = {id(worker) for worker in self._replacing.values()} - idle_ids
            capacity = sum(
                id(w) not in replacing and not w.parked and not self._leases.blocked(w.gpu_ids)
                for w in self._workers
            )
            return {
                "request_capacity": 0 if self._closing.is_set() else capacity,
                "requests_in_progress": self._active,
                "requests_waiting": waiting,
            }

    def worker_status(self) -> dict[str, int]:
        """Read worker occupancy for the supervisor."""
        idle_ids, _ = self._idle.snapshot()
        return {
            "worker_count": len(self._workers),
            "busy_workers": len(self._workers) - len(idle_ids),
        }

    def target(self) -> dict[str, str]:
        """What a client must compile an uploaded library for; startup rejects a
        pool whose workers would disagree."""
        return self._workers[0].target

    def versions(self) -> dict[str, str]:
        return self._workers[0].versions

    @property
    def closing(self) -> bool:
        return self._closing.is_set()

    @property
    def active_requests(self) -> int:
        with self._condition:
            return self._active

    async def shutdown_async(self) -> None:
        # The default executor may be full of submit calls blocked on workers.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kcoral-shutdown")
        try:
            await asyncio.get_running_loop().run_in_executor(executor, self.shutdown)
        finally:
            executor.shutdown(wait=False)

    def begin_shutdown(self) -> None:
        with self._condition:
            if self._closing.is_set():
                return
            self._closing.set()
            self._idle.close()
            for worker in [*self._workers, *self._transient_workers]:
                worker.begin_shutdown()
            self._events.emit("shutdown_started", remaining=self._active)

    def shutdown(self) -> None:
        self.begin_shutdown()
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            with self._condition:
                while self._active:
                    self._condition.wait()
            with self._replacing_lock:
                replacing = list(self._replacing)
            for thread in replacing:
                thread.join()
            for worker in self._workers:
                worker.close()
            for worker in list(self._transient_workers):
                worker.close()
                self._transient_workers.remove(worker)
            self._shutdown_done = True
            self._events.emit("shutdown_complete")
