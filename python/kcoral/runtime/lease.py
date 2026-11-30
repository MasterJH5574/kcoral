"""The GPU lease, both sides of it.

Several workers share each GPU, and a worker must hold its GPU's lease to run
GPU instructions, so no two ever touch one at the same time. :class:`LeaseClient`
is what the engine calls in the worker process; it sends messages to the parent,
where :meth:`kcoral.runtime.worker.Worker.run` answers them out of the one
:class:`GPULeases` the pool owns.

The parent arbitrates rather than the workers sharing an OS mutex: a killed
holder would leak such a mutex and deadlock its GPU for good.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:  # a type-only import: worker.py imports this module at runtime
    from kcoral.runtime.worker import Worker

LeasePolicy = Literal["fifo", "fair"]
LEASE_POLICIES: tuple[LeasePolicy, ...] = ("fifo", "fair")


class Ticket:
    """A waiter's slot, filled in by whoever gives the resource up.

    The releaser picks the slot at the head of the queue and wakes only that one,
    so order in the queue is order of service. Waking everyone to race for a
    shared condition would instead let the interpreter's scheduling decide.
    """

    __slots__ = ("event", "value")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: object | None = None


class Lease(Protocol):
    """A worker's claim on its GPU, as the engine sees it."""

    held: bool

    def acquire(self) -> None: ...
    def release(self) -> None: ...


class LeaseClient:
    """The worker process's half of the lease, over the pipe to the parent.

    ``acquire`` blocks on the grant; ``release`` does not wait for an answer, so
    handing the GPU on before a compile costs no round trip.
    """

    def __init__(self, conn) -> None:
        self._conn = conn
        self.held = False

    def acquire(self) -> None:
        if self.held:
            return
        self._conn.send({"__lease__": "acquire"})
        self._conn.recv()  # the grant; the parent sends nothing else meanwhile
        self.held = True

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        self._conn.send({"__lease__": "release"})


class NoopLease:
    """A worker-side lease for a process that has no GPU."""

    held = False

    def acquire(self) -> None:
        pass

    def release(self) -> None:
        pass


class NoopLeases:
    """Parent-side lease collection for CPU workers.

    It matches :class:`GPULeases` so worker lifecycle code can stay identical,
    while every reported lease timing remains zero.
    """

    def acquire(
        self, gpu_id: None, holder: Worker, *, cancelled=None, maintenance: bool = False
    ) -> float:
        return 0.0

    def release(self, gpu_id: None, holder: Worker) -> None:
        pass

    def abandon(self, gpu_id: None, holder: Worker) -> None:
        pass

    @contextmanager
    def initialization(self, gpu_id: None) -> Iterator[None]:
        yield

    def quarantine(self, gpu_ids: tuple[int, ...], owner: object | None = None) -> None:
        pass

    def lift_quarantine(self, owner: object) -> None:
        pass

    def blocked(self, gpu_ids: tuple[int, ...]) -> bool:
        return False

    def depth(self, gpu_id: None) -> int:
        return 0

    def request_at(self, gpu_id: None, timestamp_ns: int) -> str | None:
        return None


class GPUUnavailable(RuntimeError):
    """A device was quarantined because job cleanup could not be verified."""

    retire_reason: str | None = None  # set when the worker that met it must be replaced


@dataclass
class _LeaseRequest:
    holder: object
    ticket: Ticket
    gpu_ids: tuple[int, ...] | None = None
    count: int = 1
    client: str | None = None  # whose request; None is the default client
    maintenance: bool = False  # True: killing or starting a worker; False: serving a request


class GPULeases:
    """Shared arbitration for workers bound to one GPU or a fixed set.

    A waiting set never holds a subset. Earlier requests in grant order reserve
    their place; independent pinned-device requests can still pass one another.

    The lease policy sets the grant order. ``fifo`` grants in arrival order.
    ``fair`` takes turns between clients, so one client's long holds cannot
    queue another's short ones behind all of them: maintenance leases (killing
    or starting a worker) come first, then the client served least recently,
    each client's own requests in arrival order. A holder's client is its
    ``client`` attribute, which the pool sets per request. Under either policy
    the GPU changes hands only when its holder releases it.
    """

    def __init__(self, gpu_ids: list[int], policy: LeasePolicy = "fifo") -> None:
        if policy not in LEASE_POLICIES:
            raise ValueError(f"unknown lease policy: {policy!r}")
        self._policy = policy
        # Clients by the last grant they received, least recent first. Bounded:
        # a client forgotten here ranks as never served, which it nearly was.
        self._served: dict[str | None, None] = {}
        self._lock = threading.Lock()
        self._initializers: dict[int, deque[Ticket]] = {gpu: deque() for gpu in gpu_ids}
        # Quarantined devices, refused to every request: permanently, or for as
        # long as any owner keeps its quarantine. Values are wall-clock starts.
        self._unavailable: dict[int, float] = {}
        self._quarantines: dict[int, dict[object, float]] = {gpu: {} for gpu in gpu_ids}
        self.on_change: Callable[[], None] | None = (
            None  # called after a quarantine starts or lifts
        )
        self._holder: dict[int, object | None] = dict.fromkeys(gpu_ids)
        self._waiters: list[_LeaseRequest] = []
        self._held_since_ns: dict[int, int | None] = dict.fromkeys(gpu_ids)
        self._history: dict[int, deque[tuple[int, int, str | None]]] = {
            gpu: deque(maxlen=256) for gpu in gpu_ids
        }

    @contextmanager
    def initialization(self, gpu_id: int) -> Iterator[None]:
        """Admit initializers FIFO, one per GPU, so requests can interleave.

        Host preparation runs before this gate; GPU work still needs a lease.
        """
        ticket = Ticket()
        with self._lock:
            pending = self._initializers[gpu_id]
            pending.append(ticket)
            if len(pending) == 1:
                ticket.event.set()
        ticket.event.wait()
        try:
            yield
        finally:
            with self._lock:
                pending = self._initializers[gpu_id]
                assert pending.popleft() is ticket
                if pending:
                    pending[0].event.set()

    def acquire(
        self,
        gpu_id: int | tuple[int, ...],
        holder: Worker,
        *,
        cancelled: threading.Event | None = None,
        maintenance: bool = False,
    ) -> float | None:
        """Wait for the device(s); returns the wait in ms, or None once ``cancelled``.

        ``fair`` grants ``maintenance`` leases first without counting them as
        any client's turn; ``fifo`` ignores the flag.
        """
        devices = (gpu_id,) if isinstance(gpu_id, int) else gpu_id
        with self._lock:
            if all(self._holder[gpu] is holder for gpu in devices):
                return 0.0
        request = _LeaseRequest(
            holder, Ticket(), devices, client=_client_of(holder), maintenance=maintenance
        )
        result = self._acquire(request, cancelled)
        return None if result is None else result[1]

    def acquire_count(
        self, count: int, holder: object, *, cancelled: threading.Event | None = None
    ) -> tuple[tuple[int, ...], float] | None:
        """Wait for any complete set; cancellation removes the whole request."""
        if not 1 <= count <= len(self._holder):
            raise ValueError("GPU count exceeds this server's capacity")
        request = _LeaseRequest(holder, Ticket(), count=count, client=_client_of(holder))
        return self._acquire(request, cancelled)

    def _acquire(
        self, request: _LeaseRequest, cancelled: threading.Event | None = None
    ) -> tuple[tuple[int, ...], float] | None:
        started = time.monotonic()
        with self._lock:
            self._waiters.append(request)
            self._dispatch_locked()
        while not request.ticket.event.wait(0.1):
            if cancelled is not None and cancelled.is_set():
                with self._lock:
                    if request in self._waiters:
                        self._waiters.remove(request)
                        self._dispatch_locked()
                        return None
                    # A grant won the race; the caller will release it normally.
                    break
        if isinstance(request.ticket.value, GPUUnavailable):
            raise request.ticket.value
        return request.ticket.value, (time.monotonic() - started) * 1000

    def quarantine(self, gpu_ids: tuple[int, ...], owner: object | None = None) -> None:
        """Refuse the devices to waiters and new requests. Without an ``owner`` this
        is permanent; otherwise it lasts until :meth:`lift_quarantine` with ``owner``."""
        with self._lock:
            for gpu in gpu_ids:
                if owner is None:
                    self._unavailable.setdefault(gpu, time.time())
                else:
                    self._quarantines[gpu].setdefault(owner, time.time())
            self._dispatch_locked()
        if self.on_change is not None:
            self.on_change()

    def lift_quarantine(self, owner: object) -> None:
        with self._lock:
            lifted = [gpu for gpu, owners in self._quarantines.items() if owners.pop(owner, None)]
            self._dispatch_locked()
        if lifted and self.on_change is not None:
            self.on_change()

    def blocked(self, gpu_ids: tuple[int, ...]) -> bool:
        """Whether any of the devices is quarantined."""
        with self._lock:
            return any(self._blocked_locked(gpu) for gpu in gpu_ids)

    def _blocked_locked(self, gpu: int) -> bool:
        return gpu in self._unavailable or bool(self._quarantines[gpu])

    def release(self, gpu_id: int | tuple[int, ...], holder: Worker) -> None:
        self.release_many((gpu_id,) if isinstance(gpu_id, int) else gpu_id, holder)

    def release_many(self, gpu_ids: tuple[int, ...], holder: object) -> None:
        with self._lock:
            for gpu in gpu_ids:
                if self._holder[gpu] is holder:  # a quarantine still refuses new grants
                    since = self._held_since_ns[gpu]
                    if since is not None:
                        self._history[gpu].append((since, time.monotonic_ns(), _request_of(holder)))
                    self._holder[gpu] = None
                    self._held_since_ns[gpu] = None
            self._dispatch_locked()

    def abandon(self, gpu_id: int | tuple[int, ...], holder: Worker) -> None:
        with self._lock:
            self._waiters = [entry for entry in self._waiters if entry.holder is not holder]
        self.release(gpu_id, holder)

    def _dispatch_locked(self) -> None:
        # One grant per pass, so the fair order is recomputed after each grant.
        # Under fifo the order never changes and this equals one full pass.
        while self._grant_next_locked():
            pass

    def _grant_next_locked(self) -> bool:
        blocked: set[int] = set()
        usable = [gpu for gpu in self._holder if not self._blocked_locked(gpu)]
        for entry in self._grant_order_locked():
            if (
                entry.gpu_ids is not None and any(map(self._blocked_locked, entry.gpu_ids))
            ) or entry.count > len(usable):
                self._waiters.remove(entry)
                entry.ticket.value = GPUUnavailable(
                    "device quarantined: a killed worker's cleanup is unconfirmed"
                )
                entry.ticket.event.set()
                continue
            if entry.gpu_ids is None:
                available = tuple(
                    gpu for gpu in usable if self._holder[gpu] is None and gpu not in blocked
                )
                if len(available) < entry.count:
                    # Let active users drain instead of starving a large job.
                    blocked.update(self._holder)
                    continue
                chosen = available[: entry.count]
            else:
                chosen = entry.gpu_ids
                if any(gpu in blocked or self._holder[gpu] is not None for gpu in chosen):
                    blocked.update(chosen)
                    continue
            for gpu in chosen:
                self._holder[gpu] = entry.holder
                self._held_since_ns[gpu] = time.monotonic_ns()
            self._waiters.remove(entry)
            if not entry.maintenance:
                self._served.pop(entry.client, None)
                self._served[entry.client] = None
                if len(self._served) > _REMEMBERED_CLIENTS:
                    del self._served[next(iter(self._served))]
            entry.ticket.value = chosen
            entry.ticket.event.set()
            return True
        return False

    def _grant_order_locked(self) -> list[_LeaseRequest]:
        if self._policy == "fifo":
            return list(self._waiters)
        maintenance = [entry for entry in self._waiters if entry.maintenance]
        by_client: dict[str | None, list[_LeaseRequest]] = {}
        for entry in self._waiters:
            if not entry.maintenance:
                by_client.setdefault(entry.client, []).append(entry)
        rank = {client: position for position, client in enumerate(self._served)}
        # Stable: clients never served keep the order of their first request.
        clients = sorted(by_client, key=lambda client: rank.get(client, -1))
        return maintenance + [entry for client in clients for entry in by_client[client]]

    def depth(self, gpu_id: int) -> int:
        with self._lock:
            return sum(
                entry.gpu_ids is None or gpu_id in entry.gpu_ids for entry in self._waiters
            ) + (self._holder[gpu_id] is not None)

    def describe(self, gpu_id: int) -> dict[str, object]:
        """The device's lease queue, holder and quarantine, for health reports."""
        with self._lock:
            holder = self._holder[gpu_id]
            starts = list(self._quarantines[gpu_id].values())
            if gpu_id in self._unavailable:
                starts.append(self._unavailable[gpu_id])
            return {
                "gpu_id": gpu_id,
                "lease_holder": getattr(holder, "worker_id", None) if holder else None,
                "quarantined": (
                    "permanent"
                    if gpu_id in self._unavailable
                    else "stuck_process"
                    if starts
                    else None
                ),
                "quarantined_since": min(starts) if starts else None,
            }

    def request_at(self, gpu_id: int, timestamp_ns: int) -> str | None:
        with self._lock:
            holder, since = self._holder[gpu_id], self._held_since_ns[gpu_id]
            if holder is not None and since is not None and since <= timestamp_ns:
                return _request_of(holder)
            for started, ended, request_id in reversed(self._history[gpu_id]):
                if started <= timestamp_ns <= ended:
                    return request_id
            return None


_REMEMBERED_CLIENTS = 1024


def _request_of(holder: Worker) -> str | None:
    return getattr(holder, "request_id", None)


def _client_of(holder: object) -> str | None:
    return getattr(holder, "client", None)
