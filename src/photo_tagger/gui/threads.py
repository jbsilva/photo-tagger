# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""Start and stop the QThreads that the window's background jobs run on."""

from typing import Protocol

from loguru import logger
from PySide6.QtCore import QDeadlineTimer, QObject, QThread, SignalInstance


# Detached threads kept alive until finished, so neither Python GC nor a closing parent widget
# destroys a running QThread (which aborts the process).
_DETACHED_THREADS: set[_Reaper] = set()

# How long the app waits at exit, in all, for the detached threads to stop. A thumbnail decode or a
# model request ends within this; an ExifTool call stuck on a dead network share may never end.
EXIT_DRAIN_TIMEOUT_MS = 10_000


class Job(Protocol):
    """What a background job offers: its work, a signal that it is over, and a move to a thread."""

    @property
    def finished(self) -> SignalInstance:
        """Emitted once :meth:`run` is done."""
        ...

    def run(self) -> None:
        """Do the work, on the thread the job was moved to."""
        ...

    def moveToThread(self, thread: QThread, /) -> bool:  # noqa: N802 - Qt's own name.
        """Move the job onto *thread*, as every QObject can."""
        ...


def start_in_thread(parent: QObject, worker: Job, *, quit_when_done: bool = False) -> QThread:
    """
    Move *worker* onto a new thread that *parent* owns, start it, and return the thread.

    Connect the worker's own signals before calling this: its run() starts as soon as the thread
    does, and a signal emitted before its connection is lost. *quit_when_done* ends the thread's
    event loop when the worker finishes, for a job that nobody tears down by hand.
    """
    thread = QThread(parent)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    if quit_when_done:
        worker.finished.connect(thread.quit)
    thread.start()
    return thread


def disconnect_from(worker: QObject, receiver: QObject) -> None:
    """
    Drop every connection from *worker*'s signals to *receiver*.

    So a worker torn down late cannot call into a window that has moved on.
    """
    # PySide6 takes the receiver alone; its stubs leave that overload out.
    worker.disconnect(receiver)  # type: ignore[call-overload]


def join_thread(thread: QThread) -> None:
    """
    End *thread*'s event loop, wait for it to stop, and free it.

    For a job that has to be over before the caller goes on: a generation or a save the window is
    tearing down, whose worker stops at the next photo once asked to.
    """
    thread.quit()
    thread.wait()
    thread.deleteLater()


def release_thread(
    thread: QThread,
    *,
    timeout_ms: int,
    detached_event: str,
    level: str = "WARNING",
) -> None:
    """
    End *thread*'s event loop and free it: now if it stops within *timeout_ms*, else once it does.

    A worker inside an uninterruptible call (a batched ExifTool read, a model request) cannot be
    told to stop, and waiting it out would freeze whoever asked: a click, or the window closing. So
    a thread that is still busy is detached from its parent (setParent(None)), which logs
    *detached_event* at *level*, and is freed once it has stopped (see _Reaper). Detaching it from
    its parent prevents destroying the owning widget from destroying a still-running QThread.
    *depth* is how many frames up the code that let the thread go is, for the log record.

    Only for a thread that writes nothing: the process exits a few seconds after a detach (see
    :func:`drain_detached_threads`), and an exit in the middle of a write leaves the file half done.
    A writer is joined (see :func:`join_thread`).
    """
    thread.quit()
    if thread.wait(timeout_ms):
        thread.deleteLater()
        return
    # Detach from the widget that started it: destroying that widget while the thread still runs
    # would destroy its child QThread and abort the process.
    thread.setParent(None)
    # Logged as the caller, so the record names the code that let the thread go, not this helper.
    logger.opt(depth=1).log(level, detached_event)
    _Reaper(thread)


def drain_detached_threads(timeout_ms: int = EXIT_DRAIN_TIMEOUT_MS) -> int:
    """
    Wait at exit for the detached threads to stop, within *timeout_ms* in all; return how many run.

    Interpreter shutdown would destroy a QThread that still runs, and that aborts the process. But a
    thread inside a hung ExifTool call may never stop, and a wait with no limit kept the process
    alive after the window closed. So every wait shares one deadline, and the caller decides what to
    do with the threads that still run after it.
    """
    deadline = QDeadlineTimer(timeout_ms)
    # A copy: each reaper that frees its thread leaves the set.
    for reaper in _DETACHED_THREADS.copy():
        reaper.finish(deadline)
    return len(_DETACHED_THREADS)


class _Reaper(QObject):
    """
    Free a detached thread once it has stopped, never while it is still winding down.

    A thread emits finished before it destroys the worker that deleteLater left on it, and that
    teardown calls back into the thread's Python wrapper. With deleteLater connected straight to
    finished, the main thread could free that wrapper at the same moment, and the process crashed
    with a segmentation fault. The reaper lives on the main thread (held in ``_DETACHED_THREADS`` so
    GC cannot collect it early), so its slot runs there and can wait for the thread to exit before
    it frees it.
    """

    def __init__(self, thread: QThread) -> None:
        super().__init__(None)
        self._thread: QThread | None = thread
        _DETACHED_THREADS.add(self)
        # Connect before checking isFinished() so a thread exiting right between wait() and
        # connect() cannot strand the reaper forever.
        thread.finished.connect(self._reap)
        if thread.isFinished():
            self._reap()

    def finish(self, deadline: QDeadlineTimer) -> None:
        """At exit: free this reaper's thread if it stops before *deadline*, else leave it be."""
        thread = self._thread
        if thread is None:
            return
        thread.quit()
        if thread.wait(deadline):
            self._reap()

    def _reap(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        _DETACHED_THREADS.discard(self)
        join_thread(thread)
        self.deleteLater()
