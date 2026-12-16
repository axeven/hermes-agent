"""Kill a Chromium's process group when the Hermes process that owns it dies.

Why a watcher and not ``PR_SET_PDEATHSIG``: Linux delivers the parent-death signal when the
*parent thread* exits, and Hermes runs each tool call on a short-lived worker thread
(``agent/tool_executor.py`` builds a ``DaemonThreadPoolExecutor`` per call). A Chromium whose
pdeathsig was bound to that thread would be killed at the end of its own tool call, which is
exactly the multi-call browser session this exists to protect. This watcher is a separate,
single-purpose process that polls the owning Hermes process's identity (pid + ``/proc`` start
time, so a recycled pid never counts as the owner) and SIGTERMs the Chromium's process group
once that process is gone -- SIGKILL included.

Started by ``tools/browser_launcher._spawn_watchdog`` for every browser Chromium Hermes launches,
and by ``scripts/chrome_scratch.py`` for the hand-launched headless Chrome the verification skills
use. Standard library only: it is started with ``-I -S`` so it imports nothing from Hermes and
starts in a few milliseconds.

Usage: ``python3 -I -S browser_chrome_watchdog.py <owner_pid> <owner_start> <child_pid> <child_start>``
"""

from __future__ import annotations

import os
import signal
import sys
import time

_POLL_INTERVAL_S = 0.25
_TERM_GRACE_S = 5.0
_KILL_GRACE_S = 2.0


def start_ticks(pid: int) -> int | None:
    """Field 22 of ``/proc/<pid>/stat`` (clock ticks since boot), or None when it is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            raw = fh.read()
    except OSError:
        return None
    # ``comm`` (field 2) may contain spaces and parentheses: the remaining fields start after
    # the LAST ')'.  fields[0] is field 3, so field 22 is fields[19].
    try:
        return int(raw.rsplit(b")", 1)[-1].split()[19])
    except (IndexError, ValueError):
        return None


def same_process(pid: int, ticks: int | None) -> bool:
    """``pid`` is alive AND still the process those start ticks belong to (never a recycled pid)."""
    if pid <= 0:
        return False
    current = start_ticks(pid)
    return current is not None and current == ticks


def _signal_child(pid: int, sig: int) -> None:
    """Signal the child's whole process group when it leads one, else the child alone."""
    try:
        leads_group = os.getpgid(pid) == pid
    except OSError:
        leads_group = False
    try:
        if leads_group:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except OSError:
        pass


def kill_child(pid: int, ticks: int | None) -> None:
    """Parent-first teardown of the Chromium: SIGTERM its group, wait, then SIGKILL."""
    if not same_process(pid, ticks):
        return
    _signal_child(pid, signal.SIGTERM)
    deadline = time.monotonic() + _TERM_GRACE_S
    while time.monotonic() < deadline:
        if not same_process(pid, ticks):
            return
        time.sleep(_POLL_INTERVAL_S)
    _signal_child(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    deadline = time.monotonic() + _KILL_GRACE_S
    while time.monotonic() < deadline and same_process(pid, ticks):
        time.sleep(_POLL_INTERVAL_S)


def watch(owner_pid: int, owner_ticks: int | None, child_pid: int, child_ticks: int | None) -> int:
    """Poll until either process is gone: kill the child if the owner died, else just exit."""
    while True:
        if not same_process(child_pid, child_ticks):
            return 0  # the browser exited first: nothing to clean up
        if not same_process(owner_pid, owner_ticks):
            kill_child(child_pid, child_ticks)
            return 0
        time.sleep(_POLL_INTERVAL_S)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 4:
        sys.stderr.write("usage: browser_chrome_watchdog.py <owner_pid> <owner_start> "
                         "<child_pid> <child_start>\n")
        return 2
    try:
        owner_pid, owner_ticks, child_pid, child_ticks = (int(a) for a in args)
    except ValueError:
        return 2
    if child_pid <= 1 or child_pid == os.getpid():
        return 2  # never a signal to init / ourselves
    try:
        return watch(owner_pid, owner_ticks, child_pid, child_ticks)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
