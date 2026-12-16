"""Reap hand-launched headless Chromium left behind under a Hermes profile's ``cache/scratch``.

Two kinds of Chromium run on this box. ``tools/browser_launcher`` owns the one ``browser_exec``
drives: it writes a launch record, leases it, stops it parent-first at teardown and reaps a crashed
owner's browser from the record (pid + start time + ``--user-data-dir`` argv). The other kind has no
owner at all: a skill's verification recipe (``google-chrome --headless=new
--remote-debugging-port=9223 --user-data-dir=chrome-9223 &``) launched from an agent terminal, whose
shell exits immediately. That one reparents to ``systemd --user`` and keeps a ~170 MB profile dir
until a human notices. ``tools/browser_chrome_watchdog`` now prevents the next one from outliving its
owner; this module cleans up the ones already loose (and any future launch that bypasses the
watchdog, e.g. a process started before this shipped).

A Chrome is reaped only when ALL of these hold, so in-flight work is never touched:

* its ``--user-data-dir`` resolves inside a ``<hermes home>/cache/scratch`` of a profile on this
  machine (a browser on a real profile, a project dir, or a launcher profile is out of scope);
* it runs ``--headless`` with an explicit ``--remote-debugging-port`` (a port-0 browser cannot prove
  nobody is driving it);
* nothing holds an ESTABLISHED connection to that debugging port (a live CDP controller);
* its parent is gone -- reparented to init/``systemd --user`` -- rather than a live process;
* it is older than the grace period, so a launch that has only just reparented (its CDP client is
  still connecting) is left alone until the next pass.

Stale profile dirs named ``chrome-<port>`` (with no live Chromium on them) are removed too, in the
same pass, so the 1.1 GB of leftovers shrinks even when the process is already gone.

Entry points: ``browser_use_cli.browser_exec`` (before it routes a call), the browser janitor /
atexit sweep (``browser_session_lifecycle.reap_orphaned_browser_sessions``), and::

    python -m tools.browser_scratch_reaper [--dry-run] [--grace-seconds N] [--json]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# A browser started seconds ago has not had its CDP client connect yet, and its launching shell may
# already be gone (that is how the leaks happen): give it time to be driven before judging it idle.
DEFAULT_GRACE_S = 300.0
_GRACE_ENV = "HERMES_SCRATCH_CHROME_GRACE_S"
_TERM_WAIT_S = 10.0
_POLL_S = 0.1
# Directory names these recipes create: chrome-<debugging port>, sometimes with a size suffix
# (chrome-9326-390 in the batch this module was written for).
_PROFILE_DIR_RE = re.compile(r"^chrome-[0-9]+(?:-[0-9]+)*$")
# Files marking a directory as a Chromium profile rather than a look-alike.
_PROFILE_MARKERS = ("Local State", "Preferences", "Default")
# Process names that only exist to adopt orphans: a Chrome whose parent is one of these has no owner.
_ADOPTING_PARENTS = {"init", "systemd", "tini", "s6-svscan", "dumb-init"}


@dataclass(frozen=True)
class ScratchChrome:
    """A headless Chromium whose profile dir lives under a Hermes scratch root."""

    pid: int
    ppid: int
    start_time: Optional[int]
    created: float
    user_data_dir: str
    debug_port: int


@dataclass
class ReapReport:
    """What one sweep did (or, with ``dry_run``, would have done)."""

    reaped: list[dict] = field(default_factory=list)
    kept: list[dict] = field(default_factory=list)
    removed_dirs: list[str] = field(default_factory=list)
    freed_bytes: int = 0
    dry_run: bool = False

    @property
    def reaped_count(self) -> int:
        return len(self.reaped)

    def as_dict(self) -> dict:
        return {"reaped": self.reaped, "kept": self.kept, "removed_dirs": self.removed_dirs,
                "freed_bytes": self.freed_bytes, "dry_run": self.dry_run}


# ── Scratch roots ────────────────────────────────────────────────────────────────────────────────────

def _profile_homes(homes: Iterable[str] = ()) -> set[Path]:
    """Every Hermes home this sweep considers: the running one, ``homes``, and the profiles beside them."""
    from hermes_constants import get_hermes_home, hermes_home_key

    raw = [str(get_hermes_home()), *(str(h) for h in homes if h)]
    out: set[Path] = set()
    for value in raw:
        home = Path(value).expanduser()
        if not home.is_absolute():
            continue
        out.add(home)
        if home.parent.name == "profiles":  # <root>/profiles/<name> -> <root> sees every sibling profile
            out.add(home.parent.parent)
    return {Path(hermes_home_key(home)) for home in out}


def scratch_roots(homes: Iterable[str] = ()) -> list[Path]:
    """The ``cache/scratch`` dirs of every profile home on this machine (absolute, resolved).

    A Hermes root (``<root>/profiles/<name>``) contributes its own ``cache/scratch`` (the TMPDIR most
    profiles share) plus each profile's, so a sweep started from one profile still sees a leaked
    Chrome another profile left behind -- which is how this module's first real batch was found.
    """
    roots: set[Path] = set()

    def _add(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved.is_dir():
            roots.add(resolved)

    for home in _profile_homes(homes):
        _add(home / "cache" / "scratch")
        profiles = home / "profiles"
        if not profiles.is_dir():
            continue
        try:
            children = list(profiles.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir():
                _add(child / "cache" / "scratch")
    return sorted(roots)


def _under(path: Path, roots: Iterable[Path]) -> bool:
    """``path`` is strictly inside one of ``roots`` (never the root itself)."""
    for root in roots:
        try:
            if path != root and path.is_relative_to(root):
                return True
        except (OSError, ValueError):
            continue
    return False


# ── Discovery ────────────────────────────────────────────────────────────────────────────────────────

def _arg_value(cmdline: list[str], prefix: str) -> Optional[str]:
    for token in cmdline:
        if token.startswith(prefix):
            return token[len(prefix):]
    return None


def _is_headless(cmdline: list[str]) -> bool:
    return any(token == "--headless" or token.startswith("--headless=") for token in cmdline)


def _debug_port(cmdline: list[str]) -> Optional[int]:
    value = _arg_value(cmdline, "--remote-debugging-port=")
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _scan(roots: list[Path]) -> tuple[list[ScratchChrome], set[str]]:
    """``(candidates, live_profile_dirs)`` for every Chromium on this machine touching a scratch root."""
    import psutil

    candidates: list[ScratchChrome] = []
    live_dirs: set[str] = set()
    for proc in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        try:
            info = proc.info
            cmdline = info.get("cmdline") or []
            user_data_dir = _arg_value(cmdline, "--user-data-dir=")
        except (psutil.Error, OSError):
            continue
        if not user_data_dir:
            continue
        try:
            real = str(Path(user_data_dir).expanduser().resolve())
        except OSError:
            continue
        if not _under(Path(real), roots):
            continue
        live_dirs.add(real)  # ANY browser on this dir (headed, helper, no port) blocks cleanup
        if any(token.startswith("--type=") for token in cmdline):
            continue  # a Chromium helper (renderer, gpu, zygote): its main process owns it
        if not _is_headless(cmdline):
            continue
        port = _debug_port(cmdline)
        if not port or port < 0:
            continue  # no explicit port: nobody can prove the browser is idle
        from gateway.status import get_process_start_time
        candidates.append(ScratchChrome(
            pid=int(info["pid"]), ppid=int(info.get("ppid") or 0),
            start_time=get_process_start_time(int(info["pid"])),
            created=float(info.get("create_time") or 0.0),
            user_data_dir=real, debug_port=port,
        ))
    return candidates, live_dirs


# ── "Is anyone driving it?" ──────────────────────────────────────────────────────────────────────────

def _established_local_ports() -> Optional[set[int]]:
    """Local ports of every ESTABLISHED TCP connection here, or None when the table cannot be read."""
    ports: set[int] = set()
    read_ok = False
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table, encoding="utf-8") as fh:
                read_ok = True
                next(fh, None)  # header
                for line in fh:
                    fields = line.split()
                    if len(fields) < 4 or fields[3] != "01":  # 01 = TCP_ESTABLISHED
                        continue
                    _, _, port_hex = fields[1].rpartition(":")
                    try:
                        ports.add(int(port_hex, 16))
                    except ValueError:
                        continue
        except OSError:
            continue
    if read_ok:
        return ports
    try:  # no /proc/net/tcp (macOS/Windows, or a hardened kernel): ask psutil
        import psutil
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status == "ESTABLISHED" and conn.laddr:
                ports.add(int(conn.laddr.port))
        return ports
    except Exception:  # health: allow BLE001 -- unknown, which must never read as "nobody attached"
        logger.debug("scratch reaper: TCP table unavailable", exc_info=True)
        return None


def _controller_connected(port: int, established: Optional[set[int]] = None) -> bool:
    """A live CDP client (the harness daemon, a skill's websocket) is attached to ``port``.

    ``None`` means the question could not be answered; that counts as attached -- a browser is only
    reaped when we can PROVE nobody is driving it.
    """
    if established is None:
        established = _established_local_ports()
        if established is None:
            return True
    return port in established


def _owner_alive(ppid: int) -> bool:
    """A real, still-running process launched this Chrome (only init/``systemd --user`` means orphaned)."""
    if ppid <= 1:
        return False
    try:
        import psutil
        parent = psutil.Process(ppid)
        name = (parent.name() or "").strip().lower()
    except Exception:  # health: allow BLE001 -- unreadable parent means "cannot prove an owner"
        return False
    return name not in _ADOPTING_PARENTS


def _same_process(pid: int, start_time: Optional[int]) -> bool:
    from gateway.status import get_process_start_time
    if pid <= 0 or start_time is None:
        return False
    return get_process_start_time(pid) == start_time


# ── Killing + dir cleanup ───────────────────────────────────────────────────────────────────────────

def _terminate(chrome: ScratchChrome) -> bool:
    """Parent-first SIGTERM of the browser tree (never its helpers first), SIGKILL as a last resort."""
    from tools.process_registry import ProcessRegistry

    if not _same_process(chrome.pid, chrome.start_time):
        return False
    ProcessRegistry._terminate_host_pid(chrome.pid, chrome.start_time)
    deadline = time.monotonic() + _TERM_WAIT_S
    while time.monotonic() < deadline:
        if not _same_process(chrome.pid, chrome.start_time):
            return True
        time.sleep(_POLL_S)
    try:
        os.kill(chrome.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except OSError:
        return not _same_process(chrome.pid, chrome.start_time)
    time.sleep(_POLL_S)
    return not _same_process(chrome.pid, chrome.start_time)


def _looks_like_chrome_profile(path: Path) -> bool:
    return any((path / marker).exists() for marker in _PROFILE_MARKERS)


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


def _stale_profile_dirs(roots: list[Path], live_dirs: set[str], grace_s: float) -> list[Path]:
    """``chrome-<port>`` profile dirs under a scratch root with no live browser on them."""
    stale: list[Path] = []
    now = time.time()
    for root in roots:
        for entry in _dir_candidates(root):
            try:
                if entry.is_symlink() or not entry.is_dir():
                    continue
                if not _PROFILE_DIR_RE.match(entry.name):
                    continue
                real = str(entry.resolve())
            except OSError:
                continue
            if real in live_dirs or not _looks_like_chrome_profile(entry):
                continue
            try:
                if now - entry.stat().st_mtime < grace_s:
                    continue  # just written: a launch may still be starting
            except OSError:
                continue
            stale.append(entry)
    return stale


def _drop_empty_run_dirs(roots: list[Path]) -> None:
    """Remove the emptied per-run parents ``scripts/chrome_scratch.py`` creates (a SIGKILL leaves them)."""
    for root in roots:
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.name.startswith("chrome-scratch-") or entry.is_symlink():
                continue
            try:
                os.rmdir(entry)  # only succeeds when empty: a live run still holds its profile
            except OSError:
                continue


def _dir_candidates(root: Path) -> list[Path]:
    """``root``'s own dirs, plus one level down: a task workspace (``scratch/shapes/chrome-9231``)."""
    out: list[Path] = []
    try:
        children = list(root.iterdir())
    except OSError:
        return out
    for child in children:
        out.append(child)
        try:
            if child.is_dir() and not child.is_symlink():
                out.extend(grandchild for grandchild in child.iterdir()
                           if _PROFILE_DIR_RE.match(grandchild.name))
        except OSError:
            continue
    return out


# ── Sweep ───────────────────────────────────────────────────────────────────────────────────────────

def _resolve_grace(grace_s: Optional[float]) -> float:
    if grace_s is not None:
        return max(0.0, float(grace_s))
    raw = os.environ.get(_GRACE_ENV, "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_GRACE_S
    except ValueError:
        return DEFAULT_GRACE_S


def reap_scratch_chromium(homes: Iterable[str] = (), *, grace_s: Optional[float] = None,
                          dry_run: bool = False, remove_dirs: bool = True) -> ReapReport:
    """One sweep. Safe to call often: every candidate is proven idle and ownerless first."""
    report = ReapReport(dry_run=dry_run)
    grace = _resolve_grace(grace_s)
    roots = scratch_roots(homes)
    if not roots:
        return report
    candidates, live_dirs = _scan(roots)
    established = _established_local_ports()
    now = time.time()
    for chrome in candidates:
        if not _same_process(chrome.pid, chrome.start_time):
            report.kept.append({"pid": chrome.pid, "reason": "gone"})
            continue
        if _owner_alive(chrome.ppid):
            report.kept.append({"pid": chrome.pid, "reason": "owner alive", "ppid": chrome.ppid})
            continue
        if established is None:
            report.kept.append({"pid": chrome.pid, "reason": "cannot verify controllers"})
            continue
        if _controller_connected(chrome.debug_port, established):
            report.kept.append({"pid": chrome.pid, "reason": "controller attached",
                                "port": chrome.debug_port})
            continue
        age = now - chrome.created if chrome.created else grace
        if age < grace:
            report.kept.append({"pid": chrome.pid, "reason": "inside grace period",
                                "age_s": round(age)})
            continue
        entry = {"pid": chrome.pid, "port": chrome.debug_port, "age_s": round(age),
                 "user_data_dir": chrome.user_data_dir}
        if dry_run:
            report.reaped.append({**entry, "would_kill": True})
            continue
        if _terminate(chrome):
            report.reaped.append(entry)
            logger.info("scratch reaper: stopped unused headless Chromium pid %s (port %s, %s)",
                        chrome.pid, chrome.debug_port, chrome.user_data_dir)
            live_dirs.discard(chrome.user_data_dir)
        else:
            report.kept.append({"pid": chrome.pid, "reason": "terminate failed"})
    if remove_dirs:
        for path in _stale_profile_dirs(roots, live_dirs, grace):
            size = _dir_bytes(path)
            if not dry_run:
                shutil.rmtree(path, ignore_errors=True)
            report.removed_dirs.append(str(path))
            report.freed_bytes += size
            if not dry_run:
                logger.info("scratch reaper: removed stale browser profile %s (%.0f MB)",
                            path, size / 1_048_576)
        if not dry_run:
            _drop_empty_run_dirs(roots)
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reap unused headless Chromium under Hermes scratch dirs.")
    parser.add_argument("--dry-run", action="store_true", help="report what would be reaped, change nothing")
    parser.add_argument("--grace-seconds", type=float, default=None,
                        help=f"minimum browser age before it may be reaped (default {DEFAULT_GRACE_S:g}s; "
                             f"env {_GRACE_ENV})")
    parser.add_argument("--home", action="append", default=[], help="an extra Hermes home to sweep")
    parser.add_argument("--no-dirs", action="store_true", help="only stop processes, leave profile dirs")
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = reap_scratch_chromium(args.home, grace_s=args.grace_seconds, dry_run=args.dry_run,
                                   remove_dirs=not args.no_dirs)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
        return 0
    print(f"scratch roots: {', '.join(str(r) for r in scratch_roots(args.home))}")
    for entry in report.reaped:
        print(f"  {'would reap' if report.dry_run else 'reaped'} pid {entry['pid']} "
              f"port {entry['port']} age {entry['age_s']}s  {entry['user_data_dir']}")
    for entry in report.kept:
        print(f"  kept pid {entry['pid']}: {entry['reason']}")
    for path in report.removed_dirs:
        print(f"  {'would remove' if report.dry_run else 'removed'} dir {path}")
    print(f"{len(report.reaped)} reaped, {len(report.kept)} kept, {len(report.removed_dirs)} dirs, "
          f"{report.freed_bytes / 1_048_576:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
