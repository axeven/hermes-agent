#!/usr/bin/env python3
"""Run a headless Chrome for exactly as long as one command needs it, then stop it.

Every "check the page at 127.0.0.1:8771" recipe used to launch Chrome itself::

    google-chrome --headless=new --remote-debugging-port=9223 --user-data-dir=chrome-9223 &

That `&` is the leak. The shell exits, Chrome reparents to ``systemd --user``, and a ~170 MB
profile dir and a headless browser stay behind for hours -- 6 of them, 1.5 GB, on 2026-12-05.
This wrapper owns the browser instead::

    chrome_scratch.py --port 9223 -- node probe.js        # or -- python3 probe.py
    chrome_scratch.py --port 9223 --url http://127.0.0.1:8771/   # hold until Ctrl-C

Guarantees, all exercised by the card that added it:

* teardown is in a ``finally`` and in a SIGTERM/SIGINT handler: the command ends -> the whole
  Chrome tree is SIGTERMed (parent first), waited for, then SIGKILLed;
* a watcher process (``tools/browser_chrome_watchdog.py``) is started alongside: if THIS script is
  SIGKILLed, Chrome still dies within a second;
* the profile dir is a fresh one under ``cache/scratch`` (``--profile-dir`` to override) and is
  deleted on exit; while the command runs, the dir belongs to a live process, so the scratch
  reaper (``tools/browser_scratch_reaper.py``) leaves it alone;
* the port is passed through as ``CHROME_DEBUG_PORT`` (and ``CHROME_PROFILE_DIR``), so the command
  needs no hard-coded port.

The child command is exec'd in its own process group so a timeout kills its whole tree too.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

_READY_TIMEOUT_S = 45.0
_TERM_GRACE_S = 5.0
_BASE_FLAGS = ("--headless=new", "--no-first-run", "--no-default-browser-check",
               "--disable-background-networking", "--disable-component-update", "--disable-default-apps",
               "--disable-sync", "--disable-gpu", "--disable-dev-shm-usage")


def _chromium() -> str | None:
    explicit = os.environ.get("CHROME_BIN", "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else shutil.which(explicit)
    for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    for path in ("/opt/google/chrome/chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"):
        if os.path.isfile(path):
            return path
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _scratch_root() -> Path:
    for key in ("HERMES_SCRATCH_DIR", "TMPDIR"):
        value = os.environ.get(key, "").strip()
        if value and os.path.isdir(value):
            return Path(value)
    return Path(tempfile.gettempdir())


def _ready(port: int, deadline: float) -> bool:
    url = f"http://127.0.0.1:{port}/json/version"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return True
        except Exception:  # health: allow BLE001 -- not up yet is the normal case here
            pass
        time.sleep(0.1)
    return False


def _signal_tree(pid: int, sig: int) -> None:
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except OSError:
        pass


def stop_chrome(proc: subprocess.Popen) -> None:
    """Parent-first: SIGTERM the browser, wait for it to reap its own helpers, then SIGKILL."""
    if proc.poll() is not None:
        return
    _signal_tree(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=_TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        _signal_tree(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _start_watchdog(chrome_pid: int) -> subprocess.Popen | None:
    """Kill Chrome if this wrapper dies without a chance to clean up (SIGKILL)."""
    if not sys.platform.startswith("linux"):
        return None
    script = Path(__file__).resolve().parent.parent / "tools" / "browser_chrome_watchdog.py"
    if not script.is_file():
        return None
    try:
        sys.path.insert(0, str(script.parent.parent))
        from tools.browser_chrome_watchdog import start_ticks
        me, mine, child = os.getpid(), start_ticks(os.getpid()), start_ticks(chrome_pid)
        if mine is None or child is None:
            return None
        return subprocess.Popen([sys.executable, "-I", "-S", str(script), str(me), str(mine),
                                 str(chrome_pid), str(child)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, subprocess.SubprocessError, ImportError):
        return None


def run(port: int, url: str, profile_dir: Path, command: list[str],
        run_dir: Path | None = None, extra_args: list[str] | None = None) -> int:
    executable = _chromium()
    if not executable:
        sys.stderr.write("chrome_scratch: no Chrome/Chromium found (set CHROME_BIN)\n")
        return 2
    profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    argv = [executable, f"--remote-debugging-port={port}", f"--user-data-dir={profile_dir}",
            *_BASE_FLAGS, *(extra_args or ()), url]
    env = {**os.environ, "CHROME_DEBUG_PORT": str(port), "CHROME_PROFILE_DIR": str(profile_dir)}
    child_env = {k: v for k, v in env.items() if k not in {"HERMES_SESSION_ID"}}
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=child_env, start_new_session=True)
    watchdog = _start_watchdog(proc.pid)
    try:
        if not _ready(port, time.monotonic() + _READY_TIMEOUT_S):
            sys.stderr.write(f"chrome_scratch: Chrome on port {port} never answered /json/version\n")
            return 1
        sys.stderr.write(f"chrome_scratch: chrome pid={proc.pid} port={port} profile={profile_dir}\n")
        if not command:
            while proc.poll() is None:
                time.sleep(0.2)  # hold until Ctrl-C / SIGTERM; the browser is being used by a human
            return proc.returncode or 0
        code = subprocess.run(command, env=env, check=False).returncode
        return code
    finally:
        stop_chrome(proc)
        if watchdog is not None:
            try:
                watchdog.wait(timeout=5)
            except subprocess.TimeoutExpired:
                watchdog.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)  # the per-run parent this script created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded headless Chrome for one verification command.")
    parser.add_argument("--port", type=int, default=0, help="CDP port (default: a free one)")
    parser.add_argument("--url", default="about:blank", help="first page to open")
    parser.add_argument("--profile-dir", default=None, help="profile dir (default: fresh dir under scratch)")
    parser.add_argument("--chrome-arg", action="append", default=[], dest="chrome_args",
                        help="extra Chrome flag, repeatable (e.g. --chrome-arg=--autoplay-policy=no-user-gesture-required)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="command to run while Chrome is up; omit to hold until Ctrl-C")
    args = parser.parse_args(argv)
    command = [token for token in args.command if token != "--"]
    port = args.port or _free_port()
    run_dir = None
    if args.profile_dir:
        profile_dir = Path(args.profile_dir).expanduser()
    else:
        run_dir = Path(tempfile.mkdtemp(prefix="chrome-scratch-", dir=_scratch_root()))
        profile_dir = run_dir / f"chrome-{port}"  # the name the scratch reaper recognizes

    def _stop(_signum, _frame):
        raise SystemExit(130)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except (OSError, ValueError):
            pass
    return run(port, args.url, profile_dir, command, run_dir, args.chrome_args)


if __name__ == "__main__":
    raise SystemExit(main())
