"""Tests for the owner watchdog (``tools/browser_chrome_watchdog``).

The watchdog is what makes an orphaned Chromium impossible: when the Hermes process that owns a
browser is SIGKILLed, this process notices (pid + ``/proc`` start time) and tears the browser down.
These tests use ``sleep`` as the child so no real browser is needed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest

from tools import browser_chrome_watchdog as wd


def _dead_pid() -> int:
    """A pid that was just used and exited: alive nowhere, and never this test process."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


class StartTicksTest(unittest.TestCase):
    def test_live_process_has_ticks_and_dies_with_them(self):
        self.assertIsNotNone(wd.start_ticks(os.getpid()))
        dead = _dead_pid()
        self.assertIsNone(wd.start_ticks(dead))
        self.assertFalse(wd.same_process(dead, 1))

    def test_same_process_requires_matching_start_time(self):
        mine = wd.start_ticks(os.getpid())
        self.assertTrue(wd.same_process(os.getpid(), mine))
        self.assertFalse(wd.same_process(os.getpid(), mine + 1), "a recycled/other process is not ours")
        self.assertFalse(wd.same_process(0, mine))
        self.assertFalse(wd.same_process(os.getpid(), None))


class KillTest(unittest.TestCase):
    def test_kill_child_takes_the_whole_tree(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
        ticks = wd.start_ticks(child.pid)
        self.addCleanup(lambda: child.poll() is None and child.kill())
        wd.kill_child(child.pid, ticks)
        self.assertIsNotNone(child.wait(timeout=10), "the child must exit on its own")
        self.assertIsNone(wd.start_ticks(child.pid), "and be gone, not left running")

    def test_kill_child_refuses_a_recycled_pid(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
        self.addCleanup(lambda: (child.kill(), child.wait()))
        ticks = wd.start_ticks(child.pid)
        wd.kill_child(child.pid, (ticks or 0) + 1)
        self.assertIsNotNone(wd.start_ticks(child.pid), "wrong start time: never signalled")

    def test_watch_kills_the_child_when_the_owner_is_already_gone(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
        self.addCleanup(lambda: (child.kill(), child.wait()))
        started = time.monotonic()
        wd.watch(_dead_pid(), 1, child.pid, wd.start_ticks(child.pid))
        child.wait(timeout=10)
        self.assertIsNone(wd.start_ticks(child.pid))
        self.assertLess(time.monotonic() - started, 15)


if __name__ == "__main__":
    unittest.main()
