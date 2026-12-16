"""Tests for the hand-launched-Chrome reaper (``tools/browser_scratch_reaper``).

Hermetic: no real Chrome. The behavioural proof (a real browser launched, orphaned and reaped) is the
reproduction script next to the card; these cover the decision rules that keep in-flight browsers alive.

Runs under pytest and under ``python -m unittest`` (this checkout has no pytest installed).
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tools import browser_scratch_reaper as reaper


def _root(tmp: str) -> Path:
    root = Path(tmp) / ".hermes"
    (root / "cache" / "scratch").mkdir(parents=True, exist_ok=True)  # the TMPDIR most profiles share
    return root


def _home(root: Path, name: str = "hustle") -> Path:
    home = root / "profiles" / name
    (home / "cache" / "scratch").mkdir(parents=True, exist_ok=True)
    return home


def _chrome_dir(parent: Path, port: int = 9223, *, age_s: float = 7200.0,
                profile: bool = True) -> Path:
    path = parent / f"chrome-{port}"
    path.mkdir(parents=True, exist_ok=True)
    if profile:
        (path / "Local State").write_text("{}", encoding="utf-8")
        (path / "Default").mkdir(exist_ok=True)
    old = time.time() - age_s
    os.utime(path, (old, old))
    return path


class ScratchRootsTest(unittest.TestCase):
    def test_root_and_its_profiles_are_all_swept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _root(tmp)
            mine = _home(root, "hustle")
            other = _home(root, "coder")
            roots = reaper.scratch_roots([str(mine)])
            self.assertIn((mine / "cache" / "scratch").resolve(), roots)
            self.assertIn((other / "cache" / "scratch").resolve(), roots)
            self.assertIn((root / "cache" / "scratch").resolve(), roots)

    def test_under_is_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            child = root / "shapes" / "chrome-1"
            child.mkdir(parents=True)
            self.assertTrue(reaper._under(child, [root]))
            self.assertFalse(reaper._under(root, [root]))  # the root itself is never a browser dir


class ActivityRulesTest(unittest.TestCase):
    def test_established_connection_counts_as_a_controller(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            client.connect(("127.0.0.1", port))
            accepted, _ = server.accept()
            try:
                established = reaper._established_local_ports() or set()
                self.assertIn(port, established)
                self.assertTrue(reaper._controller_connected(port))
                self.assertFalse(reaper._controller_connected(port, set()))
            finally:
                accepted.close()
        finally:
            client.close()
            server.close()
        self.assertFalse(reaper._controller_connected(port, set()))

    def test_unknown_connection_table_counts_as_controlled(self):
        with mock.patch.object(reaper, "_established_local_ports", return_value=None):
            self.assertTrue(reaper._controller_connected(9223), "never reap what we cannot prove idle")

    def test_owner_alive_only_for_a_real_parent(self):
        self.assertFalse(reaper._owner_alive(1))
        self.assertFalse(reaper._owner_alive(0))
        self.assertTrue(reaper._owner_alive(os.getpid()))
        with mock.patch("psutil.Process", side_effect=Exception("gone")):
            self.assertFalse(reaper._owner_alive(424242))


class StaleDirTest(unittest.TestCase):
    def test_only_old_chrome_profile_dirs_are_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "shapes").mkdir()
            stale = _chrome_dir(root, 9223)
            nested = _chrome_dir(root / "shapes", 9224)
            suffixed = _chrome_dir(root / "shapes", 9326)
            suffixed.rename(root / "shapes" / "chrome-9326-390")
            fresh = _chrome_dir(root, 9225, age_s=5)
            not_a_profile = _chrome_dir(root, 9226, profile=False)
            live = _chrome_dir(root, 9227)
            found = reaper._stale_profile_dirs([root], {str(live.resolve())}, grace_s=300)
            self.assertIn(stale, found)
            self.assertIn(nested, found)
            self.assertIn(root / "shapes" / "chrome-9326-390", found, "size-suffixed recipe dirs count too")
            self.assertNotIn(fresh, found, "a browser that just started must not be pulled")
            self.assertNotIn(live, found, "a Chromium is running on it")
            self.assertNotIn(not_a_profile, found, "no Chromium profile markers: not ours to delete")


class SweepTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = _home(_root(self.tmp.name))
        self.candidate = reaper.ScratchChrome(
            pid=os.getpid(), ppid=1, start_time=1, created=time.time() - 3600,
            user_data_dir=str(self.home / "cache" / "scratch" / "chrome-9223"), debug_port=9223)

    def _sweep(self, *, controller=False, owner=False, alive=True, terminate_ok=True, **kwargs):
        with mock.patch.object(reaper, "_scan", return_value=([self.candidate], set())), \
             mock.patch.object(reaper, "_same_process", return_value=alive), \
             mock.patch.object(reaper, "_controller_connected", return_value=controller), \
             mock.patch.object(reaper, "_owner_alive", return_value=owner), \
             mock.patch.object(reaper, "_stale_profile_dirs", return_value=[]), \
             mock.patch.object(reaper, "_terminate", return_value=terminate_ok) as terminate:
            return reaper.reap_scratch_chromium([str(self.home)], **kwargs), terminate

    def test_ownerless_idle_browser_is_reaped(self):
        report, terminate = self._sweep(grace_s=300)
        terminate.assert_called_once()
        self.assertEqual(report.reaped_count, 1)
        self.assertEqual(report.reaped[0]["port"], 9223)

    def test_controlled_browser_is_left_alone(self):
        report, terminate = self._sweep(controller=True, grace_s=0)
        terminate.assert_not_called()
        self.assertEqual(report.reaped_count, 0)
        self.assertEqual(report.kept[0]["reason"], "controller attached")

    def test_live_owner_is_left_alone(self):
        report, terminate = self._sweep(owner=True, grace_s=0)
        terminate.assert_not_called()
        self.assertEqual(report.kept[0]["reason"], "owner alive")

    def test_fresh_browser_is_left_alone(self):
        self.candidate = reaper.ScratchChrome(
            **{**self.candidate.__dict__, "created": time.time()})
        report, terminate = self._sweep(grace_s=300)
        terminate.assert_not_called()
        self.assertEqual(report.kept[0]["reason"], "inside grace period")

    def test_dry_run_changes_nothing(self):
        report, terminate = self._sweep(grace_s=0, dry_run=True)
        terminate.assert_not_called()
        self.assertEqual(report.reaped_count, 1)
        self.assertTrue(report.dry_run)
        json.dumps(report.as_dict())  # --json payload stays serializable


if __name__ == "__main__":
    unittest.main()
