"""Exercise the file protocol without a browser or account."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import brain_theme_transport as transport
from brain_theme_trial import read, write


class TransportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.command = self.folder / "command.json"
        self.cleanup = self.folder / "browser-cleanup.json"
        self.guard = Mock()
        self.calls = []
        self.response = dict(at="example", path="/simulations", status=201,
                             headers={"retry-after": "5"}, body="")
        self.cleanup_ok = True
        patches = [
            patch.dict(sys.modules, {"brain_theme_runtime": SimpleNamespace(require_executor=self.guard)}),
            patch.object(transport.subprocess, "Popen", side_effect=self.launch),
            patch.object(transport.time, "sleep", side_effect=self.consume),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def launch(self, command, stdout, **kwargs):
        self.assertTrue(command[1].endswith("brain-factor-library-runner.mjs"))
        self.assertEqual(command[2], str(self.folder))
        self.assertNotEqual(kwargs["env"]["WQ_BROWSER"], "headed")
        print(json.dumps({"event": "browser_ready"}), file=stdout, flush=True)
        self.process = Mock()
        self.process.poll.return_value = None
        self.process.wait.side_effect = self.finish
        return self.process

    def consume(self, seconds):
        cmd = read(self.command)
        self.assertEqual(cmd["action"], "api")
        self.calls.append(cmd["request"])
        write(self.folder / (cmd["id"] + ".json"), self.response)

    def finish(self, timeout):
        cmd = read(self.command)
        self.assertEqual(cmd["action"], "finish")
        self.assertNotEqual(cmd["id"], "old")
        if self.cleanup_ok:
            write(self.cleanup, dict(at=cmd["id"], closed=True, remaining=0))
        self.process.poll.return_value = 0

    def test_connect_and_post_are_authorized_separately(self):
        with transport.Transport(self.folder) as api:
            self.guard.assert_called_once_with(self.folder, "run")
            self.assertEqual(api("/simulations", "POST", {"test": True}), self.response)
            self.guard.assert_called_with(self.folder, "POST /simulations")
            self.assertEqual(self.calls, [dict(path="/simulations", method="POST", body={"test": True})])
            self.assertEqual(len(list(self.folder.glob("theme-api-*.json"))), 1)
        self.assertTrue(read(self.cleanup)["closed"])

    def test_closed_release_only_allows_readback(self):
        with transport.Transport(self.folder) as api:
            self.guard.side_effect = PermissionError("drain")
            with self.assertRaises(PermissionError):
                api("/simulations", "POST", {})
            self.assertEqual(api("/simulations/test"), self.response)
            api("/simulations", "OPTIONS")
            self.assertEqual([c["method"] for c in self.calls], ["GET", "OPTIONS"])

    def test_readback_uses_original_receipts(self):
        self.guard.return_value = {"cycle": 3}
        path = "/simulations/test"
        job = dict(state="running", origin={"cycle":3}, simulation=path,
                   dispatch=dict(status=201,headers={"location":"https://example.org"+path}))
        target = self.folder/"results-state.json"
        write(target, [job])
        with transport.Transport(self.folder, readback=True) as api:
            self.guard.assert_called_once_with(self.folder, "readback")
            api(path)
            for req in [("/simulations", "POST"), ("/simulations","OPTIONS"),
                        ("/simulations/other",), ("/users/self/themes",), ("/alphas/a",)]:
                with self.assertRaises(PermissionError):
                    api(*req)
            job.update(state="detail", alpha="a", progress=dict(path=path,status=200,body={"alpha":"a"}))
            write(target,[job])
            api("/alphas/a")
            for edit in [dict(origin={"cycle":1}),dict(alpha="b"),dict(simulation="/simulations/y")]:
                write(target,[dict(job,**edit)])
                with self.assertRaises(PermissionError):
                    api("/alphas/a")
        self.assertEqual([c["path"] for c in self.calls],[path,"/alphas/a"])

    def test_refuse_before_connecting(self):
        self.guard.side_effect = PermissionError("not assigned")
        with self.assertRaises(PermissionError):
            with transport.Transport(self.folder):
                self.fail("unbound")
        self.assertFalse(hasattr(self, "process"))

    def test_reject_full_check_and_writes(self):
        with transport.Transport(self.folder) as api:
            for method, path in [("GET", "/alphas/x/check"), ("GET", "/alphas/x/check/?key=value"),
                                 ("GET", "/alphas/x/submit"), ("POST", "/alphas/x/submit"),
                                 ("OPTIONS", "/alphas"), ("PATCH", "/simulations")]:
                with self.assertRaises(PermissionError):
                    api(path, method)
            self.assertEqual(self.calls, [])

    def test_no_retry_on_unknown_post(self):
        self.response = {"error": "MCP request timeout"}
        with self.assertRaisesRegex(RuntimeError, "MCP request timeout"):
            with transport.Transport(self.folder) as api:
                api("/simulations", "POST", {})
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(read(self.cleanup)["closed"])

    def test_startup_interruption_finishes_after_ready(self):
        with transport.Transport(self.folder) as api:
            api.log.write_text("", encoding="utf-8")
            def delayed_ready(seconds):
                self.assertFalse(self.command.exists())
                api.log.write_text('{"event":"browser_ready"}', encoding="utf-8")
            transport.time.sleep.side_effect = delayed_ready
            api.close()
        self.assertTrue(read(self.cleanup)["closed"])

    def test_restart_and_cleanup(self):
        write(self.command, dict(action="finish", id="old"))
        write(self.cleanup, dict(at="old", closed=True, remaining=0))
        with transport.Transport(self.folder) as api:
            api("/users/self/themes")
        self.assertNotEqual(read(self.cleanup)["at"], "old")
        self.cleanup_ok = False
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            with transport.Transport(self.folder):
                pass


if __name__ == "__main__":
    unittest.main()
