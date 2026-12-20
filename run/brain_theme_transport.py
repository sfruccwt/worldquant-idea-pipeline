"""Single-page Theme transport using the workspace's BRAIN file runner."""
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit

from brain_theme_trial import read, write


class Transport:
    """Only the bound experiment worker may connect or send a simulation."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.command = self.folder / "command.json"
        self.cleanup = self.folder / "browser-cleanup.json"
        self.process = None

    def __enter__(self):
        from brain_theme_runtime import require_executor
        require_executor(self.folder, "run")
        root = self.folder.parent.parent
        node = root.parent / "research-reach/runtime/node/node.exe"
        runner = root / "run/brain-factor-library-runner.mjs"
        self.previous = read(self.cleanup) if self.cleanup.exists() else None
        self.log = self.folder / f"transport-{time.time_ns()}.log"
        with self.log.open("w", encoding="utf-8") as stream:
            self.process = subprocess.Popen(
                [str(node), str(runner), str(self.folder)], cwd=root,
                env={**os.environ, "WQ_BROWSER": "headless"}, stdout=stream,
                stderr=stream, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 120
            while self.process.poll() is None:
                if "browser_ready" in self.log.read_text(encoding="utf-8", errors="replace"):
                    return self
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"BRAIN startup timeout: {self.log.name}")
                time.sleep(.5)
            raise RuntimeError(f"BRAIN runner stopped at startup: {self.log.name}")
        except BaseException:
            if self.process.poll() is None:
                self.close()
            raise

    def __call__(self, path, method="GET", body=None):
        from brain_theme_runtime import require_executor
        route = urlsplit(path).path.rstrip("/")
        if (not path.startswith("/") or path.startswith("//")
                or route.endswith(("/check", "/submit"))
                or (method != "GET" and not (path == "/simulations" and method in ("OPTIONS", "POST")))):
            raise PermissionError("Theme transport only supports research calls")
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("BRAIN runner is not connected")
        request = dict(path=path, method=method)
        if body is not None:
            request["body"] = body
        if method == "POST":
            require_executor(self.folder, "POST /simulations")
        ident = f"theme-api-{time.time_ns()}"
        target = self.folder / f"{ident}.json"
        write(self.command, dict(id=ident, action="api", request=request))
        deadline = time.monotonic() + 140
        while not target.exists():
            if self.process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"Browser response unavailable: {ident} ({method} {path})")
            time.sleep(.2)
        receipt = read(target)
        if "error" in receipt:
            raise RuntimeError(f"{ident}: {receipt['error']}")
        if method != "POST":
            target.unlink()
        return receipt

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            # Finish must follow browser_ready: the runner ignores the command seen at startup.
            deadline = time.monotonic() + 100
            while self.process.poll() is None:
                if "browser_ready" in self.log.read_text(encoding="utf-8", errors="replace"):
                    write(self.command, dict(id=f"close-{time.time_ns()}", action="finish"))
                    self.process.wait(timeout=100)
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"BRAIN runner failed to initialize: {self.log.name}")
                time.sleep(.5)
        self.process = None
        result = read(self.cleanup) if self.cleanup.exists() else {}
        if not result.get("closed") or result.get("remaining") != 0 or result == self.previous:
            raise RuntimeError(f"Missing current BRAIN page cleanup: {self.log.name}")

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
