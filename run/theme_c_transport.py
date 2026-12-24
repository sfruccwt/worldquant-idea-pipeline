"""One file mailbox for the main project's BRAIN browser runner."""

from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import importlib.util
import msvcrt
import re
import subprocess
import time
from urllib.parse import urlsplit

from theme_continuous_runtime import ROOT, wq_runtime


spec = importlib.util.spec_from_file_location("theme_c_factor", ROOT / "run/brain-factor-library.py")
factor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(factor)
NODE = ROOT.parent / "research-reach/runtime/node/node.exe"
read, write = wq_runtime.read, factor.write
GET_ROUTES = re.compile(
    r"/(?:users/self(?:/themes|/alphas)?|operators|data-(?:fields|sets)(?:/[A-Za-z0-9_-]+)?|"
    r"simulations/[A-Za-z0-9_-]+|alphas/[A-Za-z0-9_-]+"
    r"(?:/check|/correlations/prod|/recordsets/daily-pnl)?)"
)


def instant(value):
    return datetime.fromisoformat(value).timestamp()


def stamp(epoch=None):
    epoch = time.time() if epoch is None else epoch
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def retry_after(reply):
    value = (reply.get("headers") or {}).get("retry-after")
    if not value:
        return 0
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - instant(reply["at"]))
        except (ValueError, TypeError, KeyError):
            return 0


@contextmanager
def single_worker(folder):
    with (folder / "theme-c-worker.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


class FileRunner:
    def __init__(self, folder):
        self.folder = folder
        self.process = None
        self.pending = None
        self.log = folder / f"transport-{time.time_ns()}.log"
        self.cleanup_before = read(folder / "browser-cleanup.json")

    def start(self, binding, stop):
        with self.log.open("w", encoding="utf-8") as stream:
            self.process = subprocess.Popen(
                [str(NODE), str(ROOT / "run/brain-factor-library-runner.mjs"), str(self.folder)],
                cwd=ROOT, stdout=stream, stderr=stream, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        write(self.folder / "worker.json", dict(binding=binding, pid=self.process.pid, at=stamp()))
        deadline = time.monotonic() + 120
        while not self.ready():
            if self.process.poll() is not None or time.monotonic() >= deadline or stop():
                raise RuntimeError("BRAIN work page unavailable. Check " + self.log.name)
            time.sleep(.25)

    def ready(self):
        return '"event":"browser_ready"' in self.log.read_text(encoding="utf-8", errors="replace")

    def receipt(self, ident):
        return read(self.folder / (ident + ".json"))

    def available(self):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("BRAIN runner stopped. Check " + self.log.name)
        if self.pending is not None and self.receipt(self.pending) is not None:
            self.pending = None
        return self.pending is None

    def request(self, ident, method, path, body=None):
        parsed = urlsplit(path)
        valid_get = (method == "GET" and body is None and GET_ROUTES.fullmatch(parsed.path))
        valid_options = method == "OPTIONS" and path == "/simulations" and body is None
        valid_post = method == "POST" and path == "/simulations" and isinstance(body, dict)
        if parsed.scheme or parsed.netloc or parsed.fragment or not (valid_get or valid_options or valid_post):
            raise ValueError("Unsupported research request")
        if not self.available():
            raise RuntimeError("Original browser command still pending")
        item = dict(path=path, method=method)
        if body is not None:
            item["body"] = body
        self.pending = ident
        write(self.folder / "command.json", dict(id=ident, action="api", request=item))
        deadline = time.monotonic() + 65
        while self.process.poll() is None and time.monotonic() < deadline:
            reply = self.receipt(ident)
            if reply is not None:
                self.pending = None
                return reply
            time.sleep(.15)
        return self.receipt(ident)

    def close(self, deadline=None):
        if self.process is None:
            return
        deadline = time.time() + 80 if deadline is None else deadline
        while self.process.poll() is None and not self.ready() and time.time() < deadline - 5:
            time.sleep(.25)
        if self.process.poll() is None:
            write(self.folder / "command.json", dict(id=f"close-{time.time_ns()}", action="finish"))
            self.process.wait(timeout=max(1, deadline - time.time()))
        result = read(self.folder / "browser-cleanup.json") or {}
        if result == self.cleanup_before or result.get("closed") is not True or result.get("remaining") != 0:
            raise RuntimeError("Work page closure has not been confirmed. Check " + self.log.name)
