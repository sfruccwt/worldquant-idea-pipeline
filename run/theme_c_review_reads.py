"""Schedule C review reads on its existing single browser connection."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import brain_consultant_evidence as ev
from theme_c_book import check_stage, usable_curve
from theme_c_transport import instant, retry_after


def curve_path(alpha):
    return f"/alphas/{alpha}/recordsets/daily-pnl"


def verified_curve(reply, alpha):
    """Check the original route, timestamp and a usable set of trading dates."""
    if not isinstance(reply, dict) or reply.get("path") != curve_path(alpha):
        return {}
    try:
        receipt_time = datetime.fromisoformat(reply["at"])
        if receipt_time.utcoffset() is None:
            return {}
        curve = usable_curve(reply, alpha)
        records = (reply.get("body") or {}).get("records", []) if curve else []
        if len(curve) != len(records):
            return {}
        return curve
    except (KeyError, ValueError, TypeError, AttributeError):
        return {}


def verify_original(path, alpha, expected_digest=None):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Daily PnL source changed")
    reply = json.loads(raw.decode("utf-8-sig"))
    curve = verified_curve(reply, alpha)
    if not curve:
        raise ValueError("Unusable original daily PnL")
    return curve, dict(receiptAt=reply["at"], requestPath=reply["path"], sha256=digest,
                       rows=len(curve), firstDay=min(curve), lastDay=max(curve))


class ReferenceArchive:
    """Use explicitly indexed originals for current roster IDs only."""

    def __init__(self, root, entries):
        self.root = root
        self.entries = entries

    def load(self, alpha):
        entry = self.entries.get(alpha)
        if entry is None:
            return {}
        try:
            curve, _ = verify_original(self.root / entry["file"], alpha, entry["sha256"])
        except (OSError, ValueError, KeyError):
            return {}
        return curve


@dataclass(frozen=True)
class Read:
    kind: str
    alpha: str
    priority: int = 0

    @property
    def path(self):
        if self.kind == "curve":
            return curve_path(self.alpha)
        return ev.path(self.alpha, "check" if self.kind == "check" else ev.PROD)


class ReviewReads:
    """Choose one eligible read. Empty replies delay only that request."""

    def __init__(self, events=()):
        self.due = {}
        self.attempts = {}
        self.available_at = 0
        self.next_check = 0
        for event in events:
            task = Read(event["kind"], event["alpha"])
            self.record(task, event["receipt"], event["observed"])

    def ready_at(self, task, offered):
        eligibility = max(offered, self.due.get((task.kind, task.alpha), 0), self.available_at)
        return max(eligibility, self.next_check) if task.kind == "check" else eligibility

    def pick(self, offered, now):
        due = [(task.priority, max(at, self.due.get((task.kind, task.alpha), 0)), task.alpha, task.kind, task)
               for task, at in offered.items() if self.ready_at(task, at) <= now]
        return min(due, key=lambda entry: entry[:-1])[-1] if due else None

    def record(self, task, receipt, observed):
        receipt = receipt or {}
        key = (task.kind, task.alpha)
        self.attempts[key] = self.attempts.get(key, 0) + 1
        observed = max(observed, instant(receipt["at"])) if receipt.get("at") else observed
        hold = retry_after(receipt)
        self.available_at = max(self.available_at, observed + 1)
        if receipt.get("status") in (429, 503):
            self.available_at = max(self.available_at, observed + max(60, hold))
        if task.kind == "check":
            self.next_check = max(self.next_check, observed + 60)
        minimum = {"curve": 30 * 2 ** min(self.attempts[key] - 1, 2), "check": 120, "prod": 60}[task.kind]
        self.due[key] = observed + max(minimum, hold)
        return self.due[key]


def platform_next(job, claimed, now):
    """Apply the fixed C advisor rules to same-ID, current-window originals."""
    alpha = job["alpha"]
    earliest = max(instant(claimed), instant(job.get("completedAt", claimed)))
    for receipt in job.get("checks", []):
        if (receipt.get("origin") == "consultant-replay"
                or receipt.get("path") not in (ev.path(alpha, "check"), ev.path(alpha, ev.PROD))):
            raise ValueError("Advisor receipt is for another Alpha or route")
        body = receipt.get("body")
        if isinstance(body, dict) and body.get("id", alpha) != alpha:
            raise ValueError("Advisor response names another Alpha")
        if not earliest <= instant(receipt["at"]) <= now:
            raise ValueError("Advisor receipt is outside the current run")
    return check_stage(job)
