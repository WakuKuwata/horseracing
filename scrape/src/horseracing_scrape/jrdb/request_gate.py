"""179: machine-local, owner/worktree-shared serialization of JRDB requests.

The lock covers the complete HTTP request and its completion receipt. Construction is inert;
all policy/control IO happens at send time. Explicit dependency injection keeps tests away
from the real owner's control directory; a fake HTTP client never bypasses this gate.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from .blackout import is_archive_blackout, is_archive_target
from .errors import JrdbStartupRefused

CONTROL_ENV = "HORSERACING_JRDB_CONTROL_DIR"
INTERVAL_ENV = "HORSERACING_JRDB_MIN_INTERVAL_S"
JST = dt.timezone(dt.timedelta(hours=9))
_SINGLE = re.compile(
    r"^/member/(?:datazip|data)/[A-Z][A-Za-z]*/(?:(\d{4})/)?([A-Z]{2,3})(\d{6})\.(?:zip|lzh)$"
)
_YEAR = re.compile(r"^/member/datazip/[A-Z][A-Za-z]*/([A-Z]{2,3})_(\d{4})\.zip$")
_TYB = re.compile(r"^/member/(\d{8})/tyokuzen/TYB(\d{6})\.zip$")
_METADATA_INDEX = re.compile(r"^/member/datazip/(?:Cyb|Cha)/index\.html$")


class GateRefused(JrdbStartupRefused):
    def __init__(self, code: str):
        super().__init__(code, code)


def canonical_owner_root(start: Path | str | None = None) -> Path:
    origin = Path(start or Path(__file__).resolve().parents[4]).resolve()
    if origin.is_file():
        origin = origin.parent
    for directory in (origin, *origin.parents):
        git = directory / ".git"
        if git.is_dir():
            return git.resolve().parent
        if git.is_file():
            text = git.read_text().strip()
            if not text.startswith("gitdir: "):
                raise GateRefused("owner_identity_invalid")
            location = Path(text[8:])
            gd = (
                (directory / location).resolve()
                if not location.is_absolute()
                else location.resolve()
            )
            common = gd / "commondir"
            if not common.is_file():
                raise GateRefused("owner_identity_invalid")
            return (gd / common.read_text().strip()).resolve().parent
    raise GateRefused("owner_identity_missing")


def _aware(value: dt.datetime) -> dt.datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise GateRefused("clock_not_aware")
    return value.astimezone(dt.UTC)


def request_target_year(method: str, url: str, reference_year: int) -> int:
    part = urlsplit(url)
    if (
        method not in {"HEAD", "GET"}
        or part.scheme != "https"
        or part.netloc != "jrdb.com"
        or part.query
        or part.fragment
    ):
        raise GateRefused("unknown_request_class")
    if _METADATA_INDEX.fullmatch(part.path):
        # Classification sentinel only: metadata has no delivery year. Treat it as
        # back-number access even when listing current-year links, keeping blackout.
        return min(2007, reference_year - 1)
    if match := _YEAR.fullmatch(part.path):
        return int(match.group(2))
    if match := _SINGLE.fullmatch(part.path):
        yy = int(match.group(3)[:2])
        century = reference_year // 100 * 100
        year = min(
            (century + yy - 100, century + yy, century + yy + 100),
            key=lambda x: abs(x - reference_year),
        )
        if match.group(1) is not None and int(match.group(1)) != year:
            raise GateRefused("request_year_mismatch")
        try:
            dt.date(year, int(match.group(3)[2:4]), int(match.group(3)[4:]))
        except ValueError:
            raise GateRefused("request_date_invalid") from None
        return year
    if match := _TYB.fullmatch(part.path):
        try:
            day = dt.datetime.strptime(match.group(1), "%Y%m%d").date()
        except ValueError:
            raise GateRefused("request_date_invalid") from None
        if day.strftime("%y%m%d") != match.group(2):
            raise GateRefused("request_date_mismatch")
        return day.year
    raise GateRefused("unknown_request_class")


class RequestGate:
    def __init__(
        self,
        control_dir,
        policy_path,
        *,
        owner_root,
        clock=None,
        sleep=time.sleep,
        monotonic=time.monotonic,
        lock_timeout_s=30.0,
        env=None,
        race_days=(),
    ):
        self.owner_root = Path(owner_root).resolve()
        self.control_dir = Path(control_dir).resolve()
        self.policy_path = Path(policy_path).resolve()
        if not self.control_dir.is_relative_to(self.owner_root):
            raise GateRefused("owner_control_mismatch")
        if not self.policy_path.is_relative_to(self.owner_root):
            raise GateRefused("owner_policy_mismatch")
        self.clock = clock or (lambda: dt.datetime.now(dt.UTC))
        self.sleep = sleep
        self.monotonic = monotonic
        self.lock_timeout_s = lock_timeout_s
        self.env = os.environ if env is None else env
        self.race_days = set(race_days)
        self.owner_identity = hashlib.sha256(str(self.owner_root).encode()).hexdigest()

    def _policy(self, method, url, requested_interval):
        try:
            doc = json.loads(self.policy_path.read_text())
        except (OSError, ValueError):
            raise GateRefused("policy_invalid") from None
        if not isinstance(doc, dict) or doc.get("jrdb_enabled") is not True:
            raise GateRefused("jrdb_disabled")
        raw = doc.get("jrdb_interval_seconds", 5)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (float, int))
            or not math.isfinite(raw)
            or raw < 2
        ):
            raise GateRefused("policy_interval_invalid")
        inherited = self.env.get(INTERVAL_ENV)
        try:
            inherited = float(inherited) if inherited is not None else float(raw)
        except (TypeError, ValueError):
            raise GateRefused("interval_invalid") from None
        if not math.isfinite(inherited) or inherited < raw:
            raise GateRefused("would_shorten_source_interval")
        now = _aware(self.clock())
        target = request_target_year(method, url, now.astimezone(JST).year)
        try:
            days = {dt.date.fromisoformat(x) for x in doc.get("capture_only_dates", [])}
        except (ValueError, TypeError):
            raise GateRefused("policy_calendar_invalid") from None
        if (
            doc.get("jrdb_archive_blackout", True) is not False
            and is_archive_target(target, now)
            and is_archive_blackout(now, days | self.race_days)
        ):
            raise GateRefused("archive_blackout")
        return max(float(raw), inherited, float(requested_interval), 2.0)

    def _read_state(self):
        path = self.control_dir / "state.json"
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text())
            if doc["owner_identity"] != self.owner_identity:
                raise ValueError
            if doc.get("in_flight") is True:
                raise GateRefused("inflight_request_unresolved")
            if doc.get("in_flight", False) is not False:
                raise ValueError
            value = _aware(dt.datetime.fromisoformat(doc["last_finished"]))
        except (OSError, ValueError, KeyError, TypeError):
            raise GateRefused("gate_state_invalid") from None
        return value

    def _write_state(self, finished, *, in_flight=False, begun_at=None):
        payload = {
            "owner_identity": self.owner_identity,
            "last_finished": _aware(finished).isoformat(),
            "in_flight": in_flight,
            "begun_at": _aware(begun_at).isoformat() if begun_at else None,
        }
        tmp = self.control_dir / f".state-{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.control_dir / "state.json")
        directory = os.open(self.control_dir, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def run(self, method, url, send, *, min_interval_s=2.0):
        if (
            isinstance(min_interval_s, bool)
            or not isinstance(min_interval_s, (int, float))
            or not math.isfinite(min_interval_s)
            or min_interval_s < 2
        ):
            raise GateRefused("interval_invalid")
        self.control_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.control_dir / "request.lock", os.O_CREAT | os.O_RDWR, 0o600)
        start = self.monotonic()
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if self.monotonic() - start >= self.lock_timeout_s:
                        raise GateRefused("request_lock_timeout") from None
                    self.sleep(0.05)
            previous = self._read_state()
            while True:
                interval = self._policy(method, url, min_interval_s)
                now = _aware(self.clock())
                if previous is None:
                    break
                elapsed = (now - previous).total_seconds()
                if elapsed < 0:
                    raise GateRefused("clock_moved_backward")
                if elapsed >= interval:
                    break
                self.sleep(interval - elapsed)
            # Re-check after any wait and immediately before allowing the client to send.
            self._policy(method, url, min_interval_s)
            begun = _aware(self.clock())
            # A killed process cannot run finally. Preserve an unresolved marker BEFORE
            # HTTP so another client never mistakes a crashed send for a free slot.
            self._write_state(previous or begun, in_flight=True, begun_at=begun)
            try:
                return send()
            finally:
                finished = _aware(self.clock())
                if finished < begun:
                    self._write_state(begun)
                    raise GateRefused("clock_moved_backward")
                self._write_state(finished)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def default_request_gate(*, clock=None):
    owner = canonical_owner_root()
    expected = owner / "artifacts" / "jrdb" / "control"
    requested = os.environ.get(CONTROL_ENV)
    if requested and (
        not Path(requested).is_absolute() or Path(requested).resolve() != expected.resolve()
    ):
        raise GateRefused("owner_control_mismatch")
    return RequestGate(
        expected, owner / "config" / "source-operations.json", owner_root=owner, clock=clock
    )
