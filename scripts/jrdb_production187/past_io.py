"""Private immutable I/O for187; independent of the mutable184 release binding."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


def require(ok, code):
    if not ok:
        raise ValueError(code)


def regular(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "PAST_REGULAR_FILE_REQUIRED",
    )
    return p


def file_sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "PAST_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    value = json.loads(
        regular(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "PAST_NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "PAST_JSON_OBJECT_REQUIRED")
    return value


def write(path, value, *, immutable=False):
    path = Path(path).absolute()
    require(
        not any(x.is_symlink() for x in (path, *path.parents)), "PAST_OUTPUT_SYMLINK"
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    fd, temporary = tempfile.mkstemp(prefix=".past187-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                require(path.read_bytes() == raw, "PAST_IMMUTABLE_RECORD_CONFLICT")
        else:
            os.replace(temporary, path)
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


@contextmanager
def lock(path):
    path = Path(path).absolute()
    require(not any(x.is_symlink() for x in (path, *path.parents)), "PAST_LOCK_SYMLINK")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "PAST_LOCK_OWNER_OR_MODE_INVALID",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("PAST_OPERATION_BUSY") from None
        yield
    finally:
        os.close(fd)
