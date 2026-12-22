"""Entirely invented fixed-length records for the 179 research contract."""

from __future__ import annotations

import datetime
import io
import json
import zipfile


def row(kind: str, values: dict | None = None, *, terminator: bytes = b"\r\n") -> bytes:
    from horseracing_scrape.jrdb.research179.layouts import research_layout

    layout = research_layout(kind)
    data = bytearray(b" " * (layout.record_length - 2))
    supplied = {"race_key": "05264101", "horse_number": "01"}
    supplied.update(values or {})
    for field in layout.fields:
        if field.name not in supplied:
            continue
        raw = str(supplied[field.name]).encode("cp932")
        if len(raw) > field.length:
            raise ValueError("invented test field too long")
        data[field.start - 1 : field.start - 1 + field.length] = raw.ljust(field.length)
    return bytes(data) + terminator


def archive(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, contents in files.items():
            z.writestr(name, contents)
    return out.getvalue()


def policy(path, **changes):
    doc = {
        "jrdb_enabled": True,
        "jrdb_interval_seconds": 2,
        "jrdb_archive_blackout": True,
        "capture_only_dates": [],
    }
    doc.update(changes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


class Clock:
    def __init__(self, now=None):
        self.now = now or datetime.datetime(2026, 11, 11, 20, tzinfo=datetime.UTC)
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += datetime.timedelta(seconds=seconds)
