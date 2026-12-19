"""Resolve a published JRA rider change to the native JRDB rider ID."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import re

from horseracing_scrape.jra.person_profile import JraPersonProfile
from horseracing_scrape.jrdb.decode import decode_file
from horseracing_scrape.jrdb.errors import JrdbError
from horseracing_scrape.jrdb.files import build_meta
from horseracing_scrape.jrdb.normalize import norm_name
from horseracing_scrape.jrdb.persons import match
from horseracing_scrape.jrdb.profile import JRDB_CANONICAL
from horseracing_training.source_exclusive180.contract import native_person_id


class JockeyMatchRequired(ValueError):
    def __init__(self):
        super().__init__("OFFICIAL_PERSON_CROSSWALK_REQUIRED")


def _read(source):
    path = Path(source["path"])
    if (
        not path.is_absolute()
        or not path.is_file()
        or any(parent.is_symlink() for parent in (path, *path.parents))
    ):
        raise JockeyMatchRequired()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise JockeyMatchRequired()
    return path, raw


class JockeyCrosswalk:
    def __init__(self, sources, *, observed_at):
        try:
            master = sources["kza"]
            profiles = sources["jra_profiles"]
            captured = dt.datetime.fromisoformat(master["observed_at"])
            if captured.tzinfo is None or captured > observed_at:
                raise JockeyMatchRequired()
            path, raw = _read(master)
            meta = build_meta(path.name, raw, variant="daily", fetched_at=captured)
            if meta.kind != "KZA" or meta.data_date > captured.date():
                raise JockeyMatchRequired()
            decoded = decode_file(raw, meta, profile=JRDB_CANONICAL.name)
            if not decoded.rows or decoded.rejected_rows:
                raise JockeyMatchRequired()
            self.people = decoded.rows
            self.by_id = {
                native_person_id("jockey", person.code): person
                for person in self.people
            }
            if len(self.by_id) != len(self.people) or None in self.by_id:
                raise JockeyMatchRequired()
            _, raw = _read(profiles)
            self.profiles = [
                JraPersonProfile.from_json(json.loads(line))
                for line in raw.splitlines()
                if line.strip()
            ]
            self.profiles = [
                profile
                for profile in self.profiles
                if profile.kind == "jockey"
                and profile.fetched_at is not None
                and profile.fetched_at.tzinfo is not None
                and profile.fetched_at <= observed_at
            ]
            self.pins = {
                "kza_sha256": master["sha256"],
                "jra_profiles_sha256": profiles["sha256"],
            }
        except (KeyError, TypeError, ValueError, UnicodeError, OSError, JrdbError):
            raise JockeyMatchRequired() from None

    def resolve(self, change, *, original_id, official_entry, entry_body_sha256):
        name = norm_name(change.new_jockey_name)
        previous_name = norm_name(change.old_jockey_name)
        old = self.by_id.get(original_id)
        official_id = official_entry.jockey_id
        if (
            not name
            or name == "未定"
            or not previous_name
            or name == previous_name
            or norm_name(official_entry.jockey_name) != name
            or not re.fullmatch(r"[0-9]{5}", official_id or "")
            or old is None
        ):
            raise JockeyMatchRequired()
        profiles = [item for item in self.profiles if item.canonical_id == official_id]
        if len(profiles) != 1 or norm_name(profiles[0].name) != name:
            raise JockeyMatchRequired()
        matched = [
            person
            for person in self.people
            if norm_name(person.name) == name
            and (resolved := match(person, self.profiles)).status == "mapped"
            and resolved.canonical_id == official_id
        ]
        if len(matched) != 1 or matched[0].retired:
            raise JockeyMatchRequired()
        new_id = native_person_id("jockey", matched[0].code)
        if new_id != original_id and norm_name(old.name) != previous_name:
            raise JockeyMatchRequired()
        return {
            "match": "name_and_birth_date",
            "previous_jockey_id": original_id,
            "jockey_id": new_id,
            "jra_jockey_id": official_id,
            "jockey_name": profiles[0].name,
            "entry_body_sha256": entry_body_sha256,
            **self.pins,
        }
