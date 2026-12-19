"""A rider JRA gives no ID for (地方・外国) is matched by a name unique in the JRDB master."""

from types import SimpleNamespace

import pytest

from scripts.source_exclusive180.jockeys import (
    NAME_ONLY_WITHOUT_JRA_ID,
    JockeyCrosswalk,
    JockeyMatchRequired,
)

PINS = {"kza_sha256": "a" * 64, "jra_profiles_sha256": "b" * 64}


def _person(code, name, retired=False):
    return SimpleNamespace(code=code, name=name, retired=retired, kind="jockey", birth_date=None)


def _walk(people, profiles=()):
    cw = object.__new__(JockeyCrosswalk)
    cw.people = people
    cw.by_id = {f"jrdb:jockey:{p.code}": p for p in people}
    cw.profiles = list(profiles)
    cw.pins = PINS
    return cw


def _change(new="吉原 寛人", old="西塚 洸二"):
    return SimpleNamespace(new_jockey_name=new, old_jockey_name=old)


def _entry(name="吉原 寛人", jockey_id=None, unknown=("jockey",)):
    return SimpleNamespace(jockey_name=name, jockey_id=jockey_id, unknown_id_kinds=unknown)


PEOPLE = [_person("10620", "西塚洸二"), _person("30418", "吉原寛人")]


def test_rider_without_jra_id_resolves_by_unique_name():
    proof = _walk(PEOPLE).resolve(
        _change(), original_id="jrdb:jockey:10620", official_entry=_entry(), entry_body_sha256="c" * 64
    )
    assert proof["match"] == NAME_ONLY_WITHOUT_JRA_ID
    assert proof["jockey_id"] == "jrdb:jockey:30418" and proof["jra_jockey_id"] is None
    assert proof["previous_jockey_id"] == "jrdb:jockey:10620" and proof["kza_sha256"] == "a" * 64


@pytest.mark.parametrize(
    "people, profiles, entry",
    [
        # the same name twice in the master
        ([*PEOPLE, _person("30999", "吉原寛人")], (), _entry()),
        # retired
        ([PEOPLE[0], _person("30418", "吉原寛人", retired=True)], (), _entry()),
        # not in the master
        ([PEOPLE[0]], (), _entry()),
        # a JRA-registered rider of that name exists: only the strict path may match
        (PEOPLE, [SimpleNamespace(name="吉原 寛人", canonical_id="01999", kind="jockey")], _entry()),
        # the page gives no ID but does not say it is unknown
        (PEOPLE, (), _entry(unknown=())),
        # the page names someone else
        (PEOPLE, (), _entry(name="別の 騎手")),
    ],
)
def test_rider_without_jra_id_refused_unless_unique(people, profiles, entry):
    with pytest.raises(JockeyMatchRequired):
        _walk(people, profiles).resolve(
            _change(), original_id="jrdb:jockey:10620", official_entry=entry, entry_body_sha256="c" * 64
        )


def _verify(proof):
    from horseracing_live.source_exclusive180 import _verify_jockey_change

    values = {"jockey_id": proof["jockey_id"], "jockey_weight": 58.0}
    _verify_jockey_change(
        proof, previous_id="jrdb:jockey:10620", values=values, supporting_hashes=["c" * 64]
    )


def test_live_projection_accepts_only_an_id_free_name_match():
    proof = _walk(PEOPLE).resolve(
        _change(), original_id="jrdb:jockey:10620", official_entry=_entry(), entry_body_sha256="c" * 64
    )
    _verify(proof)
    for bad in ({**proof, "jra_jockey_id": "01999"}, {**proof, "match": "name_and_birth_date"}):
        with pytest.raises(Exception, match="OFFICIAL_PERSON_CROSSWALK_REQUIRED"):
            _verify(bad)
