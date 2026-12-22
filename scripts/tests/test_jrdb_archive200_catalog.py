"""Generated metadata only: catalog parsing performs no network or filesystem I/O."""

import datetime as dt

import pytest

from scripts.jrdb_archive200 import catalog as C

REF = dt.date(2026, 11, 19)
BASE = "https://jrdb.com/member/"


@pytest.mark.parametrize(
    "path,kind,variant,day,year",
    [
        ("datazip/Sed/SED_1999.zip", "SED", "archive", None, 1999),
        ("data/Sec/SEC_2008.lzh", "SEC", "archive", None, 2008),
        ("datazip/Kyi/2026/KYI261121.zip", "KYI", "daily", dt.date(2026, 11, 21), 2026),
        ("data/Kyh/KYH991205.lzh", "KYH", "daily", dt.date(1999, 12, 5), 1999),
        ("datazip/Kta/2026/KTA261119.zip", "KTA", "daily", dt.date(2026, 11, 19), 2026),
        ("datazip/JoA/2026/JOA261121.zip", "JOA", "daily", dt.date(2026, 11, 21), 2026),
        ("datazip/New/New_2026.zip", "NEW", "archive", None, 2026),
        (
            "datazip/Paci/2026/PACI261121.zip",
            "PACI",
            "daily",
            dt.date(2026, 11, 21),
            2026,
        ),
        ("data/Paci/PACH261121.lzh", "PACH", "daily", dt.date(2026, 11, 21), 2026),
        (
            "datazip/Paci/2026/JRDB261121.zip",
            "JRDB",
            "daily",
            dt.date(2026, 11, 21),
            2026,
        ),
        ("datazip/Jrdb/PACI_2025.zip", "PACI", "archive", None, 2025),
        ("datazip/Ks/2026/KZA261121.zip", "KZA", "daily", dt.date(2026, 11, 21), 2026),
        ("datazip/Ks/2026/KSA261121.zip", "KSA", "daily", dt.date(2026, 11, 21), 2026),
        ("datazip/Cs/2026/CSA261121.zip", "CSA", "daily", dt.date(2026, 11, 21), 2026),
        ("datazip/Ms/2026/MSA261121.zip", "MSA", "daily", dt.date(2026, 11, 21), 2026),
        ("datazip/Sed/2026/SRB261121.zip", "SRB", "daily", dt.date(2026, 11, 21), 2026),
        ("data/Sec/SRA261121.lzh", "SRA", "daily", dt.date(2026, 11, 21), 2026),
        (
            "20261121/tyokuzen/TYB261121.zip",
            "TYB",
            "intraday",
            dt.date(2026, 11, 21),
            2026,
        ),
        ("20261121/tyokuzen/TYB_E.zip", "TYB", "venue_e", dt.date(2026, 11, 21), 2026),
        ("20261121/tyokuzen/TYB_W.txt", "TYB", "venue_w", dt.date(2026, 11, 21), 2026),
        ("20261121/tyokuzen/TYB_L.lzh", "TYB", "venue_l", dt.date(2026, 11, 21), 2026),
    ],
)
def test_archive_families(path, kind, variant, day, year):
    t = C.classify(BASE + path, REF)
    assert (t.kind, t.variant, t.day, t.year) == (kind, variant, day, year)
    assert t.url == BASE + path


@pytest.mark.parametrize(
    "url",
    C.SEED_INDEXES
    + (
        BASE + "datazip/Sed/2026/index.html",
        BASE + "datazip/Sed/2026/",
        BASE + "datazip/Sed/",
    ),
)
def test_metadata(url):
    assert C.classify(url, REF).variant == "index"


@pytest.mark.parametrize(
    "url",
    [
        "http://jrdb.com/member/datazip/Sed/SED_2025.zip",
        "https://www.jrdb.com/member/datazip/Sed/SED_2025.zip",
        "https://jrdb.com.evil.test/member/datazip/Sed/SED_2025.zip",
        "https://u:p@jrdb.com/member/datazip/Sed/SED_2025.zip",
        "https://jrdb.com:443/member/datazip/Sed/SED_2025.zip",
        "https://jrdb.com/program/SED_2025.zip",
        BASE + "datazip/Sed/SED_2025.zip?download=1",
        BASE + "datazip/Sed/SED_2025.zip?",
        BASE + "datazip/Sed/SED_2025.zip#x",
        BASE + "datazip/Sed/SED_2025.zip#",
        BASE + "datazip/Sed/../Sed/SED_2025.zip",
        BASE + "datazip/Sed/%2e%2e/Sed/SED_2025.zip",
        BASE + "datazip/Sed/%53ED_2025.zip",
        BASE + "datazip\\Sed\\SED_2025.zip",
        BASE + "datazip//Sed/SED_2025.zip",
        BASE + "datazip/Sed/KYI_2025.zip",
        BASE + "datazip/Ks/CZA261121.zip",
        BASE + "datazip/Paci/SED261121.zip",
        BASE + "datazip/Sed/2025/SED261121.zip",
        BASE + "datazip/Sed/2026/SED251121.zip",
        BASE + "datazip/Sed/2026/SED_2025.zip",
        BASE + "datazip/Sed/SED261132.zip",
        BASE + "datazip/Sed/SED250229.zip",
        BASE + "20261121/tyokuzen/TYB261122.zip",
        BASE + "20260230/tyokuzen/TYB260230.zip",
        BASE + "20261121/tyokuzen/TYB261121.lzh",
        BASE + "20261121/tyokuzen/KYI261121.zip",
        BASE + "20261121/tyokuzen/TYB_X.zip",
        BASE + "tyokuzen/TYB_E.zip",
        BASE + "datazip/Sed/2026/not-a-delivery.zip",
        BASE + "member-administration.php",
    ],
)
def test_unsafe_or_ambiguous_refused(url):
    with pytest.raises(C.CatalogRefused):
        C.classify(url, REF)


def test_discover_recent_pack_kta_and_relative_parent_links():
    source = BASE + "data/index.html"
    raw = """<html><a href="../datazip/Kta/2026/KTA261119.zip">KTA</a>
    <a href="../datazip/Paci/2026/PACI261121.zip">pack</a>
    <a href="../data/Paci/PACH261121.lzh">old pack</a>
    <a href="../datazip/Paci/2026/JRDB261121.zip">pack alias</a>
    <a href="../datazip/Ks/2026/KZA261121.zip">master</a>
    <a href="../20261121/tyokuzen/TYB261121.zip">intraday</a>
    <a href="../datazip/Kta/2026/KTA261119.zip">duplicate</a></html>"""
    found = C.discover(raw.encode("cp932"), source, REF)
    assert len(found) == 6
    assert {t.kind for t in found} == {"KTA", "PACI", "PACH", "JRDB", "KZA", "TYB"}
    assert len({t.url for t in found}) == len(found)


def test_yearly_and_daily_both_retained_not_latest_only():
    source = BASE + "datazip/Sed/index.html"
    raw = """<a href="SED_1999.zip">year</a><a href="SED_2025.zip">year</a>
    <a href="2026/SED261114.zip">day</a><a href="2026/SED261115.zip">day</a>
    <a href="2026/index.html">metadata</a>"""
    found = C.discover(raw, source, REF)
    assert len(found) == 5
    assert sum(x.variant == "archive" for x in found) == 2
    assert sum(x.variant == "daily" for x in found) == 2


def test_discover_does_not_follow_base_script_images_or_invent_kind_urls():
    source = BASE + "datazip/Kyi/index.html"
    raw = """<base href="https://evil.test/"><script src="other.zip"></script>
    <img src="KYI_2025.zip"><a href="KYI_2025.zip">valid</a>
    <a href="javascript:download('KYI_2024.zip')">not a link</a>
    <a href="https://evil.test/member/datazip/Kyi/KYI_2023.zip">offsite</a>
    <a href="https://jrdb.com/member/datazip/Kyi/../Kyi/KYI_2022.zip">absolute traversal</a>
    <a href="../../../../outside.zip">escape</a><a href="KYI_2021.zip?x=1&amp;y=2">query</a>
    <a href="KYI_2020.zip" href="KYI_2019.zip">duplicate attribute</a>"""
    found = C.discover(raw, source, REF)
    assert [x.url for x in found] == [BASE + "datazip/Kyi/KYI_2025.zip"]


def test_no_synthesized_new_indexes_or_unadvertised_companion_members():
    found = C.discover(
        '<a href="SED_2008.zip">pack contains SRB</a>',
        BASE + "datazip/Sed/index.html",
        REF,
    )
    assert len(found) == 1 and found[0].kind == "SED"
    assert not any("/Ks/" in x or "/Cs/" in x for x in C.SEED_INDEXES)


def test_explicit_path_century_and_leap_day():
    t = C.classify(BASE + "datazip/Sed/2000/SED000229.zip", REF)
    assert t.day == dt.date(2000, 2, 29)


def test_reference_must_be_a_date_not_an_event_timestamp():
    with pytest.raises(C.CatalogRefused):
        C.classify(BASE + "data/Sec/SEC991205.lzh", dt.datetime(2026, 11, 19))


def test_source_must_be_metadata_not_arbitrary_document():
    with pytest.raises(C.CatalogRefused):
        C.discover(
            '<a href="SED_2025.zip">x</a>', BASE + "datazip/Sed/SED_2024.zip", REF
        )
