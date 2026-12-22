"""Pure discovery of advertised JRDB archives; never construct unseen file URLs.

The initial metadata pages are documented by feature178 research D16. New archive
targets only come from links in their saved HTML. A filename identifies a date,
not an availability timestamp or a proof of account entitlement.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from html.parser import HTMLParser
import re
from urllib.parse import urljoin, urlsplit

HOST = "jrdb.com"
BASE = "https://jrdb.com/member/"
SEED_INDEXES = (
    BASE + "data/index.html",
    BASE + "dataindex.html",
    BASE + "new_index.php",
    *(
        BASE + f"datazip/{kind}/index.html"
        for kind in (
            "Sed",
            "Kyi",
            "Ukc",
            "Hjc",
            "Bac",
            "Tyb",
            "Skb",
            "Kab",
            "Cyb",
            "Paci",
        )
    ),
    BASE + "data/Sec/index.html",
    BASE + "data/Kyh/index.html",
)
_FOLDER = re.compile(r"[A-Za-z][A-Za-z0-9]{1,7}")
_KIND = r"[A-Z][A-Z0-9]{1,7}"
_ARCHIVE = re.compile(rf"(?P<kind>{_KIND})_(?P<year>[0-9]{{4}})\.(?:zip|lzh)", re.I)
_DAILY = re.compile(rf"(?P<kind>{_KIND})(?P<date>[0-9]{{6}})\.(?:zip|lzh)", re.I)
_NAMED_TYB = re.compile(r"TYB_([EWL])\.(?:zip|lzh|txt)", re.I)
_ALIASES = {
    "KS": frozenset({"KZA", "KSA"}),
    "CS": frozenset({"CZA", "CSA"}),
    "MS": frozenset({"MZA", "MSA"}),
    "SED": frozenset({"SED", "SRB"}),
    "SEC": frozenset({"SEC", "SRA"}),
}
_PACK_FOLDERS = frozenset({"PACI", "PACH", "PAC", "JRDB"})


class CatalogRefused(ValueError):
    """A URL is not a recognized, unambiguous member delivery target."""


@dataclass(frozen=True)
class Target:
    url: str
    kind: str
    variant: str
    day: dt.date | None = None
    year: int | None = None


def _require(value, reason):
    if not value:
        raise CatalogRefused(reason)


def _reference(day):
    _require(type(day) is dt.date, "CATALOG_REFERENCE_DATE_REQUIRED")
    return day


def _parts(url):
    _require(
        isinstance(url, str) and url == url.strip() and bool(url),
        "CATALOG_URL_REQUIRED",
    )
    _require(
        not any(ord(c) <= 32 or ord(c) == 127 for c in url)
        and "\\" not in url
        and "%" not in url,
        "CATALOG_URL_ENCODING_REFUSED",
    )
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise CatalogRefused("CATALOG_URL_INVALID") from None
    _require(
        parsed.scheme == "https"
        and parsed.netloc == HOST
        and parsed.query == parsed.fragment == ""
        and "?" not in url
        and "#" not in url,
        "CATALOG_MEMBER_AUTHORITY_REQUIRED",
    )
    _require(
        parsed.path.startswith("/member/") and "//" not in parsed.path,
        "CATALOG_MEMBER_PATH_REQUIRED",
    )
    parts = parsed.path.split("/")[2:]
    _require(all(x not in {".", ".."} for x in parts), "CATALOG_TRAVERSAL_REFUSED")
    return parsed, parts


def _year(value):
    _require(re.fullmatch(r"[0-9]{4}", value) is not None, "CATALOG_YEAR_INVALID")
    year = int(value)
    _require(1900 <= year <= 2199, "CATALOG_YEAR_INVALID")
    return year


def _day(value, reference, year=None):
    _require(re.fullmatch(r"[0-9]{6}", value) is not None, "CATALOG_DATE_INVALID")
    yy, month, day = int(value[:2]), int(value[2:4]), int(value[4:])
    if year is None:
        base = reference.year - reference.year % 100 + yy
        year = min(
            (base - 100, base, base + 100), key=lambda y: abs(y - reference.year)
        )
    _require(year % 100 == yy, "CATALOG_PATH_YEAR_DIFFERS")
    try:
        return dt.date(year, month, day)
    except ValueError:
        raise CatalogRefused("CATALOG_DATE_INVALID") from None


def _agreement(folder, kind):
    folder, kind = folder.upper(), kind.upper()
    if folder in _PACK_FOLDERS:
        return kind == "JRDB" or re.fullmatch(r"PAC[A-Z0-9]*", kind) is not None
    return kind in _ALIASES.get(folder, frozenset({folder}))


def classify(url: str, reference_date: dt.date) -> Target:
    """Classify one explicit URL, refusing arbitrary host paths and ambiguous dates.

    Unknown *kinds* may be retained if their folder and advertised basename agree.
    Known pack/master aliases are explicit. No new master index is synthesized.
    """
    reference_date = _reference(reference_date)
    parsed, parts = _parts(url)
    if parts in (["dataindex.html"], ["new_index.php"], ["data", "index.html"]):
        return Target(url, "INDEX", "index")
    if (
        len(parts) == 3
        and re.fullmatch(r"[0-9]{8}", parts[0])
        and parts[1] == "tyokuzen"
    ):
        try:
            day = dt.datetime.strptime(parts[0], "%Y%m%d").date()
        except ValueError:
            raise CatalogRefused("CATALOG_DATE_INVALID") from None
        name = _NAMED_TYB.fullmatch(parts[2])
        if name:
            return Target(url, "TYB", "venue_" + name[1].lower(), day, day.year)
        regular = re.fullmatch(r"TYB([0-9]{6})\.zip", parts[2], re.I)
        _require(regular is not None, "CATALOG_INTRADAY_NAME_INVALID")
        _require(
            _day(regular[1], reference_date, day.year) == day,
            "CATALOG_INTRADAY_DATE_DIFFERS",
        )
        return Target(url, "TYB", "intraday", day, day.year)
    _require(
        len(parts) in {3, 4}
        and parts[0] in {"data", "datazip"}
        and _FOLDER.fullmatch(parts[1]) is not None,
        "CATALOG_DELIVERY_PATH_REQUIRED",
    )
    root, folder = parts[:2]
    directory_year = _year(parts[2]) if len(parts) == 4 else None
    name = parts[-1]
    if name in {"", "index.html"}:
        return Target(url, folder.upper(), "index", year=directory_year)
    archive = _ARCHIVE.fullmatch(name)
    if archive:
        kind, year = archive["kind"].upper(), _year(archive["year"])
        _require(
            _agreement(folder, kind)
            and (directory_year is None or directory_year == year),
            "CATALOG_FOLDER_OR_YEAR_DIFFERS",
        )
        return Target(url, kind, "archive", year=year)
    daily = _DAILY.fullmatch(name)
    _require(daily is not None, "CATALOG_ARCHIVE_NAME_INVALID")
    kind = daily["kind"].upper()
    _require(_agreement(folder, kind), "CATALOG_FOLDER_OR_YEAR_DIFFERS")
    day = _day(daily["date"], reference_date, directory_year)
    # Both recorded delivery roots have appeared in the official catalog. The
    # extension is not used to infer a different URL or a different file version.
    _require(root in {"data", "datazip"}, "CATALOG_DELIVERY_PATH_REQUIRED")
    return Target(url, kind, "daily", day, day.year)


class _Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() not in {"a", "area"}:
            return
        values = [v for k, v in attrs if k.lower() == "href" and v is not None]
        if len(values) == 1:
            self.links.append(values[0].strip())


def discover(
    raw: bytes | str, source_url: str, reference_date: dt.date
) -> tuple[Target, ...]:
    """Read saved metadata HTML without I/O; deduplicate explicit safe links only.

    Normal relative parent links are resolved against the supplied metadata URL;
    the final URL must still be inside an allowed member delivery path. A base
    tag, script, image, query, outside host, or unknown filename cannot widen it.
    """
    reference_date = _reference(reference_date)
    source = classify(source_url, reference_date)
    _require(source.variant == "index", "CATALOG_METADATA_SOURCE_REQUIRED")
    _require(isinstance(raw, (bytes, str)), "CATALOG_HTML_REQUIRED")
    # URL syntax is ASCII. cp932 decoding preserves ASCII links and lets old and
    # newly UTF-8 metadata coexist without interpreting Japanese display text.
    text = raw.decode("cp932", errors="replace") if isinstance(raw, bytes) else raw
    parser = _Links()
    parser.feed(text)
    targets = {}
    for link in parser.links:
        if (
            not link
            or link.startswith("#")
            or any(ord(c) <= 32 for c in link)
            or "\\" in link
            or "%" in link
        ):
            continue
        try:
            # Classify rejects all absolute dot segments. Resolve only genuinely
            # relative navigation; absolute traversal is never normalized away.
            relative = urlsplit(link)
            if relative.scheme or relative.netloc or link.startswith("/"):
                if any(p in {".", ".."} for p in relative.path.split("/")):
                    continue
            url = urljoin(source_url, link)
            target = classify(url, reference_date)
        except (CatalogRefused, ValueError):
            continue
        if target.url != source_url:
            targets[target.url] = target
    return tuple(targets[k] for k in sorted(targets))
