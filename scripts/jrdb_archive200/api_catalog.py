"""Pure JRDB-API request catalog, checked against official documentation.

No keys, HTTP, disk access, pagination guess, or ID translation live here.
Endpoint pages use some generic parameter tables; the official data guide gives
the more specific tka/no-parameters and dse/no-racedate contracts used below.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import re
from collections.abc import Mapping, Sequence

DOCS = "https://api.jrdb.com/docs"
GUIDE = "https://api.jrdb.com/guide/jrdb-data-guide.md"
BULK = DOCS + "/bulk"
REQUEST_SPEC = DOCS + "/request-response"
MAX_LIMIT = 50_000
MAX_RANGE_DAYS = 365
# A local conservative scheduling recommendation, NOT a published API quota.
RECOMMENDED_INTERVAL_SECONDS = 5
PUBLISHED_REQUESTS_PER_MINUTE = None


class ApiCatalogRefused(ValueError):
    pass


@dataclass(frozen=True)
class Endpoint:
    endpoint: str
    family: str
    first_date: dt.date | None
    span_days: int | None
    parameters: tuple[str, ...]
    documentation_url: str
    max_range_days: int | None = None
    limit: int | None = None
    master_key: str | None = None
    allow_all: bool = False
    first_date_basis: str | None = None
    span_basis: str | None = None


def _history(
    endpoint,
    *,
    span_days,
    first_date=dt.date(1999, 1, 1),
    span_basis="official guide section8 recommended window",
):
    params = ("start_racedate", "end_racedate", "racekey", "limit")
    if endpoint != "dse":
        params += ("racedate",)
    if endpoint == "dpd_gear":
        params += ("changed_only",)
    return Endpoint(
        endpoint=endpoint,
        family="history",
        first_date=first_date,
        span_days=span_days,
        parameters=params,
        documentation_url=DOCS + "/endpoints/history/" + endpoint,
        max_range_days=MAX_RANGE_DAYS,
        limit=MAX_LIMIT,
        first_date_basis=(
            "dpd_gear derives from dpd; same table/date restrictions; not a separately advertised bulk file"
            if endpoint == "dpd_gear"
            else "official bulk coverage year/month lower bound; not a promise of nonempty records on this date"
        ),
        span_basis=span_basis,
    )


HISTORY = {
    "dka": _history(
        "dka",
        span_days=365,
        span_basis="local policy: low-volume holding-day rows; official global365-day cap",
    ),
    "dse": _history("dse", span_days=90),
    "dra": _history("dra", span_days=365),
    "dky": _history("dky", span_days=60),
    "dpd": _history("dpd", span_days=90, first_date=dt.date(2007, 10, 1)),
    "dpd_gear": _history(
        "dpd_gear",
        span_days=30,
        first_date=dt.date(2007, 10, 1),
        span_basis="local conservative30-day window for nested gear; official same range/limit rules as dpd",
    ),
    "dzk": _history("dzk", span_days=14),
    "dhj": _history("dhj", span_days=365),
}
CURRENT = {
    endpoint: Endpoint(
        endpoint=endpoint,
        family="current",
        first_date=None,
        span_days=None,
        parameters=(
            ()
            if endpoint == "tka"
            else ("racedate",)
            if endpoint == "tra"
            else ("racedate", "racekey")
        )
        + (("changed_only",) if endpoint == "tpd_gear" else ()),
        documentation_url=DOCS + "/endpoints/today/" + endpoint,
        allow_all=endpoint == "tka",
    )
    for endpoint in (
        "tka",
        "tra",
        "tky",
        "tze",
        "tzk",
        "tcy",
        "tch",
        "tpd",
        "tpd_gear",
        "tse",
        "thj",
    )
}
MASTERS = {
    endpoint: Endpoint(
        endpoint=endpoint,
        family="master",
        first_date=None,
        span_days=None,
        parameters=(key,),
        master_key=key,
        allow_all=endpoint != "muk",
        documentation_url=DOCS + "/endpoints/master/" + endpoint,
    )
    for endpoint, key in (
        ("muk", "horse_id"),
        ("mjk", "jockey_cd"),
        ("mtn", "trainer_cd"),
    )
}


def _require(value, reason):
    if not value:
        raise ApiCatalogRefused(reason)


def _date(value):
    if type(value) is dt.date:
        return value
    if isinstance(value, str):
        try:
            if re.fullmatch(r"[0-9]{8}", value):
                return dt.datetime.strptime(value, "%Y%m%d").date()
            if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                return dt.date.fromisoformat(value)
        except ValueError:
            pass
    raise ApiCatalogRefused("API_CATALOG_DATE_REQUIRED")


def _period(endpoint, start, end):
    _require(endpoint in HISTORY, "API_HISTORY_ENDPOINT_REQUIRED")
    spec = HISTORY[endpoint]
    start, end = _date(start), _date(end)
    _require(start <= end, "API_HISTORY_DATE_ORDER_INVALID")
    _require(start >= spec.first_date, "API_HISTORY_BEFORE_DOCUMENTED_COVERAGE")
    return spec, start, end


def history_body(endpoint, start, end):
    """Explicit inclusive date range: never omit an end or silently widen a query."""
    spec, start, end = _period(endpoint, start, end)
    _require(
        (end - start).days + 1 <= spec.max_range_days,
        "API_HISTORY_RANGE_EXCEEDS_365_DAYS",
    )
    body = {
        "start_racedate": start.strftime("%Y%m%d"),
        "end_racedate": end.strftime("%Y%m%d"),
        "limit": spec.limit,
    }
    if endpoint == "dpd_gear":
        # true filters AFTER limit; it would both lose unchanged rows and hide
        # truncation when attempting a full accessible-data inventory.
        body["changed_only"] = False
    return body


def current_body(endpoint, day):
    _require(endpoint in CURRENT, "API_CURRENT_ENDPOINT_REQUIRED")
    day = _date(day)
    if endpoint == "tka":
        return {}  # Official guide: all current-week holding records, no filter.
    body = {"racedate": day.strftime("%Y%m%d")}
    if endpoint == "tpd_gear":
        body["changed_only"] = False
    return body


def history_windows(endpoint, start, end):
    """Recommended bounded windows, disjoint/inclusive and split at year edges.

    Window size is not evidence of completeness. A response reaching limit must
    remain incomplete until further subdivision succeeds.
    """
    spec, start, end = _period(endpoint, start, end)
    windows = []
    while start <= end:
        last = min(
            start + dt.timedelta(days=spec.span_days - 1),
            dt.date(start.year, 12, 31),
            end,
        )
        windows.append((start, last))
        start = last + dt.timedelta(days=1)
    return tuple(windows)


def split_history(endpoint, start, end):
    """Pure subdivision plan after truncation/size trouble; sends no retry itself."""
    _spec, start, end = _period(endpoint, start, end)
    _require(start < end, "API_SINGLE_DAY_LIMIT_REQUIRES_EXPLICIT_RACE_KEYS")
    mid = start + dt.timedelta(days=(end - start).days // 2)
    return ((start, mid), (mid + dt.timedelta(days=1), end))


_HORSE_SOURCES = frozenset(
    {
        "tky",
        "tze",
        "tzk",
        "tcy",
        "tch",
        "tpd",
        "tpd_gear",
        "tse",
        "dse",
        "dky",
        "dpd",
        "dpd_gear",
        "dzk",
        "muk",
    }
)


def _id_fields(endpoint):
    """Only names explicitly documented on these endpoint response schemas."""
    fields = []
    if endpoint in _HORSE_SOURCES:
        fields.append(("horse_id", "muk", "horse_id"))
    if endpoint in {"tky", "dky", "mjk"}:
        fields.append(("jockey_cd", "mjk", "jockey_cd"))
    if endpoint in {"tky", "dky", "mtn"}:
        fields.append(("trainer_cd", "mtn", "trainer_cd"))
    if endpoint in {"tse", "dse"}:
        fields.append(("winner_horse_id", "muk", "horse_id"))
    if endpoint == "tze":
        fields.extend(
            (f"race_back_{n}_winner_horse_id", "muk", "horse_id") for n in range(1, 6)
        )
    if endpoint in {"tzk", "dzk"}:
        fields.extend(
            (f"race_back_{n}_jockey_cd", "mjk", "jockey_cd") for n in range(1, 6)
        )
    return fields


def master_targets(endpoint, response_rows):
    """Derive targets only from explicit, validated response IDs; never enumerate.

    Opaque12-character horse IDs are not old8/10-digit registration numbers.
    Missing IDs yield no target; malformed nonempty identifiers are refused so
    they cannot silently become a claim that all available masters were queued.
    """
    _require(
        endpoint in {**CURRENT, **HISTORY, **MASTERS},
        "API_DOCUMENTED_ENDPOINT_REQUIRED",
    )
    _require(
        isinstance(response_rows, Sequence)
        and not isinstance(response_rows, (str, bytes, bytearray)),
        "API_RESPONSE_ROWS_REQUIRED",
    )
    found = set()
    for row in response_rows:
        _require(isinstance(row, Mapping), "API_RESPONSE_ROW_OBJECT_REQUIRED")
        for field, target, key in _id_fields(endpoint):
            value = row.get(field)
            if value is None or value == "":
                continue
            _require(isinstance(value, str), "API_OPAQUE_IDENTIFIER_STRING_REQUIRED")
            value = value.strip()
            if not value:
                continue
            pattern = r"[A-Za-z0-9]{12}" if target == "muk" else r"[0-9]{5}"
            _require(
                re.fullmatch(pattern, value) is not None,
                "API_IDENTIFIER_FORMAT_INVALID",
            )
            found.add((target, key, value))
    return tuple((target, {key: value}) for target, key, value in sorted(found))
