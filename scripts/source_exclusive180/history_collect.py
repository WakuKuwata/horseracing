"""Bounded official-results raw capture; shared throttle is the only writable DB table."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from scripts.source_exclusive180.export import ROOT, file_sha, require
from scripts.source_exclusive180.manual import (
    OfficialPolicy,
    PrivateProfile,
    read_profile,
    strict_policy,
)


@contextmanager
def throttle_database_only():
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    attempts = {"business_database_access": 0}

    def guard(conn, cursor, statement, parameters, context, many):
        sql = statement.lower()
        tables = set(
            re.findall(r"\b(?:from|into|update|join)\s+([a-z_][a-z_0-9.]*)", sql)
        )
        permitted = tables <= {"fetch_throttle_state"}
        permitted &= sql.strip().startswith(
            ("select", "show", "insert", "update", "delete")
        )
        if sql.strip().startswith(("insert", "update", "delete")):
            permitted &= tables == {"fetch_throttle_state"}
        permitted &= not re.search(
            r"\b(id_mappings|race_horses|race_results|horses|jockeys|trainers|ingestion_jobs|races)\b",
            sql,
        )
        if not permitted:
            attempts["business_database_access"] += 1
            raise ValueError("BUSINESS_DATABASE_ACCESS_FORBIDDEN")

    event.listen(Engine, "before_cursor_execute", guard)
    try:
        yield attempts
    finally:
        event.remove(Engine, "before_cursor_execute", guard)


def prepare(
    *,
    out,
    private_profile=None,
    database_url=None,
    prior_receipt=None,
    day=dt.date(2026, 11, 15),
    policy_path=ROOT / "config/source-exclusive180.json",
):
    from horseracing_scrape.jra.policy import validate_startup
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    policy, policy_sha = strict_policy(policy_path)
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date()
    require(
        today > day and today.isoformat() not in policy["capture_only_dates"],
        "POST_RACEDAY_CAPTURE_REQUIRED",
    )
    if private_profile is not None:
        profile = read_profile(private_profile)
    else:
        from sqlalchemy.engine import make_url
        from sqlalchemy import create_engine, text

        require(database_url is not None, "EXPLICIT_LIMITER_DATABASE_REQUIRED")
        url = make_url(database_url)
        require(
            url.host in {"localhost", "127.0.0.1"}
            and url.port == 15432
            and url.database == "horseracing"
            and not url.query,
            "LIMITER_ENDPOINT_BINDING_REFUSED",
        )
        engine = create_engine(url)
        with throttle_database_only():
            with engine.connect() as connection:
                database, role = connection.execute(
                    text("SELECT current_database(),current_user")
                ).one()
                require(
                    database == url.database and role == url.username,
                    "LIMITER_DATABASE_IDENTITY_DIFFERS",
                )
        engine.dispose()
        profile = PrivateProfile(database_url, database, role)
    with throttle_database_only():
        context = validate_startup(policy_path=policy_path, database_url=profile.url)
    store = ArtifactStore(out, owner_root=ROOT)
    prior_requests = 0
    if prior_receipt is not None:
        prior = json.loads(Path(prior_receipt).read_text())
        require(
            prior["status"] == "OFFICIAL_HISTORY_CAPTURE_INCOMPLETE"
            and prior["failure"] == "AUTHENTICATED_REQUEST_FORBIDDEN",
            "UNAPPROVED_CAPTURE_RESUME",
        )
        prior_requests = len(prior["requests"])
        require(prior_requests == 1, "CAPTURE_PRIOR_BUDGET_DIFFERS")
    plan = {
        "status": "OFFICIAL_HISTORY_CAPTURE_PREPARED",
        "day": day.isoformat(),
        "expected_venues": ["03", "05", "08"],
        "http_request_limit": 12 - prior_requests,
        "cumulative_request_limit": 12,
        "prior_http_requests": prior_requests,
        "prior_receipt_sha256": file_sha(prior_receipt) if prior_receipt else None,
        "resume_reason": "Anonymous cookie response was automatically stored; remove Cookie before send without using its value"
        if prior_receipt
        else None,
        "expected_content_post_requests": 7,
        "allowed_domains": ["www.jra.go.jp", "jra.go.jp"],
        "minimum_interval_seconds": context.interval_s,
        "shared_limiter_ping_verified": True,
        "limiter_database": profile.database,
        "limiter_role": profile.role,
        "policy_path": str(policy_path),
        "policy_sha256": policy_sha,
        "source_code_sha256": file_sha(__file__),
        "authentication": "none; cookie and authorization headers forbidden",
        "navigation": "fresh official result index -> day links -> all-race result pages; never replay cached dynamic cname",
        "database_business_reads": 0,
        "database_business_writes": 0,
        "permitted_database_write_table": "fetch_throttle_state",
        "old_alias_or_mapping_reads": 0,
        "new_fits": 0,
        "raw_only": True,
        "prepared_at": dt.datetime.now(dt.UTC),
    }
    if store.path("capture-plan.json").exists():
        previous = store.read_json("capture-plan.json")
        require(
            all(
                previous.get(key) == value
                for key, value in plan.items()
                if key != "prepared_at"
            ),
            "CAPTURE_PREPARATION_CHANGED",
        )
        plan = previous
    else:
        store.write_json("capture-plan.json", plan)
    return store, profile, context, plan


def capture(prepared):
    import httpx
    from horseracing_scrape import robots_cache
    from horseracing_scrape.jra.fetch import JraFetcher, USER_AGENT
    from horseracing_scrape.jra.navigate import Walker
    from horseracing_scrape.jra.parse.results import parse_results_day

    store, profile, context, plan = prepared
    del profile
    require(file_sha(__file__) == plan["source_code_sha256"], "CAPTURE_SOURCE_CHANGED")
    require(not store.path("capture-receipt.json").exists(), "CAPTURE_ALREADY_RECORDED")
    requests, responses = [], []
    anonymous_cookies_removed = 0
    policy_path = Path(plan["policy_path"])

    def request_guard(request):
        nonlocal anonymous_cookies_removed
        parsed = urlsplit(str(request.url))
        require(
            parsed.scheme == "https"
            and parsed.hostname in plan["allowed_domains"]
            and not parsed.username
            and not parsed.password,
            "NON_OFFICIAL_HTTP_REFUSED",
        )
        require(
            not request.headers.get("Authorization"), "AUTHENTICATED_REQUEST_FORBIDDEN"
        )
        if "Cookie" in request.headers:
            del request.headers["Cookie"]
            anonymous_cookies_removed += 1
        require(
            strict_policy(policy_path)[1] == plan["policy_sha256"],
            "CAPTURE_POLICY_CHANGED",
        )
        require(len(requests) < plan["http_request_limit"], "CAPTURE_REQUEST_LIMIT")
        requests.append(
            {
                "method": request.method,
                "url_sha256": hashlib.sha256(str(request.url).encode()).hexdigest(),
                "started_at": dt.datetime.now(dt.UTC).isoformat(),
            }
        )
        print(
            json.dumps(
                {
                    "stage": "OFFICIAL_HISTORY_CAPTURE_REQUEST",
                    "requests": len(requests),
                    "limit": plan["http_request_limit"],
                }
            ),
            flush=True,
        )

    def response_note(response):
        responses.append(
            {
                "status": response.status_code,
                "completed_at": dt.datetime.now(dt.UTC).isoformat(),
            }
        )

    status, failure, files = "OFFICIAL_HISTORY_CAPTURE_INCOMPLETE", None, []
    with throttle_database_only() as audit:
        with httpx.Client(
            follow_redirects=False,
            timeout=30.0,
            headers={"User-Agent": USER_AGENT},
            event_hooks={"request": [request_guard], "response": [response_note]},
        ) as client:
            fetcher = JraFetcher(
                policy=OfficialPolicy(
                    context.policy, policy_path, plan["policy_sha256"]
                ),
                client=client,
                archive_dir=store.path("raw"),
                robots_cache_store=robots_cache.shared_cache(),
            )
            try:
                walker = Walker(fetcher, date=dt.date.fromisoformat(plan["day"]))
                pages = walker.day_pages("results")
                venues = set()
                for day_link, response in pages:
                    page = parse_results_day(
                        response.text, expected_date=day_link.race_date
                    )
                    require(
                        all(
                            block.state in {"published", "cancelled"}
                            for block in page.races
                        ),
                        "OFFICIAL_RESULT_PAGE_NOT_COMPLETE",
                    )
                    require(
                        len(page.races) == 12
                        and page.venue_code == day_link.venue_code,
                        "OFFICIAL_RESULT_PAGE_SCOPE_DIFFERS",
                    )
                    venues.add(page.venue_code)
                    name = f"results-{page.venue_code}.html"
                    store.write_bytes(name, response.raw)
                    files.append(
                        {
                            "path": str(store.path(name)),
                            "sha256": response.raw_sha256,
                            "kind": "results",
                            "source": "jra_official",
                            "day": plan["day"],
                            "venue": page.venue_code,
                            "fetched_at": response.fetched_at,
                            "published_races": len(page.published()),
                        }
                    )
                require(
                    venues == set(plan["expected_venues"]),
                    "OFFICIAL_RESULT_VENUES_INCOMPLETE",
                )
                status = "OFFICIAL_HISTORY_RAW_CAPTURED"
            except Exception as error:
                message = str(error)
                failure = (
                    message
                    if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", message)
                    else type(error).__name__
                )
    require(file_sha(__file__) == plan["source_code_sha256"], "CAPTURE_SOURCE_CHANGED")
    receipt = {
        "status": status,
        "failure": failure,
        "day": plan["day"],
        "requests": requests,
        "responses": responses,
        "raw_files": files,
        "source_code_sha256": plan["source_code_sha256"],
        "policy_sha256": plan["policy_sha256"],
        "business_database_access_attempts": audit["business_database_access"],
        "anonymous_cookie_headers_removed": anonymous_cookies_removed,
        "cumulative_http_requests": plan.get("prior_http_requests", 0) + len(requests),
        "business_database_writes": 0,
        "old_alias_or_mapping_reads": 0,
        "new_fits": 0,
    }
    store.write_json("capture-receipt.json", receipt)
    print(
        json.dumps(
            {
                "status": status,
                "requests": len(requests),
                "raw_results_pages": len(files),
                "failure": failure,
            }
        ),
        flush=True,
    )
    return receipt
