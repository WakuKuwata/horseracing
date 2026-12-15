import json
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import create_engine, text

from scripts.source_exclusive180 import history_collect as subject
from scripts.source_exclusive180.export import file_sha


def test_only_shared_throttle_table_can_be_read_or_written():
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE fetch_throttle_state (domain TEXT)"))
    with subject.throttle_database_only() as audit:
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO fetch_throttle_state(domain) VALUES ('test')")
            )
            assert (
                connection.execute(
                    text("SELECT count(*) FROM fetch_throttle_state")
                ).scalar_one()
                == 1
            )
            for sql in [
                "SELECT * FROM race_results",
                "UPDATE horses SET horse_id='x'",
                "CREATE TABLE anything (x int)",
            ]:
                with pytest.raises(
                    ValueError, match="BUSINESS_DATABASE_ACCESS_FORBIDDEN"
                ):
                    connection.execute(text(sql))
    assert audit["business_database_access"] == 3


@pytest.mark.parametrize(
    "target,attempts,expected_sends,reason",
    [
        ("https://example.invalid", 1, 0, "NON_OFFICIAL_HTTP_REFUSED"),
        ("https://www.jra.go.jp/test", 13, 12, "CAPTURE_REQUEST_LIMIT"),
    ],
)
def test_transport_cap_and_domain_guard_fail_before_send(
    tmp_path, monkeypatch, target, attempts, expected_sends, reason
):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    import horseracing_scrape.jra.navigate as navigation

    monkeypatch.setattr(subject, "ROOT", tmp_path)
    monkeypatch.setattr(subject, "strict_policy", lambda _: ({}, "policy"))
    sent = []
    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda request: (
            sent.append(request),
            httpx.Response(
                200, text="ok", headers={"Set-Cookie": "anonymous=temporary; Path=/"}
            ),
        )[1]
    )
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: real_client(transport=transport, **kwargs)
    )

    class Walker:
        def __init__(self, fetcher, date):
            self.fetcher = fetcher

        def day_pages(self, route):
            for _ in range(attempts):
                self.fetcher._client.get(target)
            return []

    monkeypatch.setattr(navigation, "Walker", Walker)
    store = ArtifactStore(tmp_path)
    plan = {
        "source_code_sha256": file_sha(subject.__file__),
        "policy_path": str(tmp_path / "policy"),
        "policy_sha256": "policy",
        "day": "2026-11-15",
        "http_request_limit": 12,
        "allowed_domains": ["www.jra.go.jp"],
        "expected_venues": ["03", "05", "08"],
    }
    result = subject.capture(
        (store, None, SimpleNamespace(policy=SimpleNamespace()), plan)
    )
    assert len(sent) == expected_sends
    assert all("Cookie" not in request.headers for request in sent)
    # The over-budget attempt reaches the hook, has its cookie removed, then
    # fails before the transport sends it.
    assert result["anonymous_cookie_headers_removed"] == (
        attempts - 1 if expected_sends else 0
    )
    assert result["failure"] == reason
    assert result["business_database_writes"] == 0
    assert (
        json.loads(store.path("capture-receipt.json").read_text())["status"]
        == "OFFICIAL_HISTORY_CAPTURE_INCOMPLETE"
    )
