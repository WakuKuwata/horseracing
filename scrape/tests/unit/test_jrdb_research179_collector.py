import datetime as dt

from horseracing_scrape.jrdb.research179.collector import build_capture_plan, collect
from tests._jrdb_research179_synth import archive, row


class MemoryStore:
    def __init__(self):
        self.blobs, self.docs = {}, {}

    def put_blob(self, raw):
        import hashlib

        sha = hashlib.sha256(raw).hexdigest()
        self.blobs[sha] = raw
        return sha

    def write_json(self, path, doc):
        if path in self.docs:
            assert self.docs[path] == doc
        self.docs[path] = doc


class Fetcher:
    def __init__(self, raw):
        self.raw, self.requests_sent = raw, 0

    def get(self, url):
        from horseracing_scrape.jrdb.fetch import FetchedFile, source_url_sha256

        self.requests_sent += 1
        return FetchedFile(
            source_url_sha256(url),
            url.rsplit("/", 1)[-1],
            self.raw,
            dt.datetime(2026, 11, 11, 20, tzinfo=dt.UTC),
            None,
            len(self.raw),
        )


def test_no_guessed_archive_or_request_during_dry_run():
    plan = build_capture_plan(["CYB"], "2026-01-01", "2026-11-08")
    assert plan["targets"] == [] and plan["unresolved"]
    plan = build_capture_plan(["CYB"], "2026-01-01", "2026-11-08", confirmed_years={"CYB": [2026]})
    fetcher = Fetcher(b"unused")
    out = collect(plan, fetcher=fetcher, store=MemoryStore(), dry_run=True)
    assert out["requests_sent"] == 0 and fetcher.requests_sent == 0


def test_yearly_archive_member_provenance_and_no_business_writer():
    raw = archive(
        {
            "CYB261107.txt": row("CYB", {"quantity_grade": "A"}),
            "CYB261108.txt": row("CYB", {"quantity_grade": "B"}),
        }
    )
    plan = build_capture_plan(["CYB"], "2026-01-01", "2026-11-08", confirmed_years={"CYB": [2026]})
    store, fetcher = MemoryStore(), Fetcher(raw)
    out = collect(plan, fetcher=fetcher, store=store)
    assert out["requests_sent"] == 1 and out["members"] == 2
    assert len(out["member_receipts"]) == 2
    assert all(
        item["edition"] == "archive" and item["source_stage"] == "YEARLY_ARCHIVE"
        for item in out["member_receipts"]
    )
    assert len(store.blobs) == 3
    assert "jrdb.com" not in str(out)


def test_existing_text_is_imported_without_fetched_timestamp(tmp_path):
    existing = tmp_path / "KYI261107.txt"
    existing.write_bytes(row("KYI", {"blood_reg_no": "20123456"}))
    plan = build_capture_plan(["KYI"], "2026-11-07", "2026-11-07", existing_files=[existing])
    out = collect(plan, fetcher=Fetcher(b"unused"), store=MemoryStore())
    assert out["requests_sent"] == 0
    assert out["member_receipts"][0]["fetched_at"] is None
    assert out["member_receipts"][0]["imported_at"] is not None


def test_daily_member_must_match_exact_requested_kind_and_date_but_raw_is_kept():
    import hashlib

    files = {"CYB261108.txt": row("CYB"), "CYB261109.txt": row("CYB"), "CHA261108.txt": row("CHA")}
    plan = build_capture_plan(
        ["CYB", "CHA"], "2026-11-08", "2026-11-09", confirmed_daily_dates={"CYB": ["2026-11-08"]}
    )
    store = MemoryStore()
    out = collect(plan, fetcher=Fetcher(archive(files)), store=store)
    assert out["members"] == 1
    member = out["member_receipts"][0]
    assert member["requested_kind"] == "CYB"
    assert member["requested_date"] == "2026-11-08"
    assert member["target_match"] is True
    assert [x["reason"] for x in out["errors"]] == ["TARGET_MISMATCH", "TARGET_MISMATCH"]
    assert all(hashlib.sha256(raw).hexdigest() in store.blobs for raw in files.values())


def test_annual_member_must_match_requested_year_and_kind():
    files = {"CYB261108.txt": row("CYB"), "CYB251108.txt": row("CYB"), "CHA261108.txt": row("CHA")}
    plan = build_capture_plan(
        ["CYB", "CHA"], "2025-01-01", "2026-11-08", confirmed_years={"CYB": [2026]}
    )
    out = collect(plan, fetcher=Fetcher(archive(files)), store=MemoryStore())
    assert out["members"] == 1
    assert out["member_receipts"][0]["requested_year"] == 2026
    assert out["member_receipts"][0]["target_match"] is True
    assert [x["reason"] for x in out["errors"]] == ["TARGET_MISMATCH", "TARGET_MISMATCH"]
