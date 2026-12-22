"""Stage verified JRA calendars and a disabled next-season serving draft."""

import argparse
import calendar as civil_calendar
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from horseracing_eval.source_calendar180 import CONTRACT_SHA, VERSION, validate_official_calendar_receipt
from scripts.jrdb_morning184 import common as C


OUT = C.ROOT / "artifacts/sk-10am-purchase-live/winner-releases/annual/2027"
ACTIVE_MODEL = C.ROOT / "config/source-exclusive-model180.json"
ACTIVE_MORNING = C.ROOT / "config/jrdb-morning184.json"
ACTIVE_RELEASE = C.ROOT / "artifacts/sk-10am-purchase-live/release.json"
VENUES = {name: f"{n:02d}" for n, name in enumerate(("札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉"), 1)}
JRA = "https://www.jra.go.jp"
ICS = JRA + "/keiba/common/calendar/jrakaisai{year}.zip"
PROGRAM_2027 = JRA + "/news/202609/092805.html"
MONTH_2027 = JRA + "/keiba/common/calendar/json/2027{month:02d}.json"
AMENDMENTS_2026 = (
    ("https://www.jra.go.jp/news/202602/020903.html", ("東京競馬", "京都競馬", "2月10日"),
     {"2026-02-08": ("05", "08")}, {"2026-02-10": ("05", "08")}),
    ("https://www.jra.go.jp/news/202609/092105.html", ("中山競馬", "代替競馬", "9月22日"),
     {"2026-09-21": ("06",)}, {"2026-09-22": ("06",)}),
    ("https://www.jra.go.jp/news/202611/112301.html", ("11月30日", "5回東京", "12競走"),
     {}, {"2026-11-30": ("05",)}),
)


def ref(path):
    return {"path": str(path.resolve()), "sha256": C.file_sha(path)}


def verify_original(raw):
    return C.file_sha(raw["path"]) == raw["sha256"]


def get_original(output, url, name, media):
    path = output / "jra-calendar-originals" / name
    receipt = path.with_name(path.name + ".json")
    if receipt.exists():
        original = C.sealed(C.read(receipt), "download_sha")
        C.require(original["source_url"] == url and original["http_status"] == 200
                  and original["media_type"] in media and verify_original(original), "ANNUAL_CALENDAR_ORIGINAL_CHANGED")
        return original
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / "download"
        result = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--max-time", "20", "--output", str(candidate),
             "--write-out", "%{http_code}\n%{content_type}\n%{url_effective}", url],
            check=True, capture_output=True, text=True,
        )
        status, content, effective_url = result.stdout.splitlines()
        content_type = content.split(";", 1)[0]
        C.require(status == "200" and effective_url == url and content_type in media and candidate.stat().st_size > 0,
                  "ANNUAL_CALENDAR_HTTP_ORIGIN_INVALID")
        candidate.chmod(0o600)
        with candidate.open("rb") as stream:
            os.fsync(stream.fileno())
        try:
            os.link(candidate, path)
        except FileExistsError:
            C.require(C.file_sha(candidate) == C.file_sha(path), "ANNUAL_CALENDAR_ORIGINAL_CHANGED")
        original = C.seal({**ref(path), "source_url": url, "source": "jra_official", "http_status": 200,
                           "media_type": content_type, "observed_at": datetime.now(UTC).isoformat()}, "download_sha")
        C.write(receipt, original, immutable=True)
    interval = C.read(C.read(ACTIVE_MORNING)["policy_path"])["jra_official_interval_seconds"]
    time.sleep(interval)
    return original


def annual_events(raw, year):
    with ZipFile(BytesIO(raw)) as archive:
        info = archive.getinfo(f"jrakaisai{year}.ics")
        C.require(info.file_size < 100_000, "ANNUAL_CALENDAR_ICS_TOO_LARGE")
        text = archive.read(info).decode("utf-8-sig")
    text = re.sub(r"\r?\n[ \t]", "", text)
    C.require(text.startswith("BEGIN:VCALENDAR") and text.rstrip().endswith("END:VCALENDAR")
              and f"X-WR-CALNAME:{year}kaisai" in text and "X-WR-TIMEZONE:Asia/Tokyo" in text,
              "ANNUAL_CALENDAR_ICS_HEADER_INVALID")
    days = defaultdict(set)
    events = re.findall(r"BEGIN:VEVENT\r?\n(.*?)END:VEVENT", text, flags=re.S)
    C.require(bool(events) and len(events) == text.count("BEGIN:VEVENT"), "ANNUAL_CALENDAR_ICS_EVENTS_INVALID")
    for event in events:
        start, end = (date.fromisoformat(re.search(rf"^{key};VALUE=DATE:(\d{{8}})\r?$", event, re.M)[1])
                      for key in ("DTSTART", "DTEND"))
        name = re.search(r"^SUMMARY:([^\r\n]+)競馬\r?$", event, re.M)[1]
        C.require(name in VENUES and start.year == year and end.year == year and 1 <= (end - start).days <= 4,
                  "ANNUAL_CALENDAR_ICS_MEETING_INVALID")
        for day in range((end - start).days):
            stamp = (start + timedelta(days=day)).isoformat()
            venue = VENUES[name]
            C.require(venue not in days[stamp], "ANNUAL_CALENDAR_ICS_MEETING_DUPLICATE")
            days[stamp].add(venue)
    return dict(days)


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def html_text(path):
    body = Path(path).read_bytes()
    encoding = "utf-8-sig" if re.search(rb"charset\s*=\s*['\"]?utf-8", body[:10_000], re.I) else "cp932"
    parser = VisibleText()
    parser.feed(body.decode(encoding))
    return "".join(parser.parts)


def venue_counts(days):
    return dict(Counter(code for codes in days.values() for code in codes))


def training_dates(output, active):
    ics = get_original(output, ICS.format(year=2026), "jrakaisai2026.zip", {"application/zip"})
    days = annual_events(Path(ics["path"]).read_bytes(), 2026)
    C.require(len(days) == 108 and sum(map(len, days.values())) == 288, "ANNUAL_CALENDAR_2026_BASE_TOTAL_DIFFERS")
    original_calendar = C.read(active["official_calendar_path"])
    C.require(C.file_sha(active["official_calendar_path"]) == active["official_calendar_file_sha"]
              and original_calendar == active["official_calendar"], "ANNUAL_CALENDAR_ACTIVE_TAIL_DIFFERS")
    validate_official_calendar_receipt(original_calendar, raw_verify=verify_original)
    originals, amended = [ics], {}
    for url, terms, remove, add in AMENDMENTS_2026:
        notice = get_original(output, url, url.rsplit("/", 1)[1], {"text/html"})
        source = html_text(notice["path"])
        C.require(all(term in source for term in terms), "ANNUAL_CALENDAR_OFFICIAL_AMENDMENT_DIFFERS")
        originals.append(notice)
        for stamp, codes in remove.items():
            C.require(set(codes) <= days[stamp], "ANNUAL_CALENDAR_OFFICIAL_AMENDMENT_DIFFERS")
            days[stamp].difference_update(codes)
            amended[stamp] = notice
        for stamp, codes in add.items():
            C.require(not (set(codes) & days.get(stamp, set())), "ANNUAL_CALENDAR_OFFICIAL_AMENDMENT_DIFFERS")
            days.setdefault(stamp, set()).update(codes)
            amended[stamp] = notice
    active_tail = {d: sorted(v) for d, v in days.items() if d >= original_calendar["coverage_from"] and v}
    C.require(active_tail == original_calendar["venues_by_day"] and len(days) == 111 and sum(map(len, days.values())) == 289,
              "ANNUAL_CALENDAR_2026_RECONCILIATION_FAILED")
    return days, originals, amended, ref(Path(active["official_calendar_path"]))


def forecast_dates(output):
    ics = get_original(output, ICS.format(year=2027), "jrakaisai2027.zip", {"application/zip"})
    days = annual_events(Path(ics["path"]).read_bytes(), 2027)
    announcement = get_original(output, PROGRAM_2027, "092805.html", {"text/html"})
    source = html_text(announcement["path"])
    totals = {}
    for venue, code in VENUES.items():
        match = re.search(rf"{venue}競馬\s*\d+開催\s*(\d+)日", source)
        C.require(match is not None, "ANNUAL_CALENDAR_OFFICIAL_VENUE_TOTAL_MISSING")
        totals[code] = int(match[1])
    C.require(len(days) == 112 and min(days) == "2027-01-04" and max(days) == "2027-12-28"
              and venue_counts(days) == totals, "ANNUAL_CALENDAR_2027_OFFICIAL_TOTAL_DIFFERS")
    originals = [ics, announcement]
    for month in (1, 12):
        evidence = get_original(output, MONTH_2027.format(month=month), f"2027{month:02d}.json", {"application/json", "text/json", "text/plain"})
        (page,) = json.loads(Path(evidence["path"]).read_bytes())
        C.require(int(page["month"]) == month, "ANNUAL_CALENDAR_MONTH_DIFFERS")
        named = {f"2027-{month:02d}-{int(row['date']):02d}": {VENUES[re.sub(r"^\d+回", "", race["name"])]
                  for detail in row["info"] for race in detail["race"]} for row in page["data"]}
        expected = {day: values for day, values in days.items() if day.startswith(f"2027-{month:02d}-")}
        C.require({day: values for day, values in named.items() if values} == expected, "ANNUAL_CALENDAR_MONTH_DIFFERS")
        originals.append(evidence)
    return days, originals


def calendar_receipt(year, days, originals, amended, output, *, predecessor=None):
    ics = originals[0]
    cells = []
    schedule = {}
    for month in range(1, 13):
        for day in range(1, civil_calendar.monthrange(year, month)[1] + 1):
            stamp = date(year, month, day).isoformat()
            venues = sorted(days.get(stamp, []))
            if venues:
                schedule[stamp] = venues
            source = amended.get(stamp, ics)
            basis = "JRA official cancellation/reschedule notice applied to annual iCalendar" if stamp in amended else (
                "JRA official full-year all-day VEVENT covers date" if venues else "JRA official full-year schedule has no VEVENT covering date"
            )
            cells.append({"day": stamp, "venues": venues, "state": "scheduled" if venues else "closed",
                          "raw_sha256": source["sha256"], "evidence_ref": f"{basis} {stamp}"})
    body = {"status": "OFFICIAL_CALENDAR_VERIFIED", "source": "jra_official", "source_contract_sha": CONTRACT_SHA,
            "source_contract_version": VERSION, "source_year": year, "coverage_from": f"{year}-01-01",
            "coverage_through": f"{year}-12-31", "venues_by_day": schedule, "raw_files": originals,
            "calendar_day_proof": {"status": "COMPLETE", "basis": "OFFICIAL_SOURCE_CELLS", "unknown_days": [], "days": cells},
            "venue_days": sum(map(len, schedule.values())), "scheduled_days": len(schedule),
            "first_meeting": min(schedule), "last_meeting": max(schedule), "schedule_is_planned_not_result_completion": True,
            "inferred_from_weekday": False, "policy_dates_used_as_calendar": False}
    if predecessor is not None:
        body["verified_active_calendar_tail"] = predecessor
    receipt = C.seal(body, "receipt_sha")
    validate_official_calendar_receipt(receipt, raw_verify=verify_original)
    return C.write(output, receipt, immutable=True)


def prepare(output=OUT):
    output = Path(output).resolve()
    with C.lock(output / "annual-calendar.lock"):
        active = C.sealed(C.read(ACTIVE_MODEL), "activation_sha")
        morning = C.sealed(C.read(ACTIVE_MORNING), "settings_sha")
        release = C.sealed(C.read(ACTIVE_RELEASE), "release_sha")
        policy_path = Path(morning["policy_path"])
        policy = C.read(policy_path)
        C.require(C.file_sha(policy_path) == morning["policy_file_sha"] and active["model_year"] == 2026,
                  "ANNUAL_CALENDAR_ACTIVE_SETTINGS_DIFFERS")
        training_path = output / "training-calendar-2026.json"
        if not training_path.exists():
            days, originals, amendment, tail = training_dates(output, active)
            calendar_receipt(2026, days, originals, amendment, training_path, predecessor=tail)
        forecast_path = output / "forecast-calendar-2027.json"
        if not forecast_path.exists():
            days, originals = forecast_dates(output)
            calendar_receipt(2027, days, originals, {}, forecast_path)
        for path in (training_path, forecast_path):
            validate_official_calendar_receipt(C.read(path), raw_verify=verify_original)
        forecast = C.read(forecast_path)
        plan = C.seal({
            "status": "DRAFT_PENDING_2027_ACTIVATION", "enabled": False, "model_year": 2027,
            "serving_from": forecast["first_meeting"], "serving_through": "2027-12-31", "training_through": C.read(training_path)["last_meeting"],
            "official_calendar": ref(forecast_path), "previous_season_calendar": ref(training_path),
            "capture_calendar_days": sorted(forecast["venues_by_day"]), "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA, "allowed_sources": policy["allowed_sources"],
            "source_policy_draft": {key: policy[key] for key in ("jrdb_enabled", "netkeiba_enabled", "jra_emergency_entries",
                "shared_limiter_enabled", "jrdb_archive_blackout", "near_post_source", "jrdb_interval_seconds", "jra_official_interval_seconds")}
                | {"collection_paused": True, "capture_only_dates": sorted(forecast["venues_by_day"])},
            "morning_schedule_draft": {key: morning[key] for key in ("capture_slots", "capture_deadline", "prediction_offsets_minutes", "results_offsets_minutes")}
                | {"enabled": False, "year": 2027, "expires": "2027-12-31"},
            "ten_am_schedule_draft": {key: release[key] for key in ("official_price_time_jst", "lead_range_minutes", "purchase_rule")},
            "annual_winner_candidate": {
                "recipe": "round 204 six-season update", "training_years": [2021, 2026],
                "prepare_module": "scripts.jrdb_annual_2027_inputs", "inputs_index": str(output / "latest-inputs.json"),
                "candidate_status": str(output / "status.json"), "validation": str(output / "late-2026-validation.json"),
                "activation_automatic": False,
            },
            "active_2026_reference": {"model": ref(ACTIVE_MODEL), "morning": ref(ACTIVE_MORNING), "ten_am_release": ref(ACTIVE_RELEASE)},
            "activation_requirements": ["verified_prior_season_source_data", "year_2027_native_history_and_quality_receipts",
                "year_2027_validated_base_calibration_winner_and_payout_releases", "year_2027_activation_and_loader_support",
                "official_calendar_recheck_and_approved_capture_policy"],
            "implementation": ref(Path(__file__))}, "draft_sha")
        return C.write(output / "serving-draft.json", plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(prepare(cli.parse_args().output))
