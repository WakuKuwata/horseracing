"""Run the adopted 10:00 JRA quote and conditional-payout purchase policy."""

import argparse
import datetime as dt
import json
from pathlib import Path
import runpy
import time

from scripts.jrdb_morning184 import common as C


JST = dt.timezone(dt.timedelta(hours=9))
LABEL = "jp.horseracing.jrdb-10am-purchase"
SETTINGS = C.ROOT / "config/jrdb-morning184-20261128.json"
RELEASE = C.ROOT / "artifacts/sk-10am-purchase-live/release.json"
OUTPUT = C.ROOT / "artifacts/source-exclusive180/service"
SELECTION = C.ROOT / "artifacts/sk-10am-long-purchase-policies-hjc-20261126/threshold-120/selection.json"
LONGSHOT_STUDY = SELECTION.with_name("longshot-control-report.json")
FEATURE_CODE = C.ROOT / "artifacts/sk-10am-residual-payout-20261123/experiment.py"
CAPTURE_END = dt.timedelta(minutes=8)
PUBLISH_END = dt.timedelta(minutes=30)
QUOTE_MAX_AGE = dt.timedelta(minutes=5)
LEAD_RANGE = (90, 510)
PURCHASE_RULE = {
    "default_threshold": 1.20,
    "longshot_rank_inclusive": 10,
    "longshot_threshold": 1.40,
    "popularity": "official_10am_win_odds_ascending_minimum_rank_on_ties",
    "comparison": "strictly_greater_than",
}


def now_utc():
    return dt.datetime.now(dt.UTC)


def ref(path):
    return {"path": str(path), "sha256": C.file_sha(path)}


def verify(item):
    path = Path(item["path"])
    C.require(path.is_absolute() and path.is_relative_to(C.ROOT) and ref(path) == item, "TEN_AM_PIN_CHANGED")
    return path


def register(*, clock=now_utc):
    """Pin the selected 2026 model, purchase rule and first meeting."""
    current = C.sealed(C.read(RELEASE), "release_sha") if RELEASE.exists() else None
    if current and current.get("purchase_rule") == PURCHASE_RULE:
        load_release()
        return RELEASE
    settings, config, policy = C.load_settings(SETTINGS)
    selection = C.sealed(C.read(SELECTION), "selection_sha")
    evidence = C.sealed(C.read(verify(selection["selection_report"])), "report_sha")
    fit = C.sealed(C.read(verify(selection["fit_receipt"])), "fit_sha")
    prior = C.sealed(C.read(verify(evidence["source_report"])), "report_sha")
    fit_registration = C.sealed(C.read(verify(prior["registration"])), "registration_sha")
    closing_report = C.sealed(C.read(verify(fit_registration["prior_report"])), "report_sha")
    closing_registration = C.sealed(C.read(verify(closing_report["registration"])), "registration_sha")
    C.require(
        evidence["qualifying_10am_methods"] == ["winner_hjc"] and evidence["threshold"] == PURCHASE_RULE["default_threshold"]
        and selection["method"] == "winner_hjc" and fit["year"] == 2026
        and fit["train_last"] < "2026-01-01" and fit["native_replay_equal"]
        and selection["model"] == fit["model"]
        and closing_registration["price_reference_code"] == ref(FEATURE_CODE), "TEN_AM_SELECTION_DIFFERS",
    )
    verify(fit["model"])
    longshot = C.sealed(C.read(LONGSHOT_STUDY), "report_sha")
    rules = C.sealed(C.read(verify(longshot["registration"])), "registration_sha")
    C.require(
        rules["threshold_report"] == selection["selection_report"]
        and rules["threshold"] == PURCHASE_RULE["default_threshold"]
        and rules["longshot_threshold"] == PURCHASE_RULE["longshot_threshold"]
        and rules["longshot_rank_inclusive"] == PURCHASE_RULE["longshot_rank_inclusive"]
        and longshot["pooled"]["races"] == evidence["pooled"]["races"] == 37605,
        "TEN_AM_LONGSHOT_EVIDENCE_DIFFERS",
    )
    today = clock().astimezone(JST).date()
    meetings = sorted(set(config["official_calendar"]["venues_by_day"]) & set(policy["capture_only_dates"]))
    first_day = next((day for day in meetings if day > today.isoformat()), None)
    last_day = min(settings["expires"], config["serving_through"], "2026-12-31")
    C.require(first_day is not None and first_day <= last_day, "TEN_AM_NO_APPROVED_MEETING")
    predecessor = {}
    if current:
        C.require(current.get("decision_threshold") == PURCHASE_RULE["default_threshold"]
                  and today.isoformat() < current["first_day"] == first_day,
                  "TEN_AM_EXISTING_ENROLLMENT_CANNOT_BE_REPLACED")
        archive = RELEASE.parent / "revisions" / current["release_sha"]
        archived_release = archive / "release.json"
        archived_code = archive / Path(current["implementation"]["path"]).name
        C.require(C.read(archived_release) == current and C.file_sha(archived_code) == current["implementation"]["sha256"],
                  "TEN_AM_PREVIOUS_RELEASE_NOT_ARCHIVED")
        predecessor = {"previous_release": ref(archived_release), "previous_implementation": ref(archived_code)}
    return C.write(RELEASE, C.seal({
        "status": "ACTIVE", "first_day": first_day, "last_day": last_day,
        **predecessor,
        "source_policy": ref(Path(settings["policy_path"])), "implementation": ref(Path(__file__).resolve()),
        "selection": ref(SELECTION), "purchase_rule": PURCHASE_RULE, "purchase_rule_evidence": ref(LONGSHOT_STUDY),
        "fit_receipt": selection["fit_receipt"],
        "model": selection["model"], "features": selection["feature_names"], "feature_code": ref(FEATURE_CODE),
        "trained_through": fit["train_last"], "official_price_time_jst": "10:00", "lead_range_minutes": LEAD_RANGE,
    }, "release_sha"), immutable=current is None)


def load_release():
    release = C.sealed(C.read(RELEASE), "release_sha")
    C.require(release["status"] == "ACTIVE" and release["purchase_rule"] == PURCHASE_RULE
              and release["implementation"] == ref(Path(__file__).resolve()), "TEN_AM_RELEASE_DIFFERS")
    for key in ("source_policy", "selection", "fit_receipt", "model", "feature_code", "purchase_rule_evidence"):
        verify(release[key])
    if winner := release.get("winner_adjustment"):
        C.require(set(winner) == {"manifest", "base_annual_promotion_sha", "base_calibration_exponent"},
                  "TEN_AM_WINNER_RELEASE_DIFFERS")
        verify(winner["manifest"])
    if training := release.get("annual_training_capture"):
        from scripts import jrdb_10am_training_capture

        C.require(winner and training == ref(Path(jrdb_10am_training_capture.__file__)),
                  "TEN_AM_ANNUAL_CAPTURE_IMPLEMENTATION_DIFFERS")
    if pedigree := release.get("pedigree41"):
        from scripts import (jrdb_dam_phenotype_features, jrdb_maternal_clock_features,
                             jrdb_pedigree_41_candidate_input, jrdb_pedigree_41_inference, jrdb_pedigree_41_staging)

        C.require(winner and pedigree["candidate_input"] == ref(Path(jrdb_pedigree_41_candidate_input.__file__))
                  and pedigree["inference"] == ref(Path(jrdb_pedigree_41_inference.__file__))
                  and pedigree["staging"] == ref(Path(jrdb_pedigree_41_staging.__file__))
                  and pedigree["identity_dependencies"] == [ref(Path(jrdb_dam_phenotype_features.__file__)),
                                                             ref(Path(jrdb_maternal_clock_features.__file__))],
                  "PEDIGREE41_IMPLEMENTATION_CHANGED")
        stage = C.sealed(C.read(verify(pedigree["stage"])), "manifest_sha")
        for proof in [*stage["pins"].values(), stage["sire_totals"], stage["horse_contributions"],
                      stage["prior_identities"], stage["original_stage"], stage["alias_sensitivity"]]:
            verify(proof)
        trial = C.sealed(C.read(verify(stage["pins"]["trial"])), "trial_sha")
        matched_folds = [fold for fold in trial["folds"] if fold["year"] == pedigree["year"]]
        C.require(trial["round"] == 41 and len(matched_folds) == 1 and matched_folds[0] == stage["fold"]
                  and stage["fold"]["train_last"] < f'{pedigree["year"]}-01-01', "PEDIGREE41_FOLD_INVALID")
        audit = C.sealed(C.read(verify(pedigree["adoption_audit"])), "audit_sha")
        C.require(audit.get("status") == "VERIFIED" and audit.get("stage_sha") == stage["manifest_sha"]
                  and audit.get("checks") == {"parent_identity": "VERIFIED", "temporal": "VERIFIED", "replay": "VERIFIED"}
                  and pedigree["year"] == stage["fold"]["year"], "PEDIGREE41_ADOPTION_AUDIT_INVALID")
        for proof in audit["evidence"].values():
            verify(proof)
        parent = C.sealed(C.read(verify(audit["evidence"]["parent"])), "report_sha")
        alias = C.sealed(C.read(verify(audit["evidence"]["alias"])), "report_sha")
        temporal = C.sealed(C.read(verify(audit["evidence"]["temporal"])), "audit_sha")
        replay = C.sealed(C.read(verify(audit["evidence"]["replay"])), "report_sha")
        C.require(parent["status"] == "AUDITED" and alias["status"] == "AUDITED"
                  and alias["changed_evaluation_rows"] == alias["changed_canary_rows"] == 0
                  and temporal["status"] == "VERIFIED_TEMPORAL_AND_AGGREGATION"
                  and temporal["clock_reference_current_or_future_year"] == 0 and replay["status"] == "REPLAYED"
                  and audit["evidence"]["alias"] == stage["alias_sensitivity"], "PEDIGREE41_EVIDENCE_INVALID")
    if extra := release.get("pedigree161"):
        from scripts import jrdb_pedigree_161_inference

        C.require(pedigree and extra["inference"] == ref(Path(jrdb_pedigree_161_inference.__file__))
                  and extra["calibration"] == "none", "PEDIGREE161_IMPLEMENTATION_CHANGED")
        stage161 = C.sealed(C.read(verify(extra["stage"])), "manifest_sha")
        replay161 = C.sealed(C.read(verify(extra["replay"])), "replay_sha")
        calibration = C.sealed(C.read(verify(extra["calibration_evidence"])), "report_sha")
        for proof in [*stage161["sources"].values(), stage161["prior_identities"],
                      *(b[k] for b in stage161["bands"].values() for k in ("sire_totals", "horse_contributions"))]:
            verify(proof)
        research = C.sealed(C.read(verify(stage161["sources"]["independent_report"])), "report_sha")
        folds = [f for f in research["folds"] if f["year"] == extra["year"]]
        C.require(stage161["year"] == extra["year"] == pedigree["year"] and stage161["sources"]["stage41"] == pedigree["stage"]
                  and len(folds) == 1 and stage161["fold"] == folds[0]
                  and stage161["fold"]["training_last"] < f'{extra["year"]}-01-01'
                  and all(stage161["historical_replay"][k] == 0 for k in ("long_mismatches", "sprint_mismatches", "contrast_mismatches"))
                  and replay161["status"] == "VERIFIED" and replay161["stage"] == extra["stage"]
                  and replay161["code"] == extra["inference"]
                  and calibration["status"] == "COMPLETE"
                  and calibration["overall"]["candidate161"]["nll"] < calibration["overall"]["current41"]["nll"]
                  and calibration["overall"]["candidate161_calibrated"]["nll"] > calibration["overall"]["candidate161"]["nll"],
                  "PEDIGREE161_EVIDENCE_INVALID")
    return release


def nominal_time(day):
    return dt.datetime.combine(day, dt.time(10), JST)


def lead_minutes(post, nominal):
    return (post - nominal).total_seconds() / 60


def eligible(post, nominal):
    return LEAD_RANGE[0] <= lead_minutes(post, nominal) <= LEAD_RANGE[1]


def exact_quote(official, observed, nominal):
    return (nominal <= observed < nominal + CAPTURE_END
            and official <= observed and observed - official <= QUOTE_MAX_AGE)


def prepare_official_context(collector, day, races):
    """Acquire the common JRA data before the timed price requests."""
    from horseracing_scrape.jra.models import KIND_ACCESS_J, KIND_CHANGES
    from horseracing_scrape.jra.navigate import ACCESS_J_CNAME, ACCESS_J_URL, CHANGES_CNAME, CHANGES_URL

    for venue in sorted({rid[4:6] for rid in races}):
        collector._pages("entries", day, venue)
    routes = ((CHANGES_URL, CHANGES_CNAME, KIND_CHANGES), (ACCESS_J_URL, ACCESS_J_CNAME, KIND_ACCESS_J))
    return {(url, cname, kind): collector._response(collector.fetcher.post(url, cname, kind=kind), day)
            for url, cname, kind in routes}


def purchase_decisions(horses, score, rule):
    """Rank all official starters, then apply the strict threshold for each horse."""
    rank = horses.odds.groupby(horses.race_id, sort=False).rank(method="min").astype(int)
    threshold = rank.ge(rule["longshot_rank_inclusive"]).map(
        {False: rule["default_threshold"], True: rule["longshot_threshold"]}
    )
    return rank, threshold, score.gt(threshold)


def paired_predictions(p, sk, post, nominal, model, recipe, feature_names, purchase_rule):
    import numpy as np
    from horseracing_training.source_exclusive180.production import KEYS

    C.require(eligible(post, nominal), "TEN_AM_POST_OUTSIDE_TRAINING_WINDOW")
    C.require(len(p) >= 2 and p[KEYS].reset_index(drop=True).equals(sk[KEYS].reset_index(drop=True))
              and np.array_equal(p.odds, sk.odds) and np.isfinite(p.p_raw).all()
              and p.p_raw.gt(0).all() and p.p_raw.le(1).all(), "TEN_AM_FIELD_DIFFERS")
    sk = sk.reset_index(drop=True)
    kyi = sk[recipe["JRDB_FEATURES"]]
    market = recipe["market_matrix"](sk, lead_minutes(post, nominal))
    matrix = market.join(kyi)
    C.require(matrix.columns.tolist() == feature_names == model.feature_name()
              and np.isfinite(matrix.to_numpy(float)).all(), "TEN_AM_PAYOUT_FEATURES_INCOMPLETE")
    payout = np.maximum(1, model.predict(matrix, num_threads=1))
    C.require(payout.shape == (len(p),) and np.isfinite(payout).all(), "TEN_AM_PAYOUT_INVALID")
    score = p.p_raw * payout
    rank, threshold, selected = purchase_decisions(p, score, purchase_rule)
    return p[KEYS + ["odds"]].assign(
        p_win=p.p_raw, predicted_payout_multiplier=payout, purchase_score=score,
        morning_rank=rank, purchase_threshold=threshold, selected=selected,
    ).to_dict("records")


def capture_quotes(collector, day, posts, nominal, clock, *, sleep=time.sleep):
    """Resolve race links ahead of 10:00, then spend the window on price pages."""
    from horseracing_scrape.fetch import FetchRefused
    from horseracing_scrape.jra.models import KIND_ODDS_WIN
    from horseracing_scrape.jra.navigate import Walker, odds_cname_race_no, race_links

    walker = Walker(collector.fetcher, date=day)
    target = {(rid[4:6], int(rid[-2:])): rid for rid in posts}
    links = {}
    for venue, page in walker.day_pages("odds"):
        collector._response(page, day)
        for link in race_links(page.text):
            rid = target.get((venue.venue_code, odds_cname_race_no(link.cname)))
            if rid is not None:
                C.require(rid not in links, "TEN_AM_DUPLICATE_ODDS_LINK")
                links[rid] = (venue, link)
    while (seconds_to_slot := (nominal - clock()).total_seconds()) > 0:
        sleep(min(1, seconds_to_slot))
    outcomes = {rid: {"status": "ODDS_LINK_UNAVAILABLE"} for rid in posts.keys() - links.keys()}
    accepted = {}
    pending = sorted(links, key=lambda rid: (posts[rid], rid))
    retries = set()
    for rid in pending:
        if clock() >= nominal + CAPTURE_END:
            outcomes.setdefault(rid, {"status": "ODDS_WINDOW_ELAPSED"})
            continue
        venue, link = links[rid]
        try:
            response = collector._response(collector.fetcher.post(link.url, link.cname, kind=KIND_ODDS_WIN), day)
            quote = collector._parse("odds", response, day)
            C.require(quote.race_id == rid and quote.kind == "current" and quote.official_at is not None,
                      "TEN_AM_OFFICIAL_QUOTE_DIFFERS")
            times = {"official_at": quote.official_at.isoformat(), "observed_at": response.fetched_at.isoformat()}
            if exact_quote(quote.official_at, response.fetched_at, nominal):
                accepted[rid] = (venue, link.label, response)
                outcomes[rid] = {"status": "MORNING_QUOTE_CAPTURED", **times}
            else:
                outcomes[rid] = {"status": "MORNING_QUOTE_UNAVAILABLE", **times}
                if quote.official_at < response.fetched_at - QUOTE_MAX_AGE and rid not in retries:
                    retries.add(rid)
                    pending.append(rid)
        except FetchRefused:
            outcomes[rid] = {"status": "OFFICIAL_COLLECTION_REFUSED"}
            for remaining in pending:
                outcomes.setdefault(remaining, {"status": "OFFICIAL_COLLECTION_REFUSED"})
            break
        except Exception as error:
            outcomes[rid] = {"status": "ODDS_UNAVAILABLE", "reason": C.safe_reason(error)}
    return accepted, outcomes


def collector_session(settings, clock, *, before_send):
    from contextlib import contextmanager
    import httpx
    from horseracing_scrape import robots_cache
    from horseracing_scrape.capture_window import active_hold
    from horseracing_scrape.jra.fetch import CaptureWindowRefused, TIMEOUT_S, USER_AGENT
    from horseracing_scrape.jra.policy import validate_startup
    from scripts.source_exclusive180 import manual, service
    from scripts.source_exclusive180.official import OfficialCollector, make_official_fetcher

    policy_path = Path(settings["policy_path"])
    profile = manual.read_profile(settings["database_profile"])

    def guard():
        before_send()
        with service.bound_session(profile, read_only=True) as session:
            return active_hold(session, now=clock(), path=policy_path, interval_s=context.interval_s)

    def before_reserve(url):
        hold = guard()
        if hold is not None:
            raise CaptureWindowRefused(url, hold)

    def anonymous(request):
        C.require("authorization" not in request.headers, "TEN_AM_OFFICIAL_AUTHENTICATION_REFUSED")
        request.headers.pop("cookie", None)

    def wait_for_hold(refusal):
        before_send()
        remaining = (refusal.detail.ends_at - clock()).total_seconds()
        time.sleep(min(1, max(0, remaining)))

    @contextmanager
    def open_collector():
        nonlocal context
        context = validate_startup(policy_path=policy_path, database_url=profile.url, before_reserve=before_reserve)
        with httpx.Client(follow_redirects=False, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT},
                          event_hooks={"request": [anonymous]}) as client:
            fetcher = make_official_fetcher(
                shared_policy=context.policy, source_policy_path=policy_path, expected_policy_sha=settings["policy_file_sha"],
                client=client, robots_cache_store=robots_cache.shared_cache(), capture_guard=guard,
                wait_for_capture=wait_for_hold, clock=clock, archive_dir=C.ROOT / "artifacts/jra_archive",
            )
            yield OfficialCollector(fetcher=fetcher, policy_path=policy_path,
                                    expected_policy_sha=settings["policy_file_sha"], clock=clock)

    context = None
    return open_collector()


def adjusted_win_prediction(release, prediction, sk, rid, winner):
    descriptor = release.get("winner_adjustment")
    if descriptor is None:
        return prediction.frame, {}
    blend = prediction.audit["sk_blend"]
    calibration = blend.get("win_calibration_by_race", {}).get(rid, {})
    C.require(winner is not None and blend.get("annual_winner_promotion_sha") == descriptor["base_annual_promotion_sha"]
              and calibration.get("exponent") == descriptor["base_calibration_exponent"] and type(calibration.get("applied")) is bool,
              "TEN_AM_WINNER_BASELINE_DIFFERS")
    if not calibration["applied"]:
        return prediction.frame, {"winner_adjustment": {"status": "BASE_CALIBRATION_FALLBACK", "release": descriptor["manifest"],
                                  "baseline_prediction_sha": prediction.audit["prediction_rows_sha"]}}
    frame, audit = winner.predict(prediction.frame, sk)
    C.require(audit["baseline_prediction_sha"] == prediction.audit["prediction_rows_sha"], "TEN_AM_WINNER_BASELINE_DIFFERS")
    return frame, {"winner_adjustment": {**audit, "status": "PROCESSED", "release": descriptor["manifest"],
                    "base_annual_promotion_sha": blend["annual_winner_promotion_sha"],
                    "base_calibration_exponent": calibration["exponent"]}}


def apply_pedigree_with_dates(inference, frame, candidate, stage, day):
    """Normalize join keys without changing the native prediction's date dtype."""
    import pandas as pd

    normalized = []
    for source in (frame, candidate):
        copy = source.copy()
        dates = pd.to_datetime(copy["race_date"], errors="raise")
        C.require(dates.notna().all() and dates.dt.date.eq(day).all(), "PEDIGREE_RACE_DATE_DIFFERS")
        copy["race_date"] = dates.dt.strftime("%Y-%m-%d")
        normalized.append(copy)
    result, audit = inference.apply(*normalized, stage)
    C.require(len(result) == len(frame), "PEDIGREE_FIELD_SIZE_CHANGED")
    result["race_date"] = frame.reset_index(drop=True)["race_date"]
    return result, audit


def adjusted_pedigree_prediction(release, frame, win_audit, runtime, day, cutoff):
    """Apply the optional, independently approved pedigree adjustment, or retain 204."""
    descriptor = release.get("pedigree41")
    if descriptor is None:
        return frame, {}
    if win_audit.get("winner_adjustment", {}).get("status") != "PROCESSED":
        return frame, {"pedigree41": {"status": "BASE_WINNER_FALLBACK"}}
    try:
        from scripts import jrdb_pedigree_41_candidate_input as inputs, jrdb_pedigree_41_inference as inference

        C.require(descriptor["year"] == day.year, "PEDIGREE41_YEAR_DIFFERS")
        stage = C.sealed(C.read(verify(descriptor["stage"])), "manifest_sha")
        entry = runtime["config"]["entry_receipts"][day.isoformat()]
        source = C.ROOT / "artifacts/jrdb-morning184/runs" / day.isoformat() / "morning/collector/entry-manifest.json"
        candidate, proof = inputs.build(day, cutoff, source, entry, stage_path=verify(descriptor["stage"]))
        result, audit = apply_pedigree_with_dates(inference, frame, candidate, stage, day)
        return result, {"pedigree41": {**audit, "source": proof, "stage": descriptor["stage"],
                                        "adoption_audit": descriptor["adoption_audit"]}}
    except (C.AutomationNotReady, FileNotFoundError, KeyError, ValueError) as error:
        return frame, {"pedigree41": {"status": "INPUT_FALLBACK", "reason": C.safe_reason(error)}}


def adjusted_pedigree161_prediction(release, frame, pedigree_audit, runtime, day, cutoff):
    """Apply the optional uncalibrated 161 correction only on a valid 41 baseline."""
    descriptor = release.get("pedigree161")
    if descriptor is None:
        return frame, {}
    previous = pedigree_audit.get("pedigree41", {})
    if previous.get("status") != "PROCESSED" or set(frame.race_id).intersection(previous.get("fallback_race_ids", [])):
        return frame, {"pedigree161": {"status": "BASE_41_FALLBACK"}}
    try:
        from scripts import jrdb_pedigree_161_inference as inference

        C.require(descriptor["year"] == day.year, "PEDIGREE161_YEAR_DIFFERS")
        stage = C.sealed(C.read(verify(descriptor["stage"])), "manifest_sha")
        entry = runtime["config"]["entry_receipts"][day.isoformat()]
        source = C.ROOT / "artifacts/jrdb-morning184/runs" / day.isoformat() / "morning/collector/entry-manifest.json"
        candidate, proof = inference.build(day, cutoff, source, entry, stage_path=verify(descriptor["stage"]),
                                           stage41_path=verify(release["pedigree41"]["stage"]))
        result, audit = apply_pedigree_with_dates(inference, frame, candidate, stage, day)
        return result, {"pedigree161": {**audit, "source": proof, "stage": descriptor["stage"], "calibration": "none"}}
    except (C.AutomationNotReady, FileNotFoundError, KeyError, ValueError) as error:
        return frame, {"pedigree161": {"status": "INPUT_FALLBACK", "reason": C.safe_reason(error)}}


def collect_bound_quote(collector, context, entry, entry_sha, day, rid, quoted_page):
    from horseracing_scrape.jra.navigate import Walker

    class CapturedPriceWalker(Walker):
        def odds_pages(self, *, venue=None, want=None):
            C.require(venue == rid[4:6] and want == {(rid[4:6], int(rid[-2:]))}, "TEN_AM_QUOTE_REPLAY_SCOPE_DIFFERS")
            yield quoted_page

    class CapturedContextFetcher:
        requests_sent = 0

        def post(self, url, cname, *, kind):
            C.require((url, cname, kind) in context, "TEN_AM_UNFROZEN_SUPPORT_REQUEST")
            return context[(url, cname, kind)]

    # Reuse native receipt construction. The frozen fetcher has no network access.
    live_fetcher, walker = collector.fetcher, collector.walker_factory
    collector.fetcher, collector.walker_factory = CapturedContextFetcher(), CapturedPriceWalker
    try:
        return collector.collect_live(entry_receipt=entry, expected_entry_receipt_sha=entry_sha,
                                      day=day, race_ids=[rid])
    finally:
        collector.fetcher, collector.walker_factory = live_fetcher, walker


def save_decision(*, release, collector, context, runtime, policy, day, rid, nominal, quoted_page, output, model, recipe, clock, winner=None):
    from horseracing_eval import jrdb_production204 as live204
    from horseracing_training.source_exclusive180.production import native_frame_sha
    from scripts.jrdb_production201.features import build_features
    from scripts.source_exclusive180 import service

    official = collect_bound_quote(collector, context, runtime["entry"], runtime["entry_sha"], day, rid, quoted_page)
    quote = official["win_place_quotes"][rid]
    observed = dt.datetime.fromisoformat(quote["observed_at"])
    official_at, post = (dt.datetime.fromisoformat(quote[key]) for key in ("official_at", "scheduled_post_at"))
    C.require(exact_quote(official_at, observed, nominal) and eligible(post, nominal), "TEN_AM_QUOTE_TIME_DIFFERS")
    started = clock()
    C.require(observed <= started < min(post, nominal + PUBLISH_END), "TEN_AM_PUBLISH_WINDOW_ELAPSED")
    projection = service.build_native_live_projection(
        runtime["history"], entry_receipt=runtime["entry"], expected_entry_receipt_sha=runtime["entry_sha"],
        official_receipts=official["receipts"], expected_official_receipt_shas=official["receipt_shas"],
        expected_history_sha=runtime["config"]["history_raw_rows_sha"], day=day, cutoff=observed, policy=policy,
        race_ids=[rid], expected_history_fast_sha=runtime["history"].audit.get("fast_frame_sha"),
    )
    C.require(dt.datetime.fromisoformat(projection.audit["post_times"][rid]) == post, "TEN_AM_POST_DIFFERS")
    # The snapshot time drives model features. Actual computation is recorded separately.
    prediction = service.predict_native(runtime["production"], projection, clock=lambda: observed,
                                        additions=runtime["additions"], capture_clr=True)
    audit = prediction.audit
    expected = live204.active_early_head(runtime["config"], day) or "winSK"
    C.require(prediction.clr_snapshot is not None and audit["head"] == expected
              and audit["sk_blend"]["weights"]["winSK"] == service.SK_TIME_BLEND_POLICY["early_conditional_weight"],
              "TEN_AM_PRODUCTION_WINNER_HEAD_UNAVAILABLE")
    source = runtime["additions"]["sk"]
    clr, _, _ = prediction.clr_snapshot
    sk, _ = build_features(clr, **{key: source[key] for key in ("kyi_rows", "sed_rows", "source_base", "day")})
    C.require(native_frame_sha(sk) == audit["native_features_sha"], "TEN_AM_WINNER_FEATURES_DIFFER")
    win_frame, win_audit = adjusted_win_prediction(release, prediction, sk, rid, winner)
    win_frame, pedigree_audit = adjusted_pedigree_prediction(release, win_frame, win_audit, runtime, day, observed)
    win_frame, pedigree161_audit = adjusted_pedigree161_prediction(release, win_frame, pedigree_audit, runtime, day, observed)
    training = {}
    if release.get("annual_training_capture"):
        from scripts.jrdb_10am_training_capture import AROUND, capture

        try:
            payload = capture(prediction, sk, winner.manifest, win_audit["winner_adjustment"], price_source=AROUND)
            if payload:
                recorded = clock()
                C.require(observed <= recorded < min(post, nominal + PUBLISH_END), "TEN_AM_TRAINING_CAPTURE_WINDOW_ELAPSED")
                receipt = C.seal({
                    "status": "ANNUAL_INPUT_CAPTURED", "race_date": day.isoformat(), "race_id": rid,
                    "nominal_time": nominal.isoformat(), "scheduled_post_at": post.isoformat(),
                    "recorded_at": recorded.isoformat(), "official_quote": quote,
                    "entry_receipt_sha": runtime["entry_sha"], "release_sha": release["release_sha"], **payload,
                }, "training_receipt_sha")
                path = C.write(output.with_name("annual-training-input.json"), receipt, immutable=True)
                training = {"annual_training_receipt": ref(path)}
        except (ValueError, TypeError):
            training = {"annual_training_input_status": "CAPTURE_FAILED"}
    pairs = paired_predictions(win_frame, sk, post, nominal, model, recipe, release["features"], release["purchase_rule"])
    from_quote = {row["horse_number"]: (row["horse_id"], row["values"]["win_odds"])
                  for row in quote["rows"] if row["values"]["entry_status"] == "started"}
    C.require(len(from_quote) == len(pairs) and all(from_quote.get(row["horse_number"]) == (row["horse_id"], row["odds"])
                                                   for row in pairs), "TEN_AM_DECISION_QUOTE_PRICES_DIFFER")
    C.require(C.file_sha(runtime["config_path"]) == runtime["config_file_sha"]
              and ref(Path(collector.policy_path)) == release["source_policy"], "TEN_AM_SOURCE_CHANGED_BEFORE_PUBLISH")
    published = clock()
    C.require(dt.datetime.fromisoformat(audit["completed_at"]) == observed <= started <= published
              < min(post, nominal + PUBLISH_END), "TEN_AM_PUBLISH_WINDOW_ELAPSED")
    path = C.write(output, C.seal({
        "status": "PUBLISHED", "schema_version": "jrdb-10am-purchase-v3", "race_date": day.isoformat(), "race_id": rid,
        "quote_timing": {"nominal_time": nominal.isoformat(), "official_at": official_at.isoformat(),
                         "observed_at": observed.isoformat(),
                         "status": "EXACT_10AM" if official_at == nominal else "AROUND_10AM"},
        "nominal_time": nominal.isoformat(), "scheduled_post_at": post.isoformat(), "prediction_as_of": observed.isoformat(),
        "computation_started_at": started.isoformat(), "published_at": published.isoformat(),
        "purchase_rule": release["purchase_rule"], "official_quote": quote, "official_receipts": official["receipts"],
        "official_receipt_shas": official["receipt_shas"], "entry_receipt_sha": runtime["entry_sha"],
        "activation_sha": runtime["config"]["activation_sha"], "activation_file_sha": runtime["config_file_sha"],
        "projection_audit": projection.audit, "winner_audit": audit, "payout_model": release["model"],
        "release_sha": release["release_sha"], "starters": pairs, **win_audit, **pedigree_audit, **pedigree161_audit, **training,
    }, "decision_sha"), immutable=True)
    return {"status": "PUBLISHED", "decision": ref(path), "selected_horse_numbers": [r["horse_number"] for r in pairs if r["selected"]]}


def run(*, send=False, clock=now_utc):
    from horseracing_eval import stable_slots
    from scripts.jrdb_stable_slot_publish import publish

    now = clock().astimezone(JST)
    day, nominal = now.date(), nominal_time(now.date())
    stable_enabled = stable_slots.enabled_for(day, None, None, stable_slots.active_from(C.ROOT, now=now))
    release = C.sealed(C.read(RELEASE), "release_sha") if stable_enabled else load_release()
    if stable_enabled:
        C.require(release["status"] == "ACTIVE" and release["purchase_rule"] == PURCHASE_RULE,
                  "TEN_AM_RELEASE_DIFFERS")
    settings, config, policy = C.load_settings(SETTINGS)
    C.require(ref(Path(settings["policy_path"])) == release["source_policy"], "TEN_AM_SOURCE_POLICY_CHANGED")
    meetings = sorted(set(config["official_calendar"]["venues_by_day"]) & set(policy["capture_only_dates"]))
    plan = {"day": day.isoformat(), "nominal_time": nominal.isoformat(), "purchase_rule": release["purchase_rule"],
            "first_day": release["first_day"], "last_day": release["last_day"],
            "next_meeting": next((m for m in meetings if max(day.isoformat(), release["first_day"]) <= m <= release["last_day"]), None)}
    descriptor = None if stable_enabled else release.get("winner_adjustment")
    if descriptor:
        release_path = verify(descriptor["manifest"])
        manifest = C.sealed(C.read(release_path), "manifest_sha")
        plan["winner_adjustment"] = {"round": manifest["round"], "strength": manifest["strength"], "manifest_sha": manifest["manifest_sha"]}
    if not send:
        return {**plan, "status": "PLAN_ONLY"}
    if not (settings["enabled"] and not policy.get("collection_paused") and day.isoformat() in meetings
            and release["first_day"] <= day.isoformat() <= release["last_day"]):
        return {**plan, "status": "NO_APPROVED_MEETING"}
    if not nominal - dt.timedelta(minutes=3) <= now < nominal + CAPTURE_END:
        return {**plan, "status": "OUTSIDE_LIVE_CAPTURE_WINDOW"}

    from scripts.jrdb_morning184.scheduler import NativeBackend, registered_races
    from scripts.source_exclusive180 import manual, service

    winner = None
    if descriptor:
        from scripts.jrdb_10am_feature_winner import load

        winner = load(release_path, year=day.year)

    root = OUTPUT / day.isoformat() / "automatic1000"
    summary = root / "status.json"
    with C.lock(root / "capture.lock"):
        if summary.is_file():
            return C.sealed(C.read(summary), "status_sha")
        races, results, collector = {}, {}, None
        def before_send():
            C.require(clock() < nominal + CAPTURE_END, "TEN_AM_COLLECTION_WINDOW_ELAPSED")

        try:
            races = registered_races(config, day)
            C.require(races, "TEN_AM_REGISTERED_ENTRIES_UNAVAILABLE")
            races = NativeBackend().posts(settings, day, races)
            entry_ref = config["entry_receipts"][day.isoformat()]
            entry = C.read(entry_ref["path"])
            if stable_enabled:
                C.require(C.file_sha(entry_ref["path"]) == entry_ref["file_sha"]
                          and C.digest(entry) == entry_ref["semantic_sha"], "TEN_AM_ENTRY_RECEIPT_CHANGED")
            flat = {row["race_id"] for row in entry["native_rows"] if row["track_type"] in {"芝", "ダ", "ダート"}}
            candidates = {rid: post for rid, post in races.items() if rid in flat and eligible(post, nominal)}
            results = {rid: {"status": "POST_OUTSIDE_TRAINING_WINDOW" if rid in flat else "NON_FLAT_RACE"}
                       for rid in races.keys() - candidates.keys()}
            for rid in list(candidates):
                saved = root / "races" / rid / (stable_slots.DECISION if stable_enabled else "decision.json")
                if saved.is_file():
                    if stable_enabled:
                        record = stable_slots.read_decision(C.ROOT, saved, day, rid, None, now=clock())
                        results[rid] = {"status": "PUBLISHED", "decision": ref(saved),
                                        "selected_horse_numbers": [r["horse_number"] for r in record["rows"] if r["selected"]]}
                        del candidates[rid]
                        continue
                    record = C.sealed(C.read(saved), "decision_sha")
                    C.require(record["status"] == "PUBLISHED" and record["race_id"] == rid
                              and record["race_date"] == day.isoformat() and record["release_sha"] == release["release_sha"],
                              "TEN_AM_EXISTING_DECISION_DIFFERS")
                    results[rid] = {"status": "PUBLISHED", "decision": ref(saved),
                                    "selected_horse_numbers": [r["horse_number"] for r in record["starters"] if r["selected"]]}
                    del candidates[rid]
            if candidates:
                with service.runtime_deadline(send=True, day_scope=True), collector_session(settings, clock, before_send=before_send) as collector:
                    context = prepare_official_context(collector, day, candidates)
                    captured, coverage = capture_quotes(collector, day, candidates, nominal, clock)
                    results.update(coverage)
                    if captured and stable_enabled:
                        for rid, quoted in captured.items():
                            try:
                                official = collect_bound_quote(
                                    collector, context, entry, entry_ref["semantic_sha"], day, rid, quoted,
                                )
                                quote = official["win_place_quotes"][rid]
                                C.require(quote["win_odds_receipt_sha"] in official["receipt_shas"],
                                          "TEN_AM_STABLE_QUOTE_NOT_BOUND")
                                decision = publish(quote, root / "races" / rid, day, rid, None, clock=clock)
                                C.require(decision is not None, "TEN_AM_STABLE_DECISION_UNAVAILABLE")
                                results[rid] = {**results[rid], **decision, "status": "PUBLISHED"}
                            except Exception as error:
                                results[rid] = {**results[rid], "status": "PREDICTION_UNAVAILABLE", "reason": C.safe_reason(error)}
                    elif captured:
                        import lightgbm as lgb

                        source_policy, fingerprint = manual.strict_policy(settings["policy_path"])
                        C.require(fingerprint == settings["policy_file_sha"], "TEN_AM_SOURCE_POLICY_CHANGED")
                        runtime = service.load_runtime(settings["model_config_path"], day=day, policy=source_policy, clock=clock)
                        C.require(runtime.get("sk_input_status") == "VERIFIED"
                                  and runtime["entry_sha"] == config["entry_receipts"][day.isoformat()]["semantic_sha"],
                                  "TEN_AM_JRDB_MORNING_INPUT_UNAVAILABLE")
                        recipe = runpy.run_path(str(verify(release["feature_code"])))
                        model = lgb.Booster(model_file=str(verify(release["model"])))
                        for rid, quoted in captured.items():
                            output = root / "races" / rid / "decision.json"
                            try:
                                decision = save_decision(release=release, collector=collector, context=context, runtime=runtime,
                                                         policy=source_policy, day=day, rid=rid, nominal=nominal,
                                                         quoted_page=quoted, output=output, model=model, recipe=recipe, clock=clock,
                                                         winner=winner)
                                results[rid] = {**results[rid], **decision}
                            except Exception as error:
                                results[rid] = {**results[rid], "status": "PREDICTION_UNAVAILABLE", "reason": C.safe_reason(error)}
            failure = None
        except (Exception, service.NativeRuntimeDeadline) as error:
            failure = C.safe_reason(error)
        for rid in races:
            results.setdefault(rid, {"status": "NOT_CAPTURED"})
        published = sum(row["status"] == "PUBLISHED" for row in results.values())
        body = C.seal({**plan, "status": "PUBLISHED" if published else "NO_DECISIONS", "run_error": failure,
                       "release_sha": release["release_sha"], "requests_sent": collector.fetcher.requests_sent if collector else 0,
                       "published_races": published,
                       "race_results": results, "finished_at": clock().isoformat()}, "status_sha")
        C.write(summary, body, immutable=True)
        return body


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--send", action="store_true")
    args = cli.parse_args()
    if args.register:
        print(register())
    else:
        print(json.dumps(run(send=args.send), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
