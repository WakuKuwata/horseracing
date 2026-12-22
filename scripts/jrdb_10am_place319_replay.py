"""Check Round 319 against the deployed Round 204 using frozen price sources."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_scrape.jra.parse.odds import parse_win_odds
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts import jrdb_10am_feature_search as feature, jrdb_10am_feature_winner as winner
from scripts import jrdb_10am_place215 as place, jrdb_clock_t90_replay as t90
from scripts.jrdb_archive200 import candidates
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.source_exclusive180 import manual, service


ROOT = C.ROOT / "artifacts"
OUT = ROOT / "sk-10am-place319-official-replay-20261127-v2"
FLAT_REPORT = ROOT / "sk-10am-clock-residual-forward/pre-meeting-replay-flat/report.json"
ANNUAL_REPLAY = ROOT / "source-adoption201/annual15-deployment-20261125/official-replay.json"
ARCHIVES = (ROOT / "jra_archive/www.jra.go.jp", ROOT / "scrape_archive/www.jra.go.jp")
SED = ROOT / "jrdb-candidates"
POLICY = C.ROOT / "config/source-operations.json"
JST = dt.timezone(dt.timedelta(hours=9))
VARIANTS = ("lower", "midpoint", "geometric", "upper")
PROJECTIONS = ["round204", "round319_without_place", *(f"round319_{name}" for name in VARIANTS)]


def prices(low, high):
    return dict(zip(VARIANTS, (low, (low + high) / 2, np.sqrt(low * high), high), strict=True))


def exact_market_matches():
    raw_quotes = {}
    for archive in ARCHIVES:
        for path in sorted(archive.rglob("*.html")):
            if not re.fullmatch(r"\d{8}T\d{12}Z\.html", path.name):
                continue
            raw = path.read_bytes()
            if not re.search(rb"<table\b[^>]*\bclass=['\"][^'\"]*\btanpuku\b", raw, re.IGNORECASE):
                continue
            if all(stamp.encode("cp932") not in raw for stamp in ("10時00分", "9時59分")):
                continue
            observed = dt.datetime.strptime(path.stem, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=dt.UTC).astimezone(JST)
            day = observed.date()
            parsed = parse_win_odds(raw.decode("cp932"), expected_date=day)
            if parsed.official_at is None or parsed.official_at.time() not in (dt.time(10), dt.time(9, 59)) or observed < parsed.official_at:
                continue
            delta = (observed - parsed.official_at).total_seconds()
            if delta >= 240:
                continue
            record = {"date": day.isoformat(), "race_id": parsed.race_id, "displayed_at": parsed.official_at.isoformat(),
                      "observed_at": observed.isoformat(), "archive": winner.ref(path)}
            rows = [(r.horse_id, r.horse_number, r.win_odds, r.place_low, r.place_high)
                    for r in parsed.rows if r.entry_status == "started"]
            key = (parsed.race_id, parsed.official_at.time())
            current = raw_quotes.get(key)
            if current is None or observed.isoformat() < current[0]["observed_at"]:
                raw_quotes[key] = record, pd.DataFrame(rows, columns=["horse_id", "horse_number", "jra_win", "low", "high"])

    results = []
    with candidates.connect(SED) as db:
        for (race, _), (record, official) in raw_quotes.items():
            jrdb = pd.read_sql_query("""SELECT member_sha, horse_id, horse_number, odds10_win, odds10_place
                 FROM rows_SED WHERE day=? AND race_id=? AND odds10_win>=1 AND odds10_place>=1""", db,
                                      params=(record["date"], race))
            fields = []
            for member, rows in jrdb.groupby("member_sha"):
                if len(official) == len(rows) and not rows.duplicated(["horse_id", "horse_number"]).any():
                    match = official.merge(rows, on=["horse_id", "horse_number"], validate="one_to_one")
                    if len(match) == len(official):
                        fields.append((member, match))
            if not fields or not (official.low.ge(1) & official.high.ge(official.low) & official.jra_win.ge(1)).all():
                results.append({**record, "match": "INCOMPLETE_FIELD", "official_starters": len(official)})
                continue
            _, field = fields[0]
            for _, other in fields[1:]:
                pd.testing.assert_frame_equal(field.drop(columns="member_sha"), other.drop(columns="member_sha"), check_exact=True)
            scalar = field.odds10_place
            variants = {key: {"exact": int(np.isclose(values, scalar, rtol=0, atol=1e-10).sum()),
                              "mean_absolute_odds_error": float(abs(values - scalar).mean())}
                        for key, values in prices(field.low, field.high).items()}
            results.append({**record, "match": "WHOLE_FIELD", "official_starters": len(field), "sed_members": [x[0] for x in fields],
                            "same_win_odds": int(field.jra_win.eq(field.odds10_win).sum()),
                            "place_inside_range": int((scalar.ge(field.low) & scalar.le(field.high)).sum()),
                            "alternatives": variants, "rows": field.drop(columns="member_sha").to_dict("records")})
    return results


def round_refs(number, report):
    row = next(r for r in report["confirmed"] if r["round"] == number)
    files, seen = [], []
    for ref in row["forecast_refs"]:
        path = winner.verified(ref)
        result = C.read(path.parent.parent / "result.json")
        year = result["year"]
        assert result["trial"] == row["id"] and result["train_last"][:4] == str(year - 1)
        root = feature.OUT / "jobs/confirmation" / f"{number:03d}"
        job = C.read(root / "completed" / row["id"] / f"year={year}" / "seed=1.json")
        assert (root / job["output"]) == path.parent and feature.runner.identity_sha(result) == job["result_sha"]
        model = path.with_name("model.txt")
        match = next(a for a in job["artifacts"] if root / a["path"] == model)
        assert C.file_sha(model) == match["sha256"]
        files.append({"year": year, "model": winner.ref(model), "forecast": ref})
        seen.append(year)
    assert seen == [2024, 2025, 2026]
    return {"features": row["features"], "files": files}


def prepare_research(output):
    reg = feature.registration(feature.OUT)
    source_report = C.sealed(C.read(feature.OUT / "report.json"), "report_sha")
    assert reg["registration_sha"] == source_report["registration_sha"]
    base, full = [round_refs(n, source_report) for n in (204, 319)]
    active = winner.load(winner.MANIFEST, year=2026)
    assert active.manifest["model"] == base["files"][-1]["model"]
    no_place = [name for name in full["features"] if name not in place.FEATURES]
    assert len(full["features"]) - len(no_place) == 2
    protocol = C.seal({"historical_research": winner.ref(feature.OUT / "report.json"), "code": winner.ref(__file__),
                       "base": base, "full": full, "place_free": no_place, "strength": active.manifest["strength"],
                       "official_replay": winner.ref(FLAT_REPORT), "annual_replay": winner.ref(ANNUAL_REPLAY),
                       "proxies": list(VARIANTS), "primary_today_proxy": "lower", "confidence": reg["bootstrap"],
                       "time_bands": [30, 60], "official_scope": "Verified T90 outside historical test. Report separately from exact 10:00."}, "protocol_sha")
    C.write(output / "registration.json", protocol, immutable=True)
    feature.initialize(reg, "confirmation")
    trial = {"id": C.digest(sorted(no_place)), "columns": no_place, "round": 319}
    fits, refs = feature.execute_folds(trial, output / "jobs", {**reg, "registration_sha": protocol["protocol_sha"]}, [2024, 2025, 2026])
    feature.Panel.fold.cache_clear()
    feature._panel = None
    no_place_model = Path(refs[-1]["path"]).with_name("model.txt")
    assert fits[-1]["train_last"][:4] == "2025"
    return protocol, refs, winner.ref(no_place_model)


def read_predictions(refs, key):
    data = pd.concat([pd.read_parquet(winner.verified(ref)) for ref in refs], ignore_index=True)
    return data[list(feature.META) + ["candidate"]].rename(columns={"candidate": key})


def retrospective(protocol, no_place):
    rows = read_predictions([item["forecast"] for item in protocol["base"]["files"]], "round204")
    paths = [item["forecast"] for item in protocol["full"]["files"]]
    for name, refs in (("round319_sed", paths), ("round319_without_place", no_place)):
        values = read_predictions(refs, name)
        pd.testing.assert_frame_equal(values[feature.META], rows[feature.META], check_exact=True)
        rows[name] = values[name]
    assert rows.race_id.nunique() == 6249
    return {name: feature.previous.report_quality(rows.assign(current=rows.round204), name, protocol["confidence"])
            for name in ("round319_sed", "round319_without_place")}


def replay_batch(args):
    entries, policy, protocol, no_place_model = args
    entries.sort(key=lambda item: item[1]["projection_audit"]["cutoff"])
    receipt = entries[0][1]
    snapshot_path = Path(receipt["model_config_snapshot_path"])
    assert C.file_sha(snapshot_path) == receipt["model_config_file_sha"]
    snapshot = C.sealed(C.read(snapshot_path), "activation_sha")
    pins = {path: C.file_sha(path) for path in snapshot["code_hashes"]}
    day = dt.date.fromisoformat(receipt["race_date"])
    clock = dt.datetime.fromisoformat(receipt["projection_audit"]["cutoff"])
    frozen_base = winner.load(winner.MANIFEST, year=day.year)
    reference = lgb.Booster(model_file=str(winner.verified(protocol["full"]["files"][-1]["model"])))
    reduced = lgb.Booster(model_file=str(winner.verified(no_place_model)))
    assert reference.feature_name() == protocol["full"]["features"] and reduced.feature_name() == protocol["place_free"]
    outputs = []
    with TemporaryDirectory(prefix="place319-official-") as temp:
        config = C.write(Path(temp).resolve() / "snapshot.json", C.seal({**snapshot, "code_hashes": pins}, "activation_sha"))
        runtime = service.load_runtime(config, day=day, policy=policy, clock=lambda: clock)
        for pair, receipt, expected, quote in entries:
            projection = t90.archived_projection(receipt, runtime, policy, day)
            cutoff = dt.datetime.fromisoformat(receipt["computed_at"])
            p = service.predict_native(runtime["production"], projection, clock=lambda: cutoff, additions=runtime["additions"], capture_clr=True)
            source = runtime["additions"]["sk"]
            sk, _ = build_features(p.clr_snapshot[0], **{key: source[key] for key in ("kyi_rows", "sed_rows", "source_base", "day")})
            assert native_frame_sha(sk) == p.audit["native_features_sha"] == receipt["prediction_audit"]["native_features_sha"]
            saved = pd.DataFrame(receipt["predictions"])
            pd.testing.assert_frame_equal(saved[KEYS], sk[KEYS], check_exact=True)
            pd.testing.assert_frame_equal(saved[KEYS], expected[KEYS], check_exact=True)
            np.testing.assert_array_equal(saved.odds, expected.odds)
            np.testing.assert_allclose(p.frame.p_raw, saved.p_raw, rtol=0, atol=1e-12)
            official = {r["horse_number"]: r for r in quote["rows"] if r["values"]["entry_status"] == "started"}
            assert len(official) == len(saved)
            assert all(official[n]["horse_id"] == h and official[n]["values"]["win_odds"] == q
                       for n, h, q in zip(saved.horse_number, saved.horse_id, saved.odds, strict=True))
            low, high = [saved.horse_number.map({n: r["values"][key] for n, r in official.items()}).astype(float)
                         for key in ("place_low", "place_high")]
            if not (low.ge(1) & high.ge(low) & np.isfinite(high)).all():
                continue
            common = saved[KEYS + ["odds"]].assign(p_raw=expected.annual15)
            corrected, _ = frozen_base.predict(common, sk)
            result = expected[KEYS + ["race_date", "odds", "won"]].assign(official_at=quote["official_at"], round204=corrected.p_raw)
            sources = prices(low, high)
            for key, values in sources.items():
                derived, valid = place.design_values(sk.assign(odds10_place=values))
                assert valid.all()
                inputs = sk.assign(**dict(zip(place.FEATURES, derived.T, strict=True)))
                matrix = winner.matrix(common, inputs, reference.feature_name())
                raw = reference.predict(matrix.to_numpy(float), raw_score=True, num_threads=1)
                result[f"round319_{key}"], _ = winner.adjust(common, raw, protocol["strength"])
            vectors = winner.matrix(common, sk, reduced.feature_name())
            raw = reduced.predict(vectors.to_numpy(float), raw_score=True, num_threads=1)
            result["round319_without_place"], _ = winner.adjust(common, raw, protocol["strength"])
            outputs.append(result)
    print(f"{day}: replayed {len(outputs)} JRA fields", flush=True)
    return outputs


def official_replay(output, protocol, no_place_model):
    dataset = C.sealed(C.read(winner.verified(protocol["official_replay"])), "report_sha")
    annual = C.sealed(C.read(winner.verified(protocol["annual_replay"])), "replay_sha")
    assert annual["status"] == "PASS" and annual["replayed_races_by_offset"]["90"] == 39
    fields = pd.DataFrame(C.read(winner.verified(dataset["paired_predictions"]))["rows"])
    assert fields.race_id.nunique() == 39
    registration = t90.payout.registration()
    policy, policy_sha = manual.strict_policy(POLICY)
    refs, batches = {}, defaultdict(list)
    for (day, rid), frame in fields.groupby(["race_date", "race_id"], sort=True):
        path = t90.payout.BASE / "pairs" / day / f"{rid}-90.json"
        pair, receipt = t90.scorer._validate_pair(path, t90.payout.SERVICE, registration, dt.datetime.now(dt.UTC), refs)
        quote = C.sealed(C.read(winner.verified(pair["quote"])), "quote_sha")
        assert receipt["policy_sha"] == policy_sha and frame.won.sum() == 1
        batches[(day, receipt["model_config_file_sha"])].append((pair, receipt, frame.reset_index(drop=True), quote))
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [(rows, policy, protocol, no_place_model) for rows in batches.values()]
        output_frames = [frame for part in pool.map(replay_batch, jobs) for frame in part]
    rows = pd.concat(output_frames, ignore_index=True)
    assert not rows.duplicated(["race_id", "horse_id"]).any()
    stamp = pd.to_datetime(rows.official_at)
    relative = abs(stamp.dt.hour * 60 + stamp.dt.minute - 600)
    table = {"all_t90": rows} | {f"within_{i}_minutes_of_10": rows.loc[relative.le(i)] for i in protocol["time_bands"]}
    report = {}
    base = "round204"
    for scope, part in table.items():
        if part.empty:
            report[scope] = {"races": 0}
            continue
        stats = {name: feature.previous.quality(part, name) for name in PROJECTIONS}
        report[scope] = {"races": int(part.race_id.nunique()), "starters": len(part), "metrics": stats,
                         "nll_delta_vs_204": {key: v["nll"] - stats[base]["nll"] for key, v in stats.items() if key != base}}
    path = output / "official-replay.parquet"
    rows.to_parquet(path, index=False)
    return {"official_t90": report, "source_races": 39, "official_exact_10_precision_races": int(rows.loc[relative.eq(0), "race_id"].nunique()),
            "forecasts": winner.ref(path), "source_refs": refs}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    output = options.output.resolve()
    with C.lock(output / ".study.lock"):
        report = output / "report.json"
        if not report.exists():
            protocol, refs, no_place_model = prepare_research(output)
            evidence = output / "historical-and-odds.json"
            if not evidence.exists():
                matches = exact_market_matches()
                exact = [r for r in matches if dt.datetime.fromisoformat(r["displayed_at"]).time() == dt.time(10)]
                nearby = [r for r in matches if dt.datetime.fromisoformat(r["displayed_at"]).time() == dt.time(9, 59)]
                C.write(evidence, C.seal({"protocol_sha": protocol["protocol_sha"], "historical": retrospective(protocol, refs),
                                         "official_exact_10": exact, "official_0959": nearby}, "evidence_sha"), immutable=True)
            partial = C.sealed(C.read(evidence), "evidence_sha")
            assert partial["protocol_sha"] == protocol["protocol_sha"]
            official = official_replay(output, protocol, no_place_model)
            result = {"protocol": winner.ref(output / "registration.json"), "odds_evidence": winner.ref(evidence),
                      "historical": partial["historical"], "official_exact_10": partial["official_exact_10"], "official_0959": partial["official_0959"],
                      "place_free_model": no_place_model, "no_place_forecasts": refs, **official}
            C.write(report, C.seal(result, "report_sha"), immutable=True)
        C.sealed(C.read(report), "report_sha")
    print(report, flush=True)


if __name__ == "__main__":
    main()
