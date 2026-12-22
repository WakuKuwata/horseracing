"""Year-forward 10am ticket replay and actual settlement across the pinned 2010–2026 cohort."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.jrdb.layout.bac import LAYOUT as BAC
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix
from scripts import jrdb_204_error_attribution as attribution
from scripts import jrdb_maternal_clock_features as payouts
from scripts import jrdb_older_204_benchmark as benchmark
from scripts import jrdb_pedigree_profile_retrain as prior

C, E, O, BASE, W = benchmark.C, benchmark.E, benchmark.O, benchmark.BASE, benchmark.W
ART = C.ROOT / "artifacts"
OUT = ART / "sk-10am-long-settlement-20261126"
REG, PREP, REPORT = (OUT / f"{n}.json" for n in ("registration", "inputs", "report"))
OLDER_CLOCK = ART / "sk-10am-older-clock204-20261126/historical-models.json"
RECENT = attribution.OUT / "ten-am.json"
OOF = ART / "sk-10am-blend209/blend-model.json"
YEARS = tuple(range(2010, 2027))
NEW, SEEDS, ROLES, WORKERS = tuple(range(2010, 2015)), benchmark.SEEDS, ("winner", "market", "old112"), 4
THRESHOLD, STAKE = 1.20, 100


def register():
    source = E.registration()
    bench = benchmark.registration()
    assert bench["source"] == source["data"]
    assert THRESHOLD == prior.D.THRESHOLD and STAKE == prior.D.STAKE
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_FITS", "at": dt.datetime.now(dt.UTC).isoformat(), "code": E.as_ref(__file__),
        "old204_reg": E.as_ref(benchmark.REG), "market_reg": E.as_ref(E.REGISTRATION),
        "older_benchmark": E.as_ref(benchmark.REPORT), "early_archive": E.as_ref(OLDER_CLOCK),
        "annual_archive": E.as_ref(RECENT), "annual_model_refs": E.as_ref(prior.REG),
        "middle_archive": E.as_ref(OOF), "years": list(YEARS), "new_folds": list(NEW), "retro_seeds": list(SEEDS),
        "loss_recipe": "204 expanding S+K 300 trees, market 160, old112 as in existing benchmark",
        "earliest_bootstrap_rule": "use JRDB 2007–2009 before 2010 to ensure at least 3 training seasons for the first 3 forecast years",
        "winner_and_market_first_training_year_new_folds": {str(y): min(y-3, 2010) for y in NEW},
        "calibration": "No learned exponent through 2023; fixed later production exponent on 2024–26 archived forecasts",
        "purchase": {"rule": "fixed 10:00 win probability times JRDB 10:00 odds > 1.20", "threshold": THRESHOLD, "stake_yen": STAKE},
        "closing_odds_use": "past-only labels for market fits; same-year values only for analysis after tickets are frozen",
        "payout_source": "complete matched JRDB HJC actual single-win settlements",
        "expected_races": 37605, "expected_rows": 525967, "evaluation_cohort_seen_in_prior_research": True,
    }, "registration_sha"), immutable=True)


def registration():
    r = C.sealed(C.read(REG), "registration_sha")
    for k in ("code", "old204_reg", "market_reg"):
        E.verified(r[k])
    return r


def watermark():
    p = C.read(benchmark.PROV)
    assert C.digest(p["canonical_raw_watermark"]) == p["canonical_raw_watermark_sha"]
    return {(m["kind"], m["data_date"]): m["sha256"] for m in p["canonical_raw_watermark"]
            if m["source"] == "jrdb" and m["bytes_verified"] is True}


def raw_history(water):
    raw = E.C
    starts = {}
    ending = []
    receipts = {"BAC": {}, "SED": {}}
    for day, path in raw.raw_days("BAC", dt.date(2007, 1, 1), dt.date(2009, 12, 31)):
        stamp = day.isoformat()
        digest = E.sha(path)
        # BAC predates the stored canonical SED/KYI/HJC watermark on some releases.
        if ("BAC", stamp) in water:
            assert water["BAC", stamp] == digest
        receipts["BAC"][str(path)] = digest
        records, rejected, _ = split_records(path.read_bytes(), BAC.data_length)
        assert records and not rejected
        for _, _, row in records:
            rid = race_id_from_key(row[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            assert row[8:16] == day.strftime("%Y%m%d").encode()
            times = raw.number(row, 17, 4)
            assert np.isfinite(times) and 0 <= times % 100 < 60 and 0 <= times < 2400
            assert rid not in starts
            starts[rid] = int(times)
    for day, path in raw.raw_days("SED", dt.date(2007, 1, 1), dt.date(2009, 12, 31)):
        digest = E.sha(path)
        assert water["SED", day.isoformat()] == digest
        receipts["SED"][str(path)] = digest
        for row in raw.records("SED", path):
            rid, horse = raw.race_and_horse(row, day)
            if rid is not None:
                ending.append((rid, horse, day.isoformat(), raw.number(row, 297, 6), starts.get(rid)))
    prices = pd.DataFrame(ending, columns=E.C.KEYS + ["source_day", "odds10", "post_hhmm"])
    assert not prices.duplicated(E.C.KEYS).any() and set(prices.race_id).issubset(starts)
    return prices, receipts


def morning_bootstrap(water):
    prices, receipts = raw_history(water)
    mr = E.registration()
    columns = list(dict.fromkeys(E.FIELDS + ["q", "year", "post_hhmm"] + mr["numeric"] + mr["categorical"]))
    drop = {"year", "post_hhmm"}
    schema = set(columns).difference(drop)
    groups = [E.F.G.GROUPS[name] for name in ("S", "K")]
    extras = {name for g in groups for name in g["numeric"]}
    needed = list(dict.fromkeys([c for c in columns if c in schema and c not in extras] + ["race_ok", "complete_results"]))
    raw = pd.read_parquet(E.C.BASE_ROWS, columns=needed,
                          filters=[("race_date", ">=", "2007-01-01"), ("race_date", "<", "2010-01-01")])
    pins = {"canonical": E.as_ref(E.C.BASE_ROWS)}
    for group in groups:
        path = E.C.ART / "features" / group["file"]
        pins[group["file"]] = E.as_ref(path)
        frame = pd.read_parquet(path, columns=E.C.KEYS + list(group["numeric"]))
        raw = raw.merge(frame, on=E.C.KEYS, how="left", sort=False, validate="one_to_one")
    base = benchmark.old_runner._eligible(raw)
    ids = base.merge(prices, on=E.C.KEYS, how="left", sort=False, validate="one_to_one")
    prices_count = prices.loc[prices.odds10.ge(1)].groupby("race_id").size()
    check = (
        ids.odds10.ge(1) & np.isfinite(ids.odds10) & ids.post_hhmm.between(1130, 2359)
        & ids.post_hhmm.mod(100).lt(60) & ids.race_date.eq(ids.source_day)
        & ids.race_id.map(prices_count).eq(ids.field_size)
    )
    valid = check.groupby(ids.race_id).transform("all") & ids.groupby("race_id").post_hhmm.transform("nunique").eq(1)
    chosen = ids.loc[valid].sort_values(E.C.KEYS).reset_index(drop=True)
    chosen["year"] = chosen.race_date.str[:4].astype(int)
    close = chosen.odds.to_numpy(float)
    assert np.isfinite(close).all() and (close >= 1).all() and set(chosen.year)=={2007, 2008, 2009}
    morning = E.T.swap(chosen, chosen.odds10)
    O.group_profile(morning)
    assert morning.race_id.nunique() > 5000
    return morning[columns].assign(close=close), {"raw": receipts, "derived_sources": pins}


def prepare(reg):
    m = E.registration()
    water = watermark()
    bootstrap, aux = morning_bootstrap(water)
    morning_path = OUT / "bootstrap-2007-2009.parquet"
    bootstrap.to_parquet(morning_path, index=False)
    cols = E.FIELDS + ["year", "q", "post_hhmm"]
    target = pd.concat([pd.read_parquet(E.verified(m["data"][k]), columns=cols) for k in ("training", "evaluation")], ignore_index=True)
    assert len(target)==525967 and target.race_id.nunique()==37605
    assert target.year.unique().tolist()==list(YEARS)

    hjc = {}
    settled = payouts.read_payouts(target, hjc)
    assert len(settled)==37605 and len(hjc)==1822
    assert all(water.get(("HJC", dt.datetime.strptime(Path(p).parent.name, "%Y%m%d").date().isoformat())) == value
               for p,value in hjc.items())
    canonical = pd.read_parquet(E.C.BASE_ROWS, columns=E.FIELDS)
    identity = E.C.KEYS + ["race_date", "horse_number", "won", "finish_order", "result_status", "field_size"]
    target = target.merge(canonical[identity + ["odds"]].rename(columns={"odds":"close"}),
                          on=identity, how="left", sort=False, validate="one_to_one")
    assert target.close.ge(1).all() and np.isfinite(target.close).all()
    target = target.merge(settled, on="race_id", sort=False, validate="many_to_one")
    assert target.win_payoff_yen.ge(100).all()
    sed = verify_sed_prices(target, water)
    goal = OUT / "10am-settlement-inputs.parquet"
    target.to_parquet(goal, index=False)
    C.write(PREP, C.seal({"registration_sha": reg["registration_sha"], "holdout": E.as_ref(goal),
                         "bootstrap_training": E.as_ref(morning_path), "bootstrap_sources": aux,
                         "bootstrap_race_counts": {str(k): n for k,n in bootstrap.groupby("year").race_id.nunique().items()},
                         "hjc_source_hashes": hjc, "sed_source_hashes": sed, "canonical_close": E.as_ref(E.C.BASE_ROWS),
                         "exact_historical_delivery_time_proven": False}, "inputs_sha"), immutable=True)
    W["emit"]("long_10am_inputs_ready", races=37605, earlier=bootstrap.race_id.nunique(), payouts=len(settled))


def verify_sed_prices(table, water):
    pins = {}
    for stamp, day_rows in table.groupby("race_date", sort=True):
        day = dt.date.fromisoformat(stamp)
        lookup = {(r.race_id,r.horse_id): (r.horse_number,r.odds,r.close) for r in
                  day_rows[["race_id", "horse_id", "horse_number", "odds", "close"]].itertuples(index=False)}
        for _, _, row in payouts.filed_rows("SED", stamp, E.C.RECORD["SED"], pins):
            identity = E.C.race_and_horse(row, day)
            if identity in lookup:
                assert row[18:26] == stamp.replace("-", "").encode()
                assert lookup.pop(identity) == (E.C.number(row, 9, 2), E.C.number(row, 297, 6), E.C.number(row, 175, 6))
        assert not lookup, (stamp, len(lookup))
    assert len(pins) == 1822 and all(water["SED", dt.datetime.strptime(Path(p).parent.name, "%Y%m%d").date().isoformat()] == digest
                                     for p,digest in pins.items())
    return pins


def fit_dir(year, role, seed):
    return OUT / "fits" / str(year) / role / f"{seed:02d}"


def training_inputs(reg, proof, year, role):
    bench = benchmark.registration()
    held = benchmark.market_rows(bench, year, training=False)
    initial = None
    if role == "old112":
        numeric, categorical = (bench["old112_columns"][k] for k in ("numeric", "categorical"))
        columns = list(dict.fromkeys(E.FIELDS + ["race_ok", "complete_results"] + numeric + categorical))
        source = pd.read_parquet(E.verified(bench["old112_data"]), columns=columns,
                                 filters=[("race_date", "<", f"{year}-01-01")])
        rows = benchmark.old_runner._eligible(source)
        label, objective = rows.won.to_numpy(float), "binary"
    else:
        first = reg["winner_and_market_first_training_year_new_folds"][str(year)]
        bootstrap = None
        sources = []
        if first < 2010:
            bootstrap = pd.read_parquet(E.verified(proof["bootstrap_training"]), filters=[("year", ">=", first)])
            sources.append(bootstrap.drop(columns="close"))
        if year > 2010:
            sources.append(benchmark.market_rows(bench, year, training=True))
        rows = pd.concat(sources, ignore_index=True)
        assert rows.year.min()==first
        spec = E.registration()
        numeric, categorical = spec["numeric"], spec["categorical"]
        sizes = O.sizes_from_ids(rows.race_id.to_numpy())
        if role == "market":
            keys = E.C.KEYS
            registry = pd.read_parquet(E.verified(bench["source"]["closing-labels"]), columns=keys+["q_close"])
            if bootstrap is not None:
                inv = 1 / bootstrap.close
                q_close = inv / inv.groupby(bootstrap.race_id, sort=False).transform("sum")
                registry = pd.concat([bootstrap[keys].assign(q_close=q_close), registry], ignore_index=True)
            aligned = rows[keys].merge(registry, on=keys, how="left", sort=False, validate="one_to_one")
            assert aligned[keys].equals(rows[keys]) and aligned.q_close.notna().all()
            label = aligned.q_close.to_numpy(np.float32)
            initial = np.log(rows.q.to_numpy(float))
            rows["lead_minutes"], held["lead_minutes"] = benchmark.lead(rows), benchmark.lead(held)
            numeric = numeric + ["lead_minutes"]
            objective = E.market_objective(sizes, label)
        else:
            label = rows.won.to_numpy(float)
            objective = O.conditional_objective(sizes, label)
    assert rows.race_date.max() < held.race_date.min()
    assert rows.race_date.max()[:4] == str(year - 1) and set(rows.race_id).isdisjoint(held.race_id)
    return rows, held, numeric, categorical, label, initial, objective, bench["heads"][role]


def fit_group(task):
    year, role = task
    reg = registration()
    proof = C.sealed(C.read(PREP), "inputs_sha")
    assert proof["registration_sha"] == reg["registration_sha"]
    missing = [s for s in SEEDS if not (fit_dir(year, role, s) / "fit.json").exists()]
    if not missing:
        return
    train, held, numeric, categorical, target, start, objective, settings = training_inputs(reg, proof, year, role)
    maps, seen = category_maps(train, categorical)
    schema = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": seen}
    x, xt = (design_matrix(f, schema) for f in (train, held))
    folder = fit_dir(year, role, 1).parent
    schema_path = C.write(folder / "schema.json", C.seal(schema, "schema_sha"), immutable=True)
    trace = {"registration_sha": reg["registration_sha"], "inputs_sha": proof["inputs_sha"],
             "year": year, "role": role, "train_first": train.race_date.min(), "train_last": train.race_date.max(),
             "train_races": train.race_id.nunique(), "train_rows": len(train), "schema": E.as_ref(schema_path),
             "rounds": settings["rounds"], "closing_targets_train_only": role == "market"}
    frame = held[E.FIELDS]
    del train, held
    for seed in missing:
        dest = fit_dir(year, role, seed)
        at = monotonic()
        W["emit"]("long_10am_fit_started", year=year, role=role, seed=seed)
        dataset = lgb.Dataset(x, label=target, init_score=start, feature_name=numeric+categorical,
                              categorical_feature=list(range(len(numeric), len(numeric)+len(categorical))))
        model = lgb.train({**settings["params"], "objective": objective, "seed": seed}, dataset,
                          num_boost_round=settings["rounds"])
        assert model.current_iteration() == settings["rounds"]
        with TemporaryDirectory(dir=folder, prefix=f"fit-{seed}-") as work:
            stage = Path(work) / "complete"
            stage.mkdir()
            native, predictions = stage/"model.txt", stage/"predictions.parquet"
            model.save_model(str(native))
            replay = lgb.Booster(model_file=str(native))
            value = replay.predict(xt, raw_score=role != "old112", num_threads=1)
            np.testing.assert_array_equal(value, model.predict(xt, raw_score=role != "old112", num_threads=1))
            frame.assign(score=value).to_parquet(predictions, index=False)
            refs = {k: {"path": str(dest/f.name), "sha256": E.sha(f)}
                    for k,f in (("model",native),("predictions",predictions))}
            C.write(stage/"fit.json", C.seal({**trace, **refs, "seed": seed, "native_replay_equal": True,
                                             "seconds": monotonic()-at}, "fit_sha"), immutable=True)
            stage.rename(dest)
        W["emit"]("long_10am_fit_finished", year=year, role=role, seed=seed, seconds=round(monotonic()-at,2))


def load_members(group, sources, signature, *, epoch):
    results = {}
    for role in ROLES:
        refs = sources[role]
        assert len(refs)==len(SEEDS)
        results[role] = []
        for seed, ref in zip(SEEDS, refs, strict=True):
            fit = C.sealed(C.read(E.verified(ref)), "fit_sha")
            assert fit["registration_sha"]==signature and fit["native_replay_equal"]
            assert (fit["year"],fit["role"],fit["seed"]) == (epoch,role,seed)
            assert fit["train_last"] < group.race_date.min()
            for k in ("model","schema"):
                E.verified(fit[k])
            raw = pd.read_parquet(E.verified(fit["predictions"]))
            assert raw[E.FIELDS].equals(group[E.FIELDS])
            results[role].append(raw.score.to_numpy(float))
    return benchmark.combine(group, *(results[r] for r in ROLES)).historical204.to_numpy(float)


def earlier_middle_pins(year, reg_path, group):
    p = E.read(reg_path)
    pins = {}
    for role in ("winner", "market"):
        refs = []
        for seed in SEEDS:
            path = reg_path.parent / "fits" / str(year) / role / str(seed) / "result.json"
            if year==2023 and seed==1:
                path = E.verified(p["existing_2023_seed1"][role])
            meta = E.read(path)
            assert meta["forecast_year"]==year and meta["training_through"] < group.race_date.min()
            E.verified(meta["model"])
            E.verified(meta["prediction"])
            refs.append(E.as_ref(path))
        pins[role] = refs
    old = p["old112_models"][str(year)]
    for item in old:
        spec = E.read(E.verified(item["schema"]))
        assert spec["training_cutoff"] < group.race_date.min()
        E.verified(item["model"])
    pins["old112"] = old
    return pins


def latest_pins(archive, year, group):
    n = (15 if year==2026 else 3)
    sources = archive["base_reference_fit"][str(year)]
    assert len(sources)==n
    for pin in sources:
        fit = E.read(E.verified(pin))
        if year==2024:
            assert fit["reg_sha"]==E.sha(E.REGISTRATION)
            assert E.registration()["long_training_years"][-1] == year-1
        else:
            assert fit["train_end"] < group.race_date.min() and fit["test_year"]==year
        E.verified(fit["model"])
    market = E.registration()
    assert market["long_training_years"][-1] < year
    old = [benchmark.old_reference(year, j) for j in range(1,n+1)]
    return {"winner": sources, "market_train_through_year": market["long_training_years"][-1], "old112": old}


def annual_probabilities(reg, cohort):
    old_clock = C.sealed(C.read(E.verified(reg["early_archive"])), "models_sha")
    clock_reg = C.sealed(C.read(E.verified(old_clock["registration"])), "registration_sha")
    old_bench = C.sealed(C.read(E.verified(reg["older_benchmark"])), "report_sha")
    old = pd.read_parquet(E.verified(old_bench["predictions"]))
    middle = E.read(E.verified(reg["middle_archive"]))
    p201x = pd.read_parquet(E.verified(middle["oof"]))
    latest = C.sealed(C.read(E.verified(reg["annual_archive"])), "report_sha")
    present = pd.read_parquet(E.verified(latest["stage_predictions"]))
    references = prior.registration()
    sections, audit = [], {}
    for y, rows in cohort.groupby("year", sort=True):
        y = int(y)
        frame = rows.reset_index(drop=True)
        if y in NEW:
            refs = {r: [E.as_ref(fit_dir(y,r,s)/"fit.json") for s in SEEDS] for r in ROLES}
            p = load_members(frame, refs, reg["registration_sha"], epoch=y)
        elif 2015<=y<=2017:
            refs = old_clock["oof_204_inputs"][str(y)]
            p = load_members(frame, refs, clock_reg["registration_sha"], epoch=y)
        elif 2018<=y<=2020:
            refs = old_bench["fit_receipts"][str(y)]
            held = old.loc[old.year.eq(y)].reset_index(drop=True)
            assert frame[E.FIELDS+["q"]].equals(held[E.FIELDS+["q"]])
            for role, pins in refs.items():
                for item in pins:
                    if role=="old112" and y>2018:
                        spec=E.read(E.verified(item["schema"]))
                        assert spec["training_cutoff"] < frame.race_date.min()
                    else:
                        spec=C.sealed(C.read(E.verified(item)), "fit_sha")
                        assert spec["training_last"] < frame.race_date.min() and spec["native_replay_equal"]
            p = held.historical204.to_numpy(float)
        elif 2021<=y<=2023:
            refs = earlier_middle_pins(y, E.verified(middle["registration"]), frame)
            held = p201x.loc[p201x.year.eq(y)].reset_index(drop=True)
            assert frame[E.FIELDS+["q"]].equals(held[E.FIELDS+["q"]])
            p = ((1-E.CONDITIONAL_WEIGHT)*held.p112 + E.CONDITIONAL_WEIGHT*held.p204).to_numpy(float)
        else:
            refs = latest_pins(references, y, frame)
            held = present.loc[present.year.eq(y)].reset_index(drop=True)
            assert frame[E.FIELDS].equals(held[E.FIELDS])
            np.testing.assert_array_equal(frame.q,held.odds_only)
            p = held.annual204.to_numpy(float)
        audit[str(y)] = {"refs": refs, "calibrated": y>=2024}
        assert p.shape==(len(frame),) and np.isfinite(p).all() and (p>0).all() and (p<=1).all()
        sections.append(frame.assign(p_win_10am=p))
    return pd.concat(sections,ignore_index=True), audit


def summarize(rows):
    selected = rows.loc[rows.selected_10am]
    returned = int(selected.actual_return_yen.sum())
    cost = int(len(selected) * STAKE)
    ratio = selected.close / selected.odds
    quantiles = ratio.quantile([.1,.5,.9])
    assert len(selected) and np.isfinite(ratio).all()
    return {"races": rows.race_id.nunique(), "bought_races": selected.race_id.nunique(),
            "no_bet_races": rows.race_id.nunique()-selected.race_id.nunique(),
            "first": rows.race_date.min(), "last": rows.race_date.max(), "bets": len(selected),
            "hits": int(selected.won.sum()), "stake_yen": cost, "official_return_yen": returned,
            "profit_yen": returned-cost, "roi": returned/cost,
            "selected_odds_change": {"p10_ratio": float(quantiles.loc[.1]), "median_ratio": float(quantiles.loc[.5]),
                                     "p90_ratio": float(quantiles.loc[.9]),
                                     "shortened": int((ratio < 1).sum()), "lengthened": int((ratio > 1).sum()),
                                     "unchanged": int((ratio == 1).sum()),
                                     "below_purchase_threshold_by_close": int((selected.p_win_10am*selected.close<=THRESHOLD).sum()),
                                     "below_break_even_by_close": int((selected.p_win_10am*selected.close<1).sum())}}


def evaluate(reg):
    proof = C.sealed(C.read(PREP), "inputs_sha")
    source = pd.read_parquet(E.verified(proof["holdout"]))
    replay, audit = annual_probabilities(reg, source)
    assert replay[E.FIELDS].equals(source[E.FIELDS]) and replay.race_id.nunique()==37605
    replay["selected_10am"] = (replay.p_win_10am * replay.odds).gt(THRESHOLD)
    replay["actual_return_yen"] = np.where(replay.won,replay.win_payoff_yen,0)
    path = OUT / "paired-predictions-and-tickets.parquet"
    replay.to_parquet(path,index=False)
    results = {str(k): summarize(f) for k,f in [("pooled",replay),*replay.groupby("year")]}
    pool = results["pooled"]
    for col in ("races","bets","hits","stake_yen","official_return_yen","profit_yen"):
        assert pool[col] == sum(results[str(k)][col] for k in YEARS)
    print(C.write(REPORT,C.seal({"status":"COMPLETED","registration": E.as_ref(REG), "inputs": E.as_ref(PREP),
                                  "paired_predictions": E.as_ref(path), "annual_provenance": audit, "results": results,
                                  "new_fits":45, "selection_cohort":"strict before forecast year",
                                  "production_changes":0},"report_sha"),immutable=True),flush=True)


def main():
    if not REG.exists():
        register()
    reg = registration()
    if not PREP.exists():
        prepare(reg)
    if REPORT.exists():
        return
    tasks = [(y,r) for y in NEW for r in ROLES]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit_group,tasks))
    evaluate(reg)


if __name__=="__main__":
    main()
