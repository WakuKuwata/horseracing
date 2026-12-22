"""Research-only JRDB residuals against the registered obstacle v3 probabilities."""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_clock_release as release
from . import stable_obstacle_idm_followup as previous
from . import stable_obstacle_idm_followup_adoption_check as adoption

v1, v2, clock, common, ref = release.v1, release.v2, release.clock, release.common, previous.ref
OLD_TRAIN = tuple(range(2010, 2015))
OLD_TEST = (2015, 2016, 2017)
FAMILIES = (
    "opponent_jump", "opponent_flat", "opponent_transfer", "reliability_trend", "race_return",
    "clock_trend", "course_transfer", "early_position_context", "index_disagreement", "combined",
)
PENALTIES = (.01, .04, .15, .6)
SHARES = (.125, .25, .5, .75)
WEIGHTS = ("field", "upper_ranks")
HISTORY_COLUMNS = [*v1.KEYS, "track_code", "venue_code", "distance", "field_size", "result_status", "finish_order"]


def _stamps(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype(np.int64)


def _shrunk(indices, values, center):
    return (values[indices] - center).sum() / (len(indices) + 2.)


def _opponent_strength(history, horses):
    """Update a decayed, pairwise field rating using completed races only."""
    h = history.sort_values(["race_date", "race_id", "horse_number"], kind="stable")
    dates = _stamps(h.race_date)
    codes, lookup = pd.factorize(h.horse_id)
    chosen = np.flatnonzero(lookup.isin(horses))
    keep = np.zeros(len(lookup), dtype=bool)
    keep[chosen] = True
    state = np.zeros((3, len(lookup)))
    past = np.full((3, len(lookup)), -1e6)
    ranks = h.finish_order.to_numpy(float)
    ranks = np.where(h.result_status.eq("finished").to_numpy(bool) & np.isfinite(ranks), ranks, 100.)
    tracks = h.track_code.to_numpy(int) - 1
    ids = h.race_id.to_numpy()
    edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(h)]
    values = np.zeros(len(h))
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi - lo < 2:
            continue
        category, day = tracks[lo], dates[lo]
        runners = codes[lo:hi]
        score = state[category, runners] * np.exp2((past[category, runners] - day) / 540.)
        rank = ranks[lo:hi]
        actual = .5 + .5 * np.sign(rank[None, :] - rank[:, None])
        expected = 1. / (1. + np.exp(score[None, :] - score[:, None]))
        values[lo:hi] = score + .30 * (actual - expected).sum(axis=1) / (hi - lo - 1)
        state[category, runners] = values[lo:hi]
        past[category, runners] = day
    take = keep[codes]
    return h.loc[take].assign(_day=dates[take], _rating=values[take])


def _form(history, targets, available_clocks):
    book = history.groupby("horse_id", sort=False).indices
    cbook = available_clocks.groupby("horse_id", sort=False).indices
    days, cdays = history._day.to_numpy(int), _stamps(available_clocks.race_date)
    tracks = history.track_code.to_numpy(int)
    ranks = history.finish_order.to_numpy(float)
    sizes = history.field_size.to_numpy(int)
    venues = history.venue_code.astype(int).to_numpy()
    dists = history.distance.to_numpy(float)
    rating = history._rating.to_numpy(float)
    finished = history.result_status.eq("finished").to_numpy(bool) & np.isfinite(ranks)
    rankscore = np.where(finished, 1 - (ranks - 1) / (sizes - 1), 0.)
    stats = available_clocks[["clock_quality", "early", "late", "passing_gain"]].to_numpy(float)
    out = np.zeros((len(targets), 23))
    for i, (row, day) in enumerate(zip(targets.itertuples(index=False), _stamps(targets.race_date), strict=True)):
        idx = book.get(row.horse_id)
        if idx is None:
            continue
        before = day - v1.inputs.LAG_DAYS
        prior = idx[:np.searchsorted(days[idx], before, side="right")]
        if len(prior) == 0:
            continue
        jump = prior[tracks[prior] == 3]
        flat = prior[tracks[prior] != 3]
        for track in range(1, 4):
            relevant = prior[tracks[prior] == track]
            if len(relevant):
                out[i, track - 1] = rating[relevant[-1]] * np.exp2((days[relevant[-1]] - day) / 540.)
        if len(jump):
            recent, back = jump[-3:], jump[-8:-3]
            rank_now = _shrunk(recent, rankscore, .43)
            finish_now = _shrunk(recent, finished, .88)
            out[i, 3:9] = [
                rank_now, rank_now - _shrunk(back, rankscore, .43),
                finish_now, finish_now - _shrunk(back, finished, .88),
                float(not finished[jump[-1]]), ((~finished[jump[-8:]]).sum() / (len(jump[-8:]) + 3.)),
            ]
            out[i, 9:13] = [
                np.log1p(day - days[jump[-1]]) / 6,
                float(tracks[prior[-1]] != 3), min(4, (days[flat] > days[jump[-1]]).sum()) / 4,
                np.clip((row.distance - dists[jump[-1]]) / 700, -1.5, 1.5),
            ]
            venue = jump[venues[jump] == int(row.venue)]
            distance = jump[np.abs(dists[jump] - row.distance) <= 250]
            out[i, 13:16] = [_shrunk(venue[-5:], rankscore, .43), _shrunk(distance[-5:], rankscore, .43),
                             float(len(venue) == 0)]
        if len(flat):
            out[i, 16] = (rankscore[flat[-4:]] - .48).sum() / (len(flat[-4:]) + 2.)
        seen = cbook.get(row.horse_id)
        if seen is not None:
            hit = seen[:np.searchsorted(cdays[seen], before, side="right")][-8:]
            if len(hit):
                center = np.array([.48, .50, .50, 0.])
                means = []
                for part in (hit[-3:], hit[:-3]):
                    recent = stats[part] - center
                    means.append(np.nansum(recent, axis=0) / (np.isfinite(recent).sum(axis=0) + 1.5))
                out[i, 17:23] = [*(means[0] - means[1]), means[0][0], means[0][1]]
    return out


def _design(panel, form):
    rows, p = panel.rows, panel.p
    starts, sizes, race = panel.starts, panel.sizes, panel.races
    normalized = ref.adjustment._scale
    experience = np.nan_to_num(rows.jump_starts.to_numpy(float, na_value=np.nan))
    newcomer = (experience <= 2).astype(float)
    first = (experience == 0).astype(float)
    strength = np.log(np.maximum(sizes[race] * p[:, 0], 1e-8)).clip(-3, 3)
    kyi = normalized(rows[list(release.KYI)].to_numpy(float, na_value=np.nan), panel)
    idm = normalized(rows[["idm"]].to_numpy(float, na_value=np.nan), panel)[:, 0]
    early = form[:, 22]
    front = np.add.reduceat((early > .04).astype(float), starts)[race] / sizes[race]
    flat = .5 * (form[:, 0] + form[:, 1])
    course = form[:, 13:16]
    route = form[:, 12]
    distance = (rows.distance.to_numpy(float) - 3000) / 700.
    newest = form[:, 9]
    clock_latest = form[:, 21]
    groups = {
        "opponent_jump": np.column_stack([form[:, 2], form[:, 2] * strength, form[:, 2] * newest]),
        "opponent_flat": np.column_stack([form[:, :2], flat * first, form[:, 16] * first]),
        "opponent_transfer": np.column_stack([form[:, :3], flat * newcomer, (form[:, 2] - flat) * newcomer,
                                               form[:, 16] * newcomer, flat * form[:, 10]]),
        "reliability_trend": np.column_stack([form[:, 3:9], form[:, 4] * strength, form[:, 7] * strength]),
        "race_return": np.column_stack([form[:, 9:13], form[:, 9] * strength, form[:, 9] * form[:, 10],
                                         flat * form[:, 10], clock_latest * newest]),
        "clock_trend": np.column_stack([form[:, 17:23], clock_latest * form[:, 17], form[:, 17] * newest]),
        "course_transfer": np.column_stack([course, route, distance * route, course[:, :2] * distance[:, None],
                                            strength * course[:, 2], clock_latest * course[:, 2]]),
        "early_position_context": np.column_stack([early, early * front, form[:, 20] * front, early * distance,
                                                     form[:, 19] * front, strength * early * front]),
        "index_disagreement": np.column_stack([kyi[:, 0] - kyi[:, 1], kyi[:, 0] * kyi[:, 1],
                                              kyi * newcomer[:, None], (kyi[:, 1] - idm) * strength,
                                              clock_latest * kyi[:, 0], form[:, 17] * kyi[:, 1]]),
    }
    groups["combined"] = np.column_stack(list(groups.values()))
    return {name: np.clip(x - (np.add.reduceat(x, starts, axis=0) / sizes[:, None])[race], -4, 4)
            for name, x in groups.items()}


def _fit_clock(fold):
    panel = ref._panel(fold.rows, fold.probabilities)
    recipe = release.RECIPE
    matrix = previous._design(panel, fold.clock[:, recipe["clock_version"]], fold.pedigree)[recipe["family"]]
    return ref.adjustment._fit(panel, matrix, 1. / panel.sizes[panel.races], recipe["penalty"])


def _clock_baseline(fold, parents, fitted):
    v2_fold = previous._rebased(fold, parents)
    values, missing = release.apply(v2_fold.rows, v2_fold.probabilities, v2_fold.clock, fitted)
    rows = fold.rows.assign(v3_fallback=fold.rows.race_id.map(missing).fillna(""))
    failed = rows.v3_fallback.ne("").to_numpy()
    np.testing.assert_array_equal(values[failed], v2_fold.probabilities[failed])
    return v2_fold._replace(rows=rows, probabilities=values)


def _fit(taken, form, keys):
    panel = ref._panel(taken.rows, taken.probabilities)
    matrices = _design(panel, form)
    field_weight = taken.rows.v3_fallback.eq("").to_numpy() / panel.sizes[panel.races]
    common.require(field_weight.sum() > 0., "OBSTACLE_V3_FOLLOWUP_EMPTY_FIT")
    weights = {"field": field_weight, "upper_ranks": field_weight * (1 + .5 * panel.p[:, 2])}
    return {k: ref.adjustment._fit(panel, matrices[k[0]], weights[k[1]], k[2]) for k in keys}


def _score(taken, form, fitted, trials):
    panel = ref._panel(taken.rows, taken.probabilities)
    eligible = taken.rows.v3_fallback.eq("").to_numpy()[:, None]
    matrices, adjusted = _design(panel, form), {}
    for rule in trials:
        k = rule["family"], rule["weight"], rule["penalty"]
        if k not in adjusted:
            adjusted[k] = panel._balanced(matrices[k[0]] @ fitted[k])
        p = np.where(eligible, panel.p + rule["share"] * (adjusted[k] - panel.p), panel.p)
        panel.check(p)
        yield common.digest(rule), p


def _recent_history(h, stamps, cutoffs):
    members = {stamp: v1.inputs._recent_members(v1.ROOT, date.fromisoformat(stamp) - timedelta(days=v1.inputs.LAG_DAYS),
                                               datetime.fromisoformat(cutoffs[stamp]["cutoff"])) for stamp in stamps}
    is_available = {stamp: {m.day.isoformat(): common.digest(v1.inputs.morning.reference(m)) for m in vals}
                    for stamp, vals in members.items()}
    unique = {m.day.isoformat(): m for vals in members.values() for m in vals}
    ordered = sorted(unique)
    for stamp, current in members.items():
        # The ratings include earlier results, so a usable set must be an exact prefix of the global result ledger.
        compared = {day: common.digest(v1.inputs.morning.reference(unique[day])) for day in ordered[:len(current)]}
        common.require(compared == is_available[stamp] and [v1.inputs.morning.reference(m) for m in current]
                       == cutoffs[stamp]["formal_sed"], "OBSTACLE_V3_FOLLOWUP_FORMAL_PROVENANCE")
    extra = [v1.inputs._history_frame(v1.inputs.sed_history(m)) for m in unique.values()]
    timing = [x for m, frame in zip(unique.values(), extra, strict=True)
              for x in clock.decode_finishers(m, clock.keys(frame.loc[frame.track_code.eq(3) & frame.result_status.eq("finished")]))]
    combined = pd.concat([h, *(x[HISTORY_COLUMNS] for x in extra)], ignore_index=True) if extra else h
    return combined, timing, {stamp: list(seen) for stamp, seen in is_available.items()}


def _outcome(rows, p):
    layout = v1.labels._fast_layout(rows)
    losses = v1.labels._scores(p, layout)
    return {name: losses[name] for name in v1.METRICS}


def _evaluation(periods, fits, selected, store):
    scored, hashes = {}, {}
    for names, fit in fits:
        for name in names:
            fold, design = periods[name]
            output = fold.rows[[*v1.KEYS, "field_size", "finish_order", "win", "top2", "top3", "place", "place_slots",
                                "place_training_eligible", "result_status", "v3_fallback"]].copy()
            for i, head in enumerate(release.serving.PROBABILITIES):
                output[f"v3_{head}"] = fold.probabilities[:, i]
            reports = {}
            for key, p in _score(fold, design, fit, selected):
                result = v1._quality(fold.rows, p, {"v3": fold.probabilities})
                result["delta"] = {m: result["metrics"]["candidate"][m] - result["metrics"]["v3"][m]
                                   for m in v1.METRICS}
                panel = ref._panel(fold.rows, fold.probabilities)
                diagnostics = ref._score(panel, p, detail=True) if name == "morning" else {}
                if diagnostics:
                    result["leave_one_day_improves_all_three"] = diagnostics["leave_one_day_improves_all_three"]
                reports[key] = result
                for i, head in enumerate(release.serving.PROBABILITIES):
                    output[f"{key[:12]}_{head}"] = p[:, i]
            scored[name] = reports
            if name in ("morning", "recent_pooled", "older_pooled"):
                path = store.write_parquet(f"{name}-predictions.parquet", output)
                hashes[name] = common.file_sha(path)
    return scored, hashes


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    modules = (release, v2, clock, previous, ref, ref.adjustment, v1.labels)
    pins = {str(Path(f)): common.file_sha(Path(f)) for f in (__file__, *(m.__file__ for m in modules))}
    latest_path = release.release_path(v1.ROOT)
    latest = ref._read_input(latest_path, "release_sha", pins)
    receipt = ref._read_input(release.serving.obstacle_clock_activation_path(v1.ROOT), "active_sha", pins)
    effective = date.fromisoformat(receipt["effective_date"])
    common.require(receipt["release_sha"] == latest["release_sha"]
                   and release.serving.obstacle_release_for(v1.ROOT, effective, now=datetime.now(UTC)) == receipt,
                   "OBSTACLE_V3_FOLLOWUP_CURRENT_RELEASE")
    parent, deployed_clock, archived_clocks = release.verify_release(v1.ROOT, latest)
    base, _, evidence, dataset = ref._paths(pins)
    checked, c7, idm = v2.verify_release(v1.ROOT, parent)
    common.require(checked == base, "OBSTACLE_V3_FOLLOWUP_PARENT_RELEASE")
    scores = ref._read_input(v1._manifest_file(latest_path.parent, latest, "evaluation.json"), "evaluation_sha", pins)
    original = dataset["original_morning_manifest"]
    manifest = adoption.publisher.rank._manifest(
        previous.replay._hashed(Path(original["path"]), original["sha256"], pins), "jrdb-morning-dataset-v1",
    )
    expected_morning = pd.read_parquet(v1._manifest_file(latest_path.parent, latest, "morning-predictions.parquet"))
    stamps = sorted(expected_morning.race_date.unique())
    raw_members = adoption._morning_raw(manifest, stamps)
    history_path = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(history_path)] = common.file_sha(history_path)
    history = pd.read_parquet(history_path, columns=HISTORY_COLUMNS)
    history, latest_clocks, seen = _recent_history(history, stamps, dataset["morning_form"])
    cards, _ = previous.shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = previous.shared.attach(previous.shared.attach(rows, cards), previous._comparison_cards(dataset, pins))
    _, c7_rule, _ = previous.replay._recipe(pins)
    trials = [dict(family=f, weight=w, penalty=p, share=s) for f, w, p, s in product(FAMILIES, WEIGHTS, PENALTIES, SHARES)]
    registration = common.seal({
        "release_sha": latest["release_sha"], "activation_sha": receipt["active_sha"], "effective_date": effective.isoformat(),
        "selection_year": ref.SELECTION_YEAR, "fit_years": list(ref.FIT_YEARS), "test_years": list(ref.HOLDOUT_YEARS),
        "older_test_years": list(OLD_TEST), "older_fit_years": list(OLD_TRAIN), "same_day_win_or_place_odds_used": False,
        "source_pins": pins, "rules": trials, "formal_result_lag_days": v1.inputs.LAG_DAYS,
        "selection": "One recipe per family using worst relative change among win NLL, top2 Brier, and official paid-place Brier in 2023. Overall top recipe identified on the same year before holdouts; family alternatives are secondary diagnostics.",
        "scope": "Historical v1 uses year-vintage refits; 2023 and 2024–26 use the exact deployed v2 and v3 coefficients. The 2015–17 test uses an earlier refit of those same recipes and independently refits challengers on 2010–14. No prior closing or morning market prices enter the challenger. Original saved morning races are reused from prior validations.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    print("verified releases and signed archive; building causal opponent and form signals", flush=True)

    morning_parts, replay_inputs = [], {}
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = adoption.publisher.morning.build_features(day, raw_members[stamp], cutoff)
        entries = raw.loc[raw.track_code.eq(3) & raw.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
        p, proof = release.predict(v1.ROOT, latest, entries, day, cutoff)
        common.require(not proof["fallback_races"] and proof["recent_formal_sed"] == dataset["morning_form"][stamp]["formal_sed"],
                       "OBSTACLE_V3_FOLLOWUP_SAVED_SOURCE")
        replay_inputs[stamp] = {"cutoff": cutoff.isoformat(), "recent_formal_sed": proof["recent_formal_sed"],
                                "races": int(entries.race_id.nunique()), "runners": len(entries)}
        morning_parts.append((entries[[*v1.KEYS, "idm", *release.KYI]], p))
    raw = pd.concat([x[0] for x in morning_parts], ignore_index=True)
    p = np.concatenate([x[1] for x in morning_parts])
    pd.testing.assert_frame_equal(raw[v1.KEYS], expected_morning[v1.KEYS], check_exact=True)
    np.testing.assert_array_equal(p, expected_morning[[f"candidate_{k}" for k in release.serving.PROBABILITIES]].to_numpy(float))
    projected = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    projected = projected.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    projected = previous.shared.attach(projected, raw)
    outcomes, settled = previous.replay._outcomes(dataset, pins)
    morning = projected.merge(outcomes, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(morning[v1.KEYS].equals(raw[v1.KEYS]) and morning.training_eligible.all()
                   and settled["manifest_sha"] == scores["settlement_sha"], "OBSTACLE_V3_FOLLOWUP_MORNING_LABEL_SOURCE")
    morning = previous.Fold(morning.assign(v3_fallback=""), p, np.empty((len(morning), 0)), np.empty((len(morning), 0)))
    horses = pd.Index(pd.concat([rows.horse_id, morning.rows.horse_id], ignore_index=True).unique())
    rating = _opponent_strength(history, horses)
    features = _form(rating, rows, archived_clocks)
    morning_clocks = pd.concat([archived_clocks, clock.enrich(latest_clocks)], ignore_index=True).sort_values(
        ["race_date", "race_id"], kind="stable") if latest_clocks else archived_clocks
    archive_end = v1.inputs.ARCHIVE_END.isoformat()
    morning_features = np.concatenate([
        _form(rating.loc[rating.race_date.le(archive_end) | rating.race_date.isin(seen[stamp])], block,
              morning_clocks.loc[morning_clocks.race_date.le(archive_end) | morning_clocks.race_date.isin(seen[stamp])])
        for stamp, block in morning.rows.groupby("race_date", sort=True)
    ])
    archives = clock.project(rows, archived_clocks)
    vintages, dates = {}, rows.race_date.str[:4].astype(int).to_numpy()
    for year in (*range(2009, 2018), *range(2018, 2027)):
        frame, p, proof = ref._historical(rows, base, evidence, year)
        take = dates == year
        common.require(frame[v1.KEYS].equals(rows.loc[take, v1.KEYS].reset_index(drop=True))
                       and proof["train_last"] < proof["calibration_last"] < proof["eval_first"], "OBSTACLE_V3_FOLLOWUP_TIME")
        vintages[year] = previous.Fold(frame, p, archives[take], np.zeros((len(p), 8)))
        print(f"verified chronological v1 replay {year}: {frame.race_id.nunique()} races", flush=True)

    def combine(years):
        return previous._assemble([vintages[y] for y in years])

    older_parents = previous._fit_earlier_base(combine(clock.OLD_FIT), c7_rule)
    older_v2 = {year: previous._rebased(vintages[year], previous._fit_earlier_base(combine(range(2009, year)), c7_rule))
                for year in OLD_TRAIN}
    earlier_clock = _fit_clock(previous._assemble(list(older_v2.values())))
    development = _clock_baseline(combine(ref.FIT_YEARS), older_parents, earlier_clock)
    periods = {str(year): (_clock_baseline(vintages[year], (c7, idm), deployed_clock), features[dates == year])
               for year in (ref.SELECTION_YEAR, *ref.HOLDOUT_YEARS)}
    periods.update({str(year): (_clock_baseline(vintages[year], older_parents, earlier_clock), features[dates == year])
                    for year in OLD_TEST})
    periods["morning"] = morning, morning_features
    for pooled, years in (("recent_pooled", ref.HOLDOUT_YEARS), ("older_pooled", OLD_TEST)):
        periods[pooled] = (previous._assemble([periods[str(y)][0] for y in years]), features[np.isin(dates, years)])
    parity = {}
    for group, expected in ((scores["holdouts"], (*map(str, ref.HOLDOUT_YEARS), "recent_pooled", "morning")),
                            (scores["older_holdouts"], (*map(str, OLD_TEST), "older_pooled"))):
        for name in expected:
            period, _ = periods[name]
            actual = _outcome(period.rows, period.probabilities)
            by_race = period.rows[["race_id", "v3_fallback"]].drop_duplicates().v3_fallback.value_counts().to_dict()
            checked = group[name]["metrics"]["candidate"]
            differences = {name: actual[name] - checked[name] for name in v1.METRICS}
            if len(by_race) == 1 and "" in by_race:
                np.testing.assert_allclose(list(differences.values()), 0., atol=1e-12, rtol=0)
            parity[name] = {"production_fallback_counts": {k: n for k, n in by_race.items() if k},
                            "production_delta_vs_frozen_research_replay": differences}
    keys = list(product(FAMILIES, WEIGHTS, PENALTIES))
    fitted = _fit(development, features[np.isin(dates, ref.FIT_YEARS)], keys)
    dev, design = periods[str(ref.SELECTION_YEAR)]
    baseline = _outcome(dev.rows, dev.probabilities)
    values = {key: _outcome(dev.rows, trial) for key, trial in _score(dev, design, fitted, trials)}

    def priority(item):
        key = common.digest(item)
        rel = [values[key][k] / baseline[k] - 1 for k in v1.METRICS]
        return max(rel), sum(rel), key

    selected = sorted([min((rule for rule in trials if rule["family"] == family), key=priority) for family in FAMILIES], key=priority)
    best = common.digest(selected[0])
    selection = common.seal({"registration_sha": registration["registration_sha"], "best": best,
                             "family_rules": selected, "development_v3": baseline, "development_losses": values}, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"locked {len(selected)} family rules from {len(trials)} 2023 trials; {selected[0]['family']} first", flush=True)

    # Fit the older challengers with an earlier v3 transport for each training year.
    # 2010 has insufficient earlier v2 residual history to estimate a clock overlay, so use its exact v2.
    early_training = []
    for y, fold in older_v2.items():
        offsets = [value for name, value in older_v2.items() if name < y]
        if offsets:
            matrix = _fit_clock(previous._assemble(offsets))
            p, fallback = release.apply(fold.rows, fold.probabilities, fold.clock, matrix)
            fields = fold.rows.assign(v3_fallback=fold.rows.race_id.map(fallback).fillna(""))
            fold = fold._replace(rows=fields, probabilities=p)
        else:
            fold = fold._replace(rows=fold.rows.assign(v3_fallback=""))
        early_training.append(fold)
    old_fit = _fit(previous._assemble(early_training), features[np.isin(dates, OLD_TRAIN)],
                   sorted({(r["family"], r["weight"], r["penalty"]) for r in selected}))
    reports, predictions = _evaluation(periods, (
        ((*map(str, ref.HOLDOUT_YEARS), "recent_pooled", "morning"), fitted),
        ((*map(str, OLD_TEST), "older_pooled"), old_fit),
    ), selected, store)
    gate = {key: {period: all(score < 0 for score in reports[period][key]["delta"].values()) for period in reports}
            for key in reports["morning"]}
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "release_sha": latest["release_sha"], "rules_screened": len(trials),
        "selection_year": ref.SELECTION_YEAR, "best_2023": best, "candidates": {common.digest(r): r for r in selected},
        "baseline_archive_replay": parity, "morning_bit_exact_release_prediction_parity": True,
        "all_three_improve": gate, "metrics": list(v1.METRICS), "reports": reports, "prediction_files": predictions,
        "same_day_win_or_place_odds_used": False, "morning_input_receipts": replay_inputs,
        "settlement_sha": settled["manifest_sha"], "limitations": [
            "Place Brier uses official paid place events, including the different paying threshold in small fields.",
            "Archived v3 reproduces the frozen release with its field guard. Both incumbent and challengers keep the v2 probability exactly in races with guarded v3 inputs.",
            "The six morning races and both historical cohorts were used to validate the existing v3; they are chronological robustness checks, not a pristine prospective sample.",
            "The older check also refits v1, v2, and v3 to their chronological recipes; production v3 probabilities are reproduced directly for real saved morning and recent v3 vintage scores.",
        ],
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
