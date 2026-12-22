"""Research JRDB collateral form on the exact v9 turf probability route."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_pace_release as pace
from . import stable_v8_turf_distance_form as previous

common, probe, form = previous.common, previous.probe, previous.form
ROOT, serving, KEYS, METRICS = previous.ROOT, previous.serving, previous.KEYS, previous.METRICS
CHECK = ("2025", "2026", "morning")
LAG = form.ability.LAG
REQUIRED = ("distance", "track_code", *pace.RAW_FEATURES, "workout_relative_index", "previous_days_ago")
COLUMNS = (
    "before", "before_ahead", "before_gap", "after", "after_ahead", "after_gap",
    "after_change", "after_check_count", "h2h_finish", "h2h_clock",
    "h2h_count", "own_local_finish", "own_local_clock",
)
SCOPES = ("all", "short", "middle", "long", "next_race_supported", "repeated_opponents")
FAMILIES = (
    "opponents_before", "opponents_next", "relative_opponent_form", "head_to_head",
    "race_strength_and_form", "strong_field_workout", "comparable_trip", "all_information",
)


def _chronological_history(raw):
    turf = raw.loc[raw.track_code.eq(1)]
    identity = turf[["horse_id", "race_date", "race_id"]].assign(
        seen_on=pd.to_datetime(turf.race_date).astype("datetime64[us]")
    ).drop(columns="race_date")
    result = form._field_scores(turf).merge(
        identity, on=["horse_id", "seen_on"], validate="one_to_one",
    ).sort_values(["horse_id", "seen_on"], kind="stable").reset_index(drop=True)
    result["pos"] = np.arange(len(result))
    groups = result.groupby("horse_id", sort=False)
    recent = groups["finish"].rolling(3, min_periods=1).mean().droplevel(0).reindex(result.index)
    previous_values = result[["horse_id", "effective_on"]].assign(before=recent)
    lookup = pd.merge_asof(
        result[["horse_id", "seen_on", "pos"]].sort_values("seen_on"),
        previous_values.sort_values("effective_on"),
        left_on="seen_on", right_on="effective_on", by="horse_id", direction="backward",
    ).sort_values("pos")
    result["before"] = lookup.before.to_numpy()
    for i in (1, 2):
        next_day = groups.seen_on.shift(-i)
        legal = (next_day - result.seen_on).dt.days.between(1, 105)
        result[f"next_day{i}"] = (next_day + pd.Timedelta(days=LAG)).where(legal)
        result[f"next_finish{i}"] = groups.finish.shift(-i).where(legal)
    return result


def _load_results(pins, dates):
    path = form.core.refine.RELEASE / "manifest.json"
    archive = probe.roi._sealed(path, "release_sha")
    raw = path.with_name("form.parquet")
    common.require(common.file_sha(raw) == archive["files"][raw.name], "TURF_COLLATERAL_ARCHIVE_DRIFT")
    morning_path = form.core.MORNING
    morning = form.core.refine.rank._manifest(morning_path, "jrdb-morning-dataset-v1")
    pins.update({str(p): common.file_sha(p) for p in (path, raw, morning_path)})
    data = pd.read_parquet(raw, columns=[*KEYS, *form.PAST])
    history = _chronological_history(data)
    captured, availability, cached = {}, {}, {}
    snapshots = {(): history}
    for stamp in np.unique(dates):
        cutoff = datetime.fromisoformat(morning["days"][stamp]["cutoff"])
        end = date.fromisoformat(stamp) - timedelta(days=LAG)
        common.require(datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
                       "TURF_COLLATERAL_ARCHIVE_LATE")
        members = form.deployed._recent(end, cutoff)
        for member in members:
            if member.source_id not in cached:
                cached[member.source_id] = form.deployed._result_fields(member)[0][[*KEYS, *form.PAST]]
        edition = tuple(m.source_id for m in members)
        if edition not in snapshots:
            snapshots[edition] = _chronological_history(
                pd.concat([data, *(cached[source] for source in edition)], ignore_index=True)
            )
        captured[stamp] = snapshots[edition]
        availability[stamp] = {
            "cutoff": cutoff.isoformat(), "last_eligible_date": end.isoformat(),
            "added_sed": [form.core.morning.reference(member) for member in members],
        }
    return history, captured, availability


def _collateral(cards, history):
    n = len(cards)
    target = cards[["race_id", "race_date", "horse_id", "distance"]].rename(
        columns={"race_id": "target_race", "distance": "target_distance"}
    ).assign(target_row=np.arange(n), target_day=pd.to_datetime(cards.race_date))
    old = history[["horse_id", "race_id", "seen_on", "distance", "finish", "clock"]]
    starts = target.merge(old, on="horse_id", validate="many_to_many")
    days_ago = (starts.target_day - starts.seen_on).dt.days
    starts = starts.loc[days_ago.between(LAG, 365) & starts.finish.notna()].sort_values(
        ["target_row", "seen_on"], ascending=[True, False], kind="stable",
    ).groupby("target_row", sort=False).head(4)
    starts = starts.assign(link=np.arange(len(starts)))
    opponents = history[["race_id", "seen_on", "horse_id", "finish", "clock", "before",
                         "next_day1", "next_finish1", "next_day2", "next_finish2"]]
    pairs = starts.merge(opponents, on=["race_id", "seen_on"], suffixes=("", "_rival"),
                         validate="many_to_many")
    pairs = pairs.loc[pairs.horse_id.ne(pairs.horse_id_rival) & pairs.finish_rival.notna()].copy()
    rival_future = np.column_stack([
        pairs[f"next_finish{i}"].where(pairs[f"next_day{i}"].le(pairs.target_day)).to_numpy(float)
        for i in (1, 2)
    ])
    seen = np.isfinite(rival_future).sum(axis=1)
    pairs["after"] = np.divide(np.nansum(rival_future, axis=1), seen,
                               out=np.full(len(seen), np.nan), where=seen > 0)
    pairs["after_change"] = pairs.after - pairs.before
    ahead = pairs.finish_rival.lt(pairs.finish)
    pairs["before_ahead"] = pairs.before.where(ahead)
    pairs["after_ahead"] = pairs.after.where(ahead)
    pairs["after_check_count"] = (seen > 0).astype(float)
    shared = target[["target_race", "horse_id"]].rename(columns={"horse_id": "horse_id_rival"}).assign(shared=True)
    pairs = pairs.merge(shared, on=["target_race", "horse_id_rival"], how="left", validate="many_to_one")
    repeated = pairs.shared.eq(True).to_numpy(dtype=bool, na_value=False)
    pairs["h2h_count"] = repeated.astype(float)
    pairs["h2h_finish"] = (pairs.finish_rival - pairs.finish).where(repeated)
    pairs["h2h_clock"] = (pairs.clock_rival - pairs.clock).where(repeated)
    per_start_columns = ("before", "before_ahead", "after", "after_ahead", "after_change",
                         "after_check_count", "h2h_count", "h2h_finish", "h2h_clock")
    by_start = previous.weighted(pairs.rename(columns={"link": "row"}), per_start_columns,
                                 np.ones(len(pairs)), len(starts))
    frame = pd.concat([starts.reset_index(drop=True), by_start], axis=1)
    frame["before_gap"] = frame.before - frame.finish
    frame["after_gap"] = frame.after - frame.finish
    frame["own_local_finish"], frame["own_local_clock"] = frame.finish, frame.clock
    days_ago = (frame.target_day - frame.seen_on).dt.days.to_numpy()
    distance_delta = (frame.distance - frame.target_distance).abs().to_numpy()
    weight = np.exp(-days_ago / 130 - distance_delta / 475)
    return previous.weighted(frame.rename(columns={"target_row": "row"}), COLUMNS, weight, n)


def _align(panel, source, history):
    cards = panel.rows[KEYS].merge(source, on=KEYS, how="left", validate="one_to_one")
    common.require(len(cards) == len(panel.rows) and cards.track_code.eq(1).all()
                   and cards.distance.gt(0).all(), "TURF_COLLATERAL_CARD_MISMATCH")
    if isinstance(history, dict):
        derived = pd.concat([
            _collateral(day, history[stamp]).set_axis(day.index)
            for stamp, day in cards.groupby("race_date", sort=True)
        ]).reindex(cards.index)
    else:
        derived = _collateral(cards, history)
    return cards, derived


def _structures(panel, cards, data):
    normalized = previous.form._standardize(data, panel)
    index = {name: i for i, name in enumerate(COLUMNS)}

    def block(*names):
        return normalized[:, [index[name] for name in names]]

    before = block("before", "before_ahead", "before_gap")
    after = block("after", "after_ahead", "after_gap", "after_change")
    h2h = block("h2h_finish", "h2h_clock", "h2h_count")
    own = block("own_local_finish", "own_local_clock")
    extra = previous.form._standardize(cards[["workout_relative_index", "previous_days_ago"]], panel)
    distance = cards.distance.to_numpy(dtype=float)
    dist_band = np.clip((distance - 1750) / 400, -2, 2)
    got_next = data.after.notna().to_numpy()
    got_repeat = data.h2h_finish.notna().to_numpy()
    available = np.add.reduceat(got_next, panel.starts) / panel.sizes
    repeated = np.add.reduceat(got_repeat, panel.starts) / panel.sizes
    scope = {
        "all": np.ones(len(panel.sizes), dtype=bool),
        "short": distance[panel.starts] <= 1400,
        "middle": (distance[panel.starts] > 1400) & (distance[panel.starts] <= 2000),
        "long": distance[panel.starts] > 2000,
        "next_race_supported": available >= 2 / 3,
        "repeated_opponents": repeated >= 1 / 3,
    }
    terms = (
        before, after, np.column_stack([before, after]),
        h2h, np.column_stack([before, after, own]),
        np.column_stack([after, own, extra, after[:, 0] * extra[:, 0]]),
        np.column_stack([after, own, after[:, 0] * dist_band, own[:, 1] * dist_band]),
        np.column_stack([before, after, own, h2h, extra, after[:, 0] * extra[:, 0]]),
    )
    return dict(zip(FAMILIES, terms, strict=True)), scope


def _bound(panels, values, rule, scope, *, by_morning=False):
    metrics = probe.accuracy.METRICS
    baseline, candidate = ({m: ([], []) for m in metrics} for _ in range(2))
    days = []
    for name, panel in panels.items():
        p, mask = values[name], scope[name][rule["scope"]]
        events = probe.accuracy._events(panel.rows, p, panel.labels)
        days.extend(panel.days[mask])
        for bucket, observed in ((baseline, panel.base), (candidate, events)):
            for m in metrics:
                nums, counts = observed[m]
                bucket[m][0].append(nums[mask])
                bucket[m][1].append(counts[mask])
    base, revised = [{m: tuple(np.concatenate(s) for s in buckets[m]) for m in metrics}
                     for buckets in (baseline, candidate)]
    day_vector = np.asarray(days)
    common.require(len(days) > 0 and all(d.sum() > 0 for _, d in base.values()), "TURF_COLLATERAL_EMPTY")
    losses, control = probe.accuracy._summarize(revised), probe.accuracy._summarize(base)
    delta = {m: losses[m] - control[m] for m in METRICS}
    unique = np.unique(day_vector)
    pairs = probe.accuracy._day_bounds(revised, base, day_vector) if len(unique) >= 5 else {}
    by_day = {str(day): {
        m: float((revised[m][0][day_vector == day] - base[m][0][day_vector == day]).sum()
                 / base[m][1][day_vector == day].sum())
        for m in METRICS if base[m][1][day_vector == day].sum() > 0
    } for day in unique} if by_morning else None
    leave_one = sum(
        all((revised[m][0] - base[m][0])[day_vector != day].sum() < 0 for m in METRICS)
        for day in unique
    ) if by_morning else None
    return {"races": len(days), "days": len(unique), "baseline": control, "candidate": losses,
            "delta": delta, "paired_day95": {m: pairs[m] for m in METRICS if m in pairs},
            "by_day": by_day, "leave_one_day_all_three": leave_one}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    proof_path = probe.INPUT / "report.json"
    registered_path = probe.INPUT / "registration.json"
    proof = probe.roi._sealed(proof_path, "report_sha")
    registered = probe.roi._sealed(registered_path, "registration_sha")
    common.require(proof["registration_sha"] == registered["registration_sha"]
                   and registered["market_prices_at_target_used"] is False, "TURF_COLLATERAL_PRICE_CONTRACT")
    _, pins = previous.residual._feature_inputs()
    active_path = serving.dirt_pace_activation_path(ROOT)
    active = probe.roi._sealed(active_path, "active_sha")
    now = datetime.now(UTC)
    draw = serving.dirt_draw_activation(ROOT, now=now)
    turf = serving.turf_identity_activation(ROOT, now=now)
    common.require(serving.release_for(ROOT, date.fromisoformat(active["effective_date"]), now=now) == active,
                   "TURF_COLLATERAL_V9_NOT_ACTIVE")
    common.require(draw is not None and turf is not None and proof["release_sha"] == turf["release_sha"],
                   "TURF_COLLATERAL_PARENT_RELEASE")
    draw_coeff = previous.release.load(ROOT, draw, turf)
    pace_coeff = pace.load(ROOT, active, draw)
    release_path = pace.release_path(ROOT)
    manifest = probe.roi._sealed(release_path, "release_sha")
    pins.update({str(p): common.file_sha(p) for p in (
        Path(__file__), Path(previous.__file__), Path(form.__file__), proof_path, registered_path,
        active_path, release_path, *(release_path.with_name(k) for k in manifest["files"]),
        serving.dirt_draw_activation_path(ROOT), serving.turf_identity_activation_path(ROOT),
        previous.release.release_path(ROOT), serving.turf_identity_release_path(ROOT),
    )})
    panels = {split: panel for (surface, split), panel in probe._prepared() if surface == "turf"}
    cards = {key: pd.read_parquet(path, columns=[*KEYS, *REQUIRED])
             for key, path in (("historical", probe.forecast.dirt.t.HISTORY),
                               ("morning", probe.forecast.c.REPLAY.with_name("morning-features.parquet")))}
    for split in panels:
        path = probe.roi._pinned(probe.INPUT, proof, f"{split}/forecasts.parquet")
        pins[str(path)] = common.file_sha(path)
    common.require(not set(panels["2026"].days) & set(panels["morning"].days),
                   "TURF_COLLATERAL_HOLDOUT_OVERLAP")
    historical, morning, availability = _load_results(pins, panels["morning"].days)
    rules = [dict(family=f, penalty=p, share=s, scope=c) for f, p, s, c in product(
        FAMILIES, (0.03, 0.16), (0.2, 0.4, 0.65), SCOPES,
    )]
    book = {common.digest(r): r for r in rules}
    spec = common.seal({
        "production_version": active["model_version"], "production_release_sha": active["release_sha"],
        "parent_release_sha": draw["release_sha"], "source_pins": pins, "rules": book,
        "target_win_or_place_odds_used": False, "result_lag_days": LAG, "morning_source": availability,
        "fit": "2023",
        "select": "2024 only, one per hypothesis family and per route scope by minimum worst relative loss change",
        "confirmation": list(CHECK), "confirmation_cohorts_examined_in_previous_studies": True,
        "eligibility": "At most four preceding turf races within 365 days. Opponent onward runs within 105 days "
                       "of those races enter only once seven days old at prediction. The focal horse is excluded "
                       "from opponent aggregates. JRA official settlement defines paid place and eligibility.",
    }, "registration_sha")
    store.write_json("registration.json", spec)
    designs, scopes, coverage = {}, {}, {}
    for split, panel in panels.items():
        key = "morning" if split == "morning" else "historical"
        matched, data = _align(panel, cards[key], morning if split == "morning" else historical)
        v8 = previous.release.apply(matched, panel.sizes, panel.p, draw_coeff)
        exact = pace.apply(matched, panel.sizes, v8, pace_coeff)
        common.require(np.array_equal(exact, v8) and np.array_equal(v8, panel.p), "TURF_COLLATERAL_V9_NOT_EXACT")
        designs[split], scopes[split] = _structures(panel, matched, data)
        coverage[split] = {
            "races": len(panel.sizes), "runners": len(panel.p), "days": len(set(panel.days)),
            "first_day": min(panel.days), "last_day": max(panel.days), "exact_v9_sha": previous.digest(exact),
            "observed": {k: int(val) for k, val in data.notna().sum().items()},
            "scope_counts": {k: int(mask.sum()) for k, mask in scopes[split].items()},
        }
        print("turf", split, len(panel.sizes), "exact v9", coverage[split]["scope_counts"], flush=True)
    fits = {(f, p): previous.residual._fit(panels["2023"], designs["2023"][f], p)
            for f, p in product(FAMILIES, (0.03, 0.16))}
    fit_path = store.write_json("coefficients.json", {f"{f}/{p}": m.tolist() for (f, p), m in fits.items()})

    def forecasts(split, ids):
        panel, cached = panels[split], {}
        for id_ in ids:
            rule = book[id_]
            f, p = rule["family"], rule["penalty"]
            if (f, p) not in cached:
                cached[f, p] = panel._balanced(designs[split][f] @ fits[f, p]) - panel.p
            scope = scopes[split][rule["scope"]][panel.races]
            values = np.where(scope[:, None], panel.p + rule["share"] * cached[f, p], panel.p)
            panel.check(values)
            yield id_, values

    dev = panels["2024"]
    board = {}
    for id_, values in forecasts("2024", book):
        support = scopes["2024"][book[id_]["scope"]]
        if support.sum() < 30:
            continue
        old = previous.previous.summarize(previous.previous.subset(dev.base, support))
        events = probe.accuracy._events(dev.rows, values, dev.labels)
        scores = previous.previous.summarize(previous.previous.subset(events, support))
        board[id_] = {"races": int(support.sum()), "base": old,
                      "delta": {m: scores[m] - old[m] for m in METRICS}}

    def rank(id_):
        result = board[id_]
        relative = [result["delta"][m] / result["base"][m] for m in METRICS]
        return max(relative), sum(relative), id_

    leaders = {f: min((id_ for id_ in board if book[id_]["family"] == f), key=rank) for f in FAMILIES}
    scope_leaders = {s: min((id_ for id_ in board if book[id_]["scope"] == s), key=rank) for s in SCOPES}
    frozen = sorted(set(leaders.values()) | set(scope_leaders.values()))
    select = common.seal({
        "registration_sha": spec["registration_sha"], "coefficients_sha": common.file_sha(fit_path),
        "leaders": leaders, "scope_leaders": scope_leaders,
        "overall": min(frozen, key=rank), "results": board,
    }, "selection_sha")
    store.write_json("selection.json", select)
    print("turf candidates", len(board), "fixed", len(frozen), flush=True)
    confirmation = {}
    for split in CHECK:
        confirmation[split] = dict(forecasts(split, frozen))
    result = {}
    vectors = []
    for id_ in frozen:
        rule = book[id_]
        row = {split: _bound({split: panels[split]}, {split: confirmation[split][id_]},
                             rule, scopes, by_morning=split == "morning")
               for split in CHECK}
        row["pooled_2025_2026"] = _bound(
            {split: panels[split] for split in CHECK[:2]},
            {split: confirmation[split][id_] for split in CHECK[:2]}, rule, scopes,
        )
        result[id_] = {"rule": rule, **row}
        morning_panel = panels["morning"]
        vectors.append(morning_panel.rows[[*KEYS, "win", "top2", "top3", "place", "place_training_eligible"]].assign(
            candidate=id_, adjusted=scopes["morning"][rule["scope"]][morning_panel.races],
            **{f"baseline_{name}": morning_panel.p[:, j] for j, name in enumerate(probe.HEADS)},
            **{f"candidate_{name}": confirmation["morning"][id_][:, j] for j, name in enumerate(probe.HEADS)},
        ))
    vectors_path = store.write_parquet("morning-vectors.parquet", pd.concat(vectors, ignore_index=True))
    passing = [id_ for id_, row in result.items()
               if all(max(row[split]["delta"].values()) < 0 for split in CHECK)]
    robust = [id_ for id_ in passing if (
        all(pair[1] < 0 for pair in result[id_]["pooled_2025_2026"]["paired_day95"].values())
        and result[id_]["morning"]["leave_one_day_all_three"] == result[id_]["morning"]["days"]
    )]
    return store.write_json("report.json", common.seal({
        "registration_sha": spec["registration_sha"], "selection_sha": select["selection_sha"],
        "production_release_sha": active["release_sha"], "target_win_or_place_odds_used": False,
        "rules_screened": len(board), "rules_registered": len(book), "rules_fixed": len(frozen),
        "coverage": coverage, "all_three_every_confirmation": passing, "strong_confirmation": robust,
        "selection_overall": select["overall"], "results": result, "morning_vectors_sha": common.file_sha(vectors_path),
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
