"""Evaluate directional surface transitions and local starting-gate matchups."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_v4_risk_transfer as hurdle
from . import stable_v12_expanded_morning as morning
from . import stable_v12_pace_scenarios as pace
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores
from . import stable_v7_feature_residual as fit

p, c, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS = p.KEYS, p.HEADS
CUT, LAG = "2024-07-01", hurdle.LAG
TRACKS = {"turf": 1, "dirt": 2, "obstacle": 3}
BASIC = (
    "pooled_history_control",
    "directional_phase",
    "persistent_change",
    "return_response",
    "all_transition",
)
LOCAL = ("own_pace_control", "neighbor_pace", "neighbor_and_transition")
CARD = ("track_code", "distance")
CORNERS = ("corner_1", "corner_2", "corner_3", "corner_4")
HISTORY = (*KEYS, *CARD, "field_size", "result_status", "finish_order")
WINDOW = 1095


@dataclass
class Period:
    panel: p.Panel
    design: dict
    flags: dict


def _ordinal(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype(int)


def _first_corner(form):
    first = (
        form[list(CORNERS)].where(form[list(CORNERS)].gt(0)).bfill(axis=1).iloc[:, 0]
    )
    return form[KEYS].assign(first_corner=first)


def _ledger(history, form, horses):
    rows = history.loc[
        history.horse_id.isin(horses) & history.track_code.isin(TRACKS.values())
    ]
    rows = rows.merge(
        _first_corner(form.loc[form.horse_id.isin(horses)]),
        how="left",
        on=KEYS,
        validate="one_to_one",
    )
    c.require(not rows.duplicated(KEYS).any(), "SURFACE_SEQUENCE_DUPLICATE")
    rows = rows.sort_values(["horse_id", "race_date", "race_id"], kind="stable")
    size = rows.field_size.to_numpy(float)
    finishes = rows.finish_order.to_numpy(float)
    corners = rows.first_corner.to_numpy(float)
    quality = np.where(
        rows.result_status.eq("finished")
        & (finishes >= 1)
        & (finishes <= size)
        & (size > 1),
        0.5 - (finishes - 1) / np.maximum(size - 1, 1),
        np.nan,
    )
    early = np.where(
        (corners >= 1) & (corners <= size) & (size > 1),
        0.5 - (corners - 1) / np.maximum(size - 1, 1),
        np.nan,
    )
    data = np.column_stack(
        [_ordinal(rows.race_date), rows.track_code, rows.distance, quality, early]
    )
    return {
        key: data[idx]
        for key, idx in rows.groupby("horse_id", sort=False).indices.items()
    }


def _mean(values, prior=3.0):
    known = values[np.isfinite(values)]
    return float(known.sum() / (len(known) + prior))


def _sequence(cards, ledger):
    values = np.zeros((len(cards), 22))
    transitioned = np.zeros(len(cards), bool)
    for i, (horse, day, surface, distance) in enumerate(
        zip(
            cards.horse_id,
            _ordinal(cards.race_date),
            cards.track_code,
            cards.distance,
            strict=True,
        )
    ):
        rows = ledger.get(horse)
        if rows is None:
            continue
        start, end = np.searchsorted(rows[:, 0], (day - WINDOW, day - LAG + 1))
        days, tracks, distances, quality, early = rows[start:end][-18:].T
        if not len(tracks):
            continue
        on = tracks == surface
        own = quality[on][-5:]
        elsewhere = quality[~on][-5:]
        n_dest = int(on.sum())
        probe = on & (np.abs(distances - distance) <= 350)
        early_use = early[probe] if np.isfinite(early[probe]).sum() >= 2 else early[on]
        early_tail = early_use[-5:]
        early_seen = np.isfinite(early_tail).any()
        values[i, :6] = (
            _mean(own),
            _mean(elsewhere),
            _mean(quality[-5:]),
            np.log1p(n_dest) / 3,
            _mean(early_tail),
            float(early_seen),
        )

        off = np.flatnonzero(~on)
        if not len(off):
            continue
        last_off = off[-1]
        after = len(on) - last_off - 1
        if after > 1 or day - days[last_off] > 365:
            continue
        transitioned[i] = True
        previous_track = tracks[last_off]
        source_mean = _mean(quality[tracks == previous_track][-5:])
        phase = 0 if n_dest == 0 else 1 if after == 1 else 2
        values[i, 6 + phase] = 1
        values[i, 9 + int(previous_track) - 1] = source_mean
        values[i, 12 + phase] = source_mean - _mean(own)
        values[i, 15] = np.exp(-(day - days[last_off]) / 100) * source_mean
        values[i, 16] = source_mean * np.clip(
            (distance - distances[last_off]) / 700, -1.5, 1.5
        )
        if after == 1:
            values[i, 17] = _mean(quality[-1:], 1) - source_mean

        # Prior returns from the same surface, compared with the horse's
        # established destination performance before each return.
        comparable = np.flatnonzero(on[1:] & (tracks[:-1] == previous_track)) + 1
        return_changes, second_changes = [], []
        for pos in comparable:
            old = quality[:pos][on[:pos]]
            if np.isfinite(quality[pos]) and np.isfinite(old).any():
                return_changes.append(quality[pos] - _mean(old[-5:]))
            if (
                pos + 1 < len(on)
                and on[pos + 1]
                and np.isfinite(quality[pos : pos + 2]).all()
            ):
                second_changes.append(quality[pos + 1] - quality[pos])
        values[i, 18:] = (
            _mean(np.asarray(return_changes)),
            _mean(np.asarray(second_changes)),
            np.log1p(len(return_changes)) / 3,
            source_mean,
        )
    return values, transitioned


def _center(panel, values):
    return (
        values
        - (np.add.reduceat(values, panel.starts, axis=0) / panel.sizes[:, None])[
            panel.races
        ]
    )


def _neighbors(panel, values):
    # Use program horse numbers. A scratched number remains vacant and does
    # not make the horses on either side artificial immediate neighbors.
    number = panel.rows.horse_number.to_numpy(int)
    c.require(number.min() >= 1 and number.max() <= 18, "SURFACE_SEQUENCE_HORSE_NUMBER")
    ratings = np.full((len(panel.sizes), 20), np.nan)
    early, known = values[:, 4], values[:, 5].astype(bool)
    ratings[panel.races[known], number[known]] = early[known]
    left, right = ratings[panel.races, number - 1], ratings[panel.races, number + 1]
    active = known & (np.isfinite(left) | np.isfinite(right))
    left = np.where(np.isfinite(left) & known, left, 0.0)
    right = np.where(np.isfinite(right) & known, right, 0.0)
    lanes = np.column_stack(
        (
            left,
            right,
            left - right,
            np.maximum(left, right),
            (left > early) * left,
            (right > early) * right,
            early * (left + right),
            early * (left - right),
            np.maximum(left - early, 0.0) * active,
            np.maximum(right - early, 0.0) * active,
        )
    )
    own = _center(panel, values[:, 4:6])
    return own, _center(panel, lanes), active


def _period(panel, cards, data, extra, track):
    pd.testing.assert_frame_equal(cards[KEYS], panel.rows[KEYS], check_dtype=False)
    c.require(
        cards.track_code.eq(track).all() and cards.distance.gt(0).all(),
        "SURFACE_SEQUENCE_CARD",
    )
    values, switches = data
    generic = _center(panel, values[:, :4])
    direction = _center(panel, values[:, 6:15])
    persistence = _center(panel, values[:, 15:18])
    returns = _center(panel, values[:, 18:22])
    design = dict(
        zip(
            BASIC,
            (
                generic,
                np.column_stack((generic, direction)),
                np.column_stack((generic, persistence)),
                np.column_stack((generic, returns)),
                np.column_stack((generic, direction, persistence, returns)),
            ),
            strict=True,
        )
    )
    flags = {"transition": np.logical_or.reduceat(switches, panel.starts)}
    if track != TRACKS["obstacle"]:
        own, lanes, supported = _neighbors(panel, values)
        design.update(
            dict(
                zip(
                    LOCAL,
                    (
                        own,
                        np.column_stack((own, lanes)),
                        np.column_stack((design["all_transition"], own, lanes)),
                    ),
                    strict=True,
                )
            )
        )
        flags["neighbors"] = np.logical_or.reduceat(supported, panel.starts)
    if extra is not None:
        flags["morning_original"] = ~extra
        flags["morning_additional"] = extra
    return Period(panel, design, flags)


def _source_inputs(pins, route, panels):
    ref = hurdle.reference
    hurdle_release, evaluation, _, _, dataset, _, _ = ref._release(pins)
    c.require(
        hurdle_release["release_sha"] == route["release_sha"],
        "SURFACE_SEQUENCE_HURDLE_BASE",
    )
    history_path = hurdle.v1._manifest_file(hurdle.ref.DATA, dataset, "history.parquet")
    pins[str(history_path)] = c.file_sha(history_path)
    history = pd.read_parquet(history_path, columns=list(HISTORY))
    form_path = baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    c.require(
        c.file_sha(form_path) == pins[str(form_path)], "SURFACE_SEQUENCE_FORM_PIN"
    )
    form = pd.read_parquet(form_path, columns=[*KEYS, *CORNERS])
    candidate_horses = set().union(
        *(q.rows.horse_id for by_year in panels.values() for q in by_year.values())
    )
    archive = _ledger(history, form, candidate_horses)
    card_path = p.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(card_path) == pins[str(card_path)], "SURFACE_SEQUENCE_CARD_PIN"
    )
    historical_cards = pd.read_parquet(card_path, columns=[*KEYS, *CARD])
    obstacle_cards = {}
    for period, filename in (
        ("archive", "features.parquet"),
        ("morning", "morning-features.parquet"),
    ):
        path = hurdle.v1._manifest_file(hurdle.ref.DATA, dataset, filename)
        pins[str(path)] = c.file_sha(path)
        obstacle_cards[period] = pd.read_parquet(
            path, columns=[*KEYS, "distance"]
        ).assign(track_code=3)
    return (
        history,
        form,
        archive,
        historical_cards,
        obstacle_cards,
        evaluation["saved_morning_cutoffs"],
    )


def _recent(history, form, cards, meta, track):
    stamp = str(cards.race_date.iloc[0])
    day, cutoff = date.fromisoformat(stamp), datetime.fromisoformat(meta["cutoff"])
    members = (
        hurdle.v1.inputs._recent_members(
            baseline.ROOT, day - timedelta(days=LAG), cutoff
        )
        if track == TRACKS["obstacle"]
        else publisher._recent(day - timedelta(days=LAG), cutoff)
    )
    expected = meta.get("formal_sed", meta.get("recent_formal_sed"))
    c.require(
        [publisher.morning.reference(member) for member in members] == expected,
        "SURFACE_SEQUENCE_SAVED_ORIGINALS",
    )
    horses = pd.Index(cards.horse_id.unique())
    prior = [history.loc[history.horse_id.isin(horses)]]
    earlier_corners = [form.loc[form.horse_id.isin(horses)]]
    for member in members:
        c.require(
            member.day <= day - timedelta(days=LAG), "SURFACE_SEQUENCE_HISTORY_CUTOFF"
        )
        prior.append(
            hurdle.v1.inputs._history_frame(hurdle.v1.inputs.sed_history(member))[
                list(HISTORY)
            ]
        )
        if track != TRACKS["obstacle"]:
            earlier_corners.append(
                publisher._result_fields(member)[0][[*KEYS, *CORNERS]]
            )
    return _ledger(
        pd.concat(prior, ignore_index=True),
        pd.concat(earlier_corners, ignore_index=True),
        horses,
    )


def _panels(pins):
    flat, hurdle_route, panels = baseline._baselines(pins)
    history, form, archive, historical_cards, obstacle_cards, obstacle_cutoffs = (
        _source_inputs(pins, hurdle_route, panels)
    )
    result = {}
    for surface, track in TRACKS.items():
        split_data = {}
        for tag in ("2024", "2025", "2026"):
            panel = panels[surface][tag]
            if surface == "obstacle":
                cards = panel.rows[KEYS].merge(
                    obstacle_cards["archive"],
                    how="left",
                    on=KEYS,
                    validate="one_to_one",
                )
            else:
                cards = panel.rows[KEYS].merge(
                    historical_cards, how="left", on=KEYS, validate="one_to_one"
                )
            split_data[tag] = _period(
                panel, cards, _sequence(cards, archive), None, track
            )
        if surface == "obstacle":
            panel = panels[surface]["morning"]
            cards = panel.rows[KEYS].merge(
                obstacle_cards["morning"], how="left", on=KEYS, validate="one_to_one"
            )
            extra, cutoffs = None, obstacle_cutoffs
        else:
            panel, cards, extra, cutoffs = morning.load(surface, pins)
        values, changes = [], []
        for stamp, items in cards.groupby("race_date", sort=False):
            local = _recent(history, form, items, cutoffs[stamp], track)
            x, changed = _sequence(items, local)
            shocked = items.assign(win_odds=1.01, place_odds=998.0)
            other_x, other_changed = _sequence(shocked, local)
            np.testing.assert_array_equal(x, other_x)
            np.testing.assert_array_equal(changed, other_changed)
            values.append(x)
            changes.append(changed)
        split_data["morning"] = _period(
            panel, cards, (np.vstack(values), np.concatenate(changes)), extra, track
        )
        result[surface] = split_data
    return flat, hurdle_route, result


def _menu(surface):
    families = BASIC if surface == "obstacle" else (*BASIC, *LOCAL)
    return {
        c.digest(rule): rule
        for rule in (
            {"family": family, "penalty": penalty, "share": share, "scope": scope}
            for family, penalty, share, scope in product(
                families,
                (0.03, 0.12, 0.45),
                (0.15, 0.35, 0.65),
                ("all", "supported"),
            )
        )
    }


def _predict(data, rules, model):
    cache = {}
    panel = data.panel
    for key, recipe in rules.items():
        family, penalty, share, scope = (
            recipe[k] for k in ("family", "penalty", "share", "scope")
        )
        ref = (family, penalty)
        if ref not in cache:
            cache[ref] = panel._balanced(data.design[family] @ model[ref]) - panel.p
        mask = (
            data.flags.get("neighbors" if family in LOCAL else "transition")
            if scope == "supported"
            else np.ones(len(panel.sizes), bool)
        )
        values = panel.p + mask[panel.races, None] * share * cache[ref]
        panel.check(values)
        np.testing.assert_array_equal(
            values[~mask[panel.races]], panel.p[~mask[panel.races]]
        )
        yield key, values


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    flat, hurdle_route, panels = _panels(pins)
    path = (
        p.ROOT / "stable-morning-matched-diagnostics-20261202-v2/matched-fields.parquet"
    )
    same_kind, _ = pace._matched_fields(path, pins)
    c.require(
        same_kind["flat_release_sha"] == flat["release_sha"], "SURFACE_SEQUENCE_MATCHES"
    )
    scope_matches = pd.read_parquet(
        path, columns=["surface", "stage", "historical_date", "historical_race_id"]
    )
    scope_matches = scope_matches.loc[scope_matches.stage.eq("input_coverage")]
    menus = {surface: _menu(surface) for surface in TRACKS}
    registration = c.seal(
        {
            "same_day_odds_used": False,
            "flat_release_sha": flat["release_sha"],
            "v4_release_sha": hurdle_route["release_sha"],
            "source_sha": pins,
            "settings": menus,
            "fit_dates": "2024 H1",
            "selection_dates": "2024 H2",
            "history_lag_days": LAG,
            "active_roster_and_labels_fixed": True,
            "notes": "Historical archives have conservative official-history lag, not historical card-ingestion receipts. Morning uses signed source members. Scenarios use fixed original program horse numbers.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for surface, periods in panels.items():
        book = menus[surface]
        dev = periods["2024"]
        early = dev.panel.days < CUT
        train = scores._subset(dev.panel, early)
        model = {
            (family, penalty): fit._fit(train, design[early[dev.panel.races]], penalty)
            for (family, design), penalty in product(
                dev.design.items(), sorted({v["penalty"] for v in book.values()})
            )
        }
        validation = {
            key: scores._score(dev.panel, values, ~early)
            for key, values in _predict(dev, book, model)
        }
        frozen = {}
        for family in dev.design:
            key = min(
                (k for k, v in book.items() if v["family"] == family),
                key=lambda k: (validation[k]["worst_relative"], k),
            )
            frozen[key] = book[key]
        select = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "chosen": frozen,
                "development": validation,
                "coefficients": {
                    f"{family}:{penalty}": values.tolist()
                    for (family, penalty), values in model.items()
                },
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", select)
        out, vectors = {}, []
        for tag in ("2025", "2026", "morning"):
            data = periods[tag]
            panel = data.panel
            masks = {tag: np.ones(len(panel.sizes), bool), **data.flags}
            if tag != "morning":
                eligible = scope_matches.loc[
                    scope_matches.surface.eq(surface)
                    & scope_matches.historical_date.str.startswith(tag)
                ]
                include = (
                    panel.rows.race_id.iloc[panel.starts]
                    .isin(eligible.historical_race_id)
                    .to_numpy(bool)
                )
                if include.any():
                    masks[f"{tag}_matched"] = include
            for key, values in _predict(data, frozen, model):
                for scope, mask in masks.items():
                    label = (
                        f"{tag}_{scope}"
                        if scope in ("transition", "neighbors")
                        else scope
                    )
                    out.setdefault(label, {})[key] = scores._score(
                        panel, values, mask, detail=True
                    )
                if tag == "morning":
                    vector = panel.rows[KEYS].assign(candidate=key)
                    for label, q in (("incumbent", panel.p), ("candidate", values)):
                        for i, head in enumerate(HEADS):
                            vector[f"{label}_{head}"] = q[:, i]
                    vectors.append(vector)
        paths = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
        )
        required = [x for x in out if not x.endswith(("_transition", "_neighbors"))]
        main = ("2025", "2026", "morning")

        def passes(cohorts):
            return [
                key
                for key in frozen
                if all(max(out[part][key]["delta"].values()) < 0 for part in cohorts)
            ]

        results[surface] = {
            "screened": len(book),
            "frozen": frozen,
            "selection_sha": select["selection_sha"],
            "holdouts": out,
            "passing_main_groups": passes(main),
            "passing_all_groups": passes(required),
            "morning_vectors_sha": c.file_sha(paths),
        }
        print(
            surface,
            len(book),
            "main",
            len(results[surface]["passing_main_groups"]),
            "all",
            len(results[surface]["passing_all_groups"]),
            flush=True,
        )
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "flat_release_sha": flat["release_sha"],
            "v4_release_sha": hurdle_route["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "morning_synthetic_quotes_invariant": True,
            "production_changed": False,
            "results": results,
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
