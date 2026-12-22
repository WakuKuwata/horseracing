"""Compare within-run changes of position against matched marginal form inputs."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_pace_scenarios as replay
from . import stable_v12_v4_joint_scores as scoring

p, c, base, publisher, morning = (
    replay.p,
    replay.common,
    replay.baseline,
    replay.publisher,
    replay.morning,
)
KEYS, HEADS, METRICS, LAG = p.KEYS, p.HEADS, p.METRICS, replay.LAG
ARCHIVE = base.serving.artifact_root(base.ROOT) / "release/form.parquet"
MATCHES = (
    p.ROOT / "stable-morning-matched-diagnostics-20261202-v2/matched-fields.parquet"
)
FIRST = "2019-01-01"
SPLIT = "2024-07-01"
LOOKBACK = 730
PENALTIES = (0.035, 0.12, 0.45)
SHARES = (0.20, 0.45, 0.75)
FAMILIES = ("marginal", "recovery", "persistence", "joint", "route_contrast")
SCOPES = ("all", "pair_supported")
RANK_COLS = ("corner_2", "corner_3", "corner_4", "finish_order")
FORM_COLS = (*KEYS, "track_code", "distance", "abnormal_code", *RANK_COLS)
MORNING_FREEZE = "2026-11-30"


def _date_number(values):
    return pd.to_datetime(values).to_numpy("datetime64[D]").astype(np.int64)


def _facts(raw):
    form = raw.loc[raw.track_code.eq(2)].copy()
    c.require(not form.duplicated(KEYS).any(), "DIRT_CONTINUATION_SED_DUPLICATES")
    c.require(
        form.groupby(KEYS[:2], sort=False).distance.nunique().le(1).all(),
        "DIRT_CONTINUATION_SED_DISTANCE_CONFLICT",
    )
    # Put each position on the same fraction-of-field scale. 0 means no
    # reported checkpoint, not the lead. Stops, disqualifications and
    # restarts do not supply comparable completed trajectories.
    races = form.groupby(KEYS[:2], sort=False)
    count = races.horse_number.transform("size").to_numpy(float)
    idx = form[list(RANK_COLS)].to_numpy(float, na_value=np.nan, copy=True)
    known = (idx >= 1) & (idx <= count[:, None])
    valid_finish = form.abnormal_code.fillna(0).isin((0, 5)).to_numpy(bool)
    idx[~known | ~(valid_finish & (count >= 5))[:, None]] = np.nan
    gain = (idx[:, :-1] - idx[:, 1:]) / np.maximum(count[:, None] - 1, 1)
    setup = form[[*KEYS, "distance"]].assign(
        ordinal=_date_number(form.race_date),
        approach=gain[:, 0],
        turn=gain[:, 1],
        stretch=gain[:, 2],
    )
    return setup.sort_values(["horse_id", "ordinal", "race_id"], kind="stable")


def _pair(values, weight):
    usable = np.isfinite(values).all(axis=1)
    take = values[usable]
    w = weight[usable]
    if not len(take):
        return np.zeros(10, dtype=float), 0
    earlier, later = take.T
    decline, advance = np.maximum(-earlier, 0.0), np.maximum(earlier, 0.0)
    total = w.sum()
    shrink = total / (total + 3.0)
    w = w / total

    def avg(value):
        return np.dot(w, value)

    # The controls keep exactly the trajectories and weights used for the
    # interactions. The two covariance terms isolate how paired moves co-vary.
    centers = (
        avg(earlier),
        avg(later),
        avg(abs(earlier)),
        avg(abs(later)),
        avg(later > 0),
        avg(decline > 0),
    )
    recovery = avg(decline * later) - avg(decline) * avg(later)
    persistence = avg(advance * later) - avg(advance) * avg(later)
    sustained_gain = avg(advance * np.maximum(later, 0.0)) - avg(advance) * avg(
        np.maximum(later, 0.0)
    )
    return np.array(
        [
            np.log1p(total) / 3.0,
            *(shrink * value for value in centers),
            4.0 * shrink * recovery,
            4.0 * shrink * persistence,
            4.0 * shrink * sustained_gain,
        ]
    ), len(take)


def _design(panel, cards, facts):
    pd.testing.assert_frame_equal(panel.rows[KEYS], cards[KEYS], check_dtype=False)
    c.require(cards.track_code.eq(2).all(), "DIRT_CONTINUATION_CARD_SURFACE")
    distances = cards.distance.to_numpy(float)
    c.require(np.isfinite(distances).all(), "DIRT_CONTINUATION_CARD_DISTANCE")
    order = facts.groupby("horse_id", sort=False).indices
    history = facts[["ordinal", "distance", "approach", "turn", "stretch"]].to_numpy(
        float
    )
    target_dates = _date_number(cards.race_date)
    context = np.zeros((len(cards), 2, 2, 10))
    support = np.zeros((len(cards), 2), int)
    for i, (horse, day, trip) in enumerate(
        zip(cards.horse_id, target_dates, distances, strict=True)
    ):
        indices = order.get(horse)
        if indices is None:
            continue
        start, past = np.searchsorted(
            history[indices, 0], [day - LOOKBACK, day - LAG + 1]
        )
        prior = history[indices[start:past]]
        if not len(prior):
            continue
        c.require(
            np.all(prior[:, 0] <= day - LAG), "DIRT_CONTINUATION_UNAVAILABLE_RESULT"
        )
        regular = np.exp2((prior[:, 0] - day) / 220.0)
        local = regular * np.exp(-abs(prior[:, 1] - trip) / 400.0)
        for pair in (0, 1):
            for scenario, weight in enumerate((regular, local)):
                result, count = _pair(prior[:, 2 + pair : 4 + pair], weight)
                context[i, scenario, pair] = result
                support[i, pair] = count

    def centered(x):
        return (
            x
            - (np.add.reduceat(x, panel.starts, axis=0) / panel.sizes[:, None])[
                panel.races
            ]
        )

    regular, comparable = context[:, 0], context[:, 1]
    controls = centered(context[:, :, :, :7].reshape(len(cards), -1))
    recovery = centered(regular[:, :, 7])
    persistence = centered(regular[:, :, 8:].reshape(len(cards), -1))
    contrast = centered(
        (comparable[:, :, 7:] - regular[:, :, 7:]).reshape(len(cards), -1)
    )
    design = {
        "marginal": controls,
        "recovery": np.column_stack([controls, recovery]),
        "persistence": np.column_stack([controls, persistence]),
        "joint": np.column_stack([controls, recovery, persistence]),
        "route_contrast": np.column_stack([controls, recovery, persistence, contrast]),
    }
    level = support[:, 1] >= 2
    share = np.add.reduceat(level, panel.starts) / panel.sizes
    scopes = {"all": np.ones(len(share), bool), "pair_supported": share >= 0.50}
    return design, scopes, support


def _past_archive(pins):
    c.require(c.file_sha(ARCHIVE) == pins[str(ARCHIVE)], "DIRT_CONTINUATION_FORM")
    past = pd.read_parquet(
        ARCHIVE,
        columns=list(FORM_COLS),
        filters=[("track_code", "==", 2), ("race_date", ">=", FIRST)],
    )
    return _facts(past)


def _prepare(pins):
    flat, _, bases = base._baselines(pins)
    ordinary = bases["dirt"]
    facts = _past_archive(pins)
    archive_path = p.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(archive_path) == pins[str(archive_path)], "DIRT_CONTINUATION_CARDS"
    )
    archive_card = pd.read_parquet(
        archive_path, columns=[*KEYS, "track_code", "distance"]
    )
    data = {}
    for span in ("2024", "2025", "2026"):
        panel = ordinary[span]
        card = panel.rows[KEYS].merge(
            archive_card, on=KEYS, how="left", validate="one_to_one"
        )
        data[span] = _design(panel, card, facts)
    panel, card, added, receipts = morning.load("dirt", pins)
    sets, gates, coverage = [], [], []
    for stamp, card_day in card.groupby("race_date", sort=False):
        card_day = card_day.reset_index(drop=True)
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
        result_end = day - timedelta(days=LAG)
        extras = publisher._recent(result_end, cutoff)
        c.require(
            [publisher.morning.reference(member) for member in extras]
            == receipts[stamp]["formal_sed"],
            "DIRT_CONTINUATION_MORNING_RECEIPTS",
        )
        c.require(
            all(
                member.day <= result_end
                and publisher.morning.available(member) <= cutoff
                for member in extras
            ),
            "DIRT_CONTINUATION_MORNING_DATE",
        )
        sources = [_facts(replay._formal(member)) for member in extras]
        local = pd.concat([facts, *sources], ignore_index=True)
        c.require(
            not local.duplicated(KEYS).any(), "DIRT_CONTINUATION_DUPLICATE_EXTRAS"
        )
        local = local.loc[local.horse_id.isin(card_day.horse_id)].sort_values(
            ["horse_id", "ordinal", "race_id"], kind="stable"
        )
        part = scoring._subset(panel, panel.days == stamp)
        features, scopes, count = _design(part, card_day, local)
        shocked, shocked_scopes, shocked_count = _design(
            part,
            card_day.assign(win_odds=1.01, place_low=188.0, place_high=199.0),
            local,
        )
        for family, value in features.items():
            np.testing.assert_array_equal(value, shocked[family])
        for scope, value in scopes.items():
            np.testing.assert_array_equal(value, shocked_scopes[scope])
        np.testing.assert_array_equal(count, shocked_count)
        sets.append(features)
        gates.append(scopes)
        coverage.append(count)
    data["morning"] = (
        {key: np.concatenate([group[key] for group in sets]) for key in FAMILIES},
        {key: np.concatenate([group[key] for group in gates]) for key in SCOPES},
        np.concatenate(coverage),
    )
    return flat, ordinary | {"morning": panel}, data, added, receipts


def _forecast(panel, features, scopes, rules, fitted):
    cache = {}
    for key, rule in rules.items():
        family, penalty = rule["family"], rule["penalty"]
        group = family, penalty
        if group not in cache:
            cache[group] = panel._balanced(features[family] @ fitted[group]) - panel.p
        gate = scopes[rule["scope"]]
        result = np.where(
            gate[panel.races, None], panel.p + rule["share"] * cache[group], panel.p
        )
        panel.check(result)
        yield key, result


def _holdout_dates(panel, matching, span, extra):
    masks = {span: np.ones(len(panel.sizes), bool)}
    if span == "morning":
        return masks | {"morning_original": ~extra, "morning_additional": extra}
    keys = matching["dirt", span]
    selected = panel.rows.race_id.iloc[panel.starts].isin(keys).to_numpy(bool)
    c.require(selected.sum() == len(keys), "DIRT_CONTINUATION_MATCHED_PARITY")
    return masks | {f"{span}_matched": selected}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, replay.__file__, scoring.__file__)
    }
    active, panels, inputs, more, receipts = _prepare(pins)
    match_note, matching = replay._matched_fields(MATCHES, pins)
    c.require(
        match_note["flat_release_sha"] == active["release_sha"],
        "DIRT_CONTINUATION_MATCHED_ROUTE",
    )
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(family=family, scope=scope, penalty=penalty, share=share)
            for family, scope, penalty, share in product(
                FAMILIES, SCOPES, PENALTIES, SHARES
            )
        )
    }
    prereg = c.seal(
        {
            "flat_release_sha": active["release_sha"],
            "rules": rules,
            "source_sha": pins,
            "split": SPLIT,
            "history_min_lag": LAG,
            "history_lookback": LOOKBACK,
            "fit_selection": "2024 H1 fit, 2024 H2 minimax all three losses to freeze one rule per family",
            "hypothesis": "Order changes within a completed dirt race and their paired relationships offer information beyond matched marginal position statistics. No claim of measuring absolute acceleration.",
            "history_fields": [*FORM_COLS],
            "morning_original_sources": receipts,
            "saved_mornings_through": MORNING_FREEZE,
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", prereg)
    whole, (features, scopes, _) = panels["2024"], inputs["2024"]
    train = whole.days < SPLIT
    learn, dev = scoring._subset(whole, train), scoring._subset(whole, ~train)
    c.require(learn.days[-1] < dev.days[0], "DIRT_CONTINUATION_CHRONOLOGY")
    fitted = {
        (family, penalty): scoring._fit(
            learn, features[family][train[whole.races]], "runner_calibrated", penalty
        )
        for family, penalty in product(FAMILIES, PENALTIES)
    }
    board = {
        key: scoring._score(dev, option, np.ones(len(dev.sizes), bool))
        for key, option in _forecast(
            dev,
            {k: stats[~train[whole.races]] for k, stats in features.items()},
            {k: stat[~train] for k, stat in scopes.items()},
            rules,
            fitted,
        )
    }
    chosen = {
        min(
            (key for key, rule in rules.items() if rule["family"] == family),
            key=lambda key: (board[key]["worst_relative"], key),
        )
        for family in FAMILIES
    }
    frozen = {k: rules[k] for k in sorted(chosen)}
    locked = c.seal(
        {
            "registration_sha": prereg["registration_sha"],
            "development": board,
            "frozen": frozen,
            "coefficients": {
                f"{family}/{penalty}": value.tolist()
                for (family, penalty), value in fitted.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", locked)
    scores, direct, coverage = {}, {}, {}
    vector_path = None
    for span in ("2025", "2026", "morning"):
        panel = panels[span]
        design, scope, support = inputs[span]
        masks = _holdout_dates(panel, matching, span, more)
        controls = {key: dict(frozen[key], family="marginal") for key in frozen}
        predicted = dict(_forecast(panel, design, scope, frozen, fitted))
        ordinary = dict(_forecast(panel, design, scope, controls, fitted))
        for name, mask in masks.items():
            rows = mask[panel.races]
            coverage[name] = {
                "races": int(mask.sum()),
                "runners": int(rows.sum()),
                "supported_fields": int((scope["pair_supported"] & mask).sum()),
                "runners_with_two_turn_pairs": int((support[rows, 0] >= 2).sum()),
                "runners_with_two_stretch_pairs": int((support[rows, 1] >= 2).sum()),
            }
            scores[name], direct[name] = {}, {}
            for key, candidate in predicted.items():
                row = scoring._score(panel, candidate, mask, detail=True)
                changed = np.max(np.abs(candidate - panel.p), axis=1) > 1e-12
                row["changed_fields"] = int(
                    (np.logical_or.reduceat(changed, panel.starts) & mask).sum()
                )
                scores[name][key] = row
                control = base._panel(panel.rows, ordinary[key])
                direct[name][key] = scoring._score(
                    control, candidate, mask, detail=True
                )
        if span == "morning":
            saved = panel.rows[[*KEYS, *p.forecast.LABELS]].assign(
                additional=more[panel.races],
                pair_supported=scope["pair_supported"][panel.races],
            )
            for key, forecast in [
                ("base", panel.p),
                *predicted.items(),
                *((f"control_{name}", v) for name, v in ordinary.items()),
            ]:
                for head, value in zip(HEADS, forecast.T, strict=True):
                    saved[f"{key}_{head}"] = value
            vector_path = store.write_parquet("morning-vectors.parquet", saved)
    eligible = [
        key
        for key, rule in frozen.items()
        if rule["family"] != "marginal"
        and all(
            max(board[key]["delta"].values()) < 0
            for board in (*scores.values(), *direct.values())
        )
    ]
    result = c.seal(
        {
            "registration_sha": prereg["registration_sha"],
            "selection_sha": locked["selection_sha"],
            "flat_release_sha": active["release_sha"],
            "same_day_odds_used": False,
            "same_day_quote_mutation_invariant": True,
            "count_screened": len(rules),
            "frozen": frozen,
            "source_sha": pins,
            "vs_v12": scores,
            "vs_equal_settings_marginal": direct,
            "coverage": coverage,
            "all_primary_all_cohorts_both_controls": eligible,
            "morning_vectors_sha": c.file_sha(vector_path),
            "production_changed": False,
            "limitations": "The archived year inputs are retrospective, and saved morning data reuse prior evaluation dates.",
        },
        "report_sha",
    )
    return store.write_json("report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
