"""Test causal JRDB field-level running-style interactions against the v15 release."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v14_form_distributions as form_study
from . import stable_v15_research_baseline as baseline

prior, scores, publisher = form_study.prior, form_study.scores, form_study.publisher
p, common = form_study.p, form_study.c
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
METRICS = tuple(prior.METRICS)
ROOT = prior.ROOT
RELEASE_ROOT = form_study.RELEASE_ROOT
CARD = ("track_code", "distance", "frame")
RAW = (
    "track_code",
    "distance",
    "finish_order",
    "abnormal_code",
    "corner_1",
    "corner_2",
    "corner_3",
    "corner_4",
    "first_3f",
    "last_3f",
)
FAMILIES = (
    "self_style_control",
    "early_speed_neighbors",
    "pressured_front_group",
    "draw_neighbor_pressure",
    "inside_outer_early_pressure",
    "closing_group_overlap",
    "late_speed_dominance",
    "patient_finishing",
    "tactical_flexibility",
    "joint_graph",
)
LAG, LOOKBACK, STARTS = 7, 420, 10
HALF_LIFE = 135
PENALTIES, SHARES = (0.03, 0.15), (0.2, 0.5, 0.8)
GATES = ("min_two_observed", "broad_support")
PERIODS = ("2023", "2024", "2025", "2026", "morning")


def _facts(raw):
    common.require(not raw.duplicated(KEYS).any(), "STYLE_DUPLICATE_HISTORICAL_KEYS")
    size = raw.groupby("race_id", sort=False).horse_number.transform("size")
    n = (size - 1).clip(lower=1)
    valid = raw.finish_order.between(1, size) & ~raw.abnormal_code.isin((3, 4))
    early = raw.corner_1.fillna(raw.corner_2).fillna(raw.corner_3)
    first_position = ((size - early) / n).where(early.between(1, size) & valid)
    last_position = ((size - raw.corner_4) / n).where(
        raw.corner_4.between(1, size) & valid
    )
    finish = ((size - raw.finish_order) / n).where(valid)
    first_clock = raw.first_3f.where(raw.first_3f.between(27, 50) & valid)
    last_clock = raw.last_3f.where(raw.last_3f.between(27, 50) & valid)

    def speed(clock):
        return (
            clock.groupby(raw.race_id, sort=False).transform("median") - clock
        ).clip(-3, 3) / 3

    return raw[[*KEYS, "track_code", "distance"]].assign(
        early=first_position,
        front=(first_position >= 0.72).where(first_position.notna()),
        first=speed(first_clock),
        late=speed(last_clock),
        middle=(last_position - first_position),
        close=(finish - last_position),
        change=(finish - first_position),
    )


def _day(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _traits(cards, facts):
    ids = pd.concat([facts.horse_id, cards.horse_id], ignore_index=True)
    codes, _ = pd.factorize(ids, sort=True)
    older, target = np.split(codes, [len(facts)])
    historical_day, query_day = _day(facts.race_date), _day(cards.race_date)
    common.require(
        (codes >= 0).all() and (query_day < 1_000_000).all(), "STYLE_DATE_INDEX"
    )
    key = older * 1_000_000 + historical_day
    sort = np.argsort(key, kind="stable")
    end = np.searchsorted(key[sort], target * 1_000_000 + query_day - LAG, side="right")
    offset = end[:, None] - np.arange(1, STARTS + 1)
    indices = sort[np.maximum(offset, 0)]
    ages = query_day[:, None] - historical_day[indices]
    actual = (offset >= 0) & (older[indices] == target[:, None]) & (ages <= LOOKBACK)
    common.require(np.all(ages[actual] >= LAG), "STYLE_FUTURE_HISTORY")
    actual &= (
        facts.track_code.to_numpy()[indices] == cards.track_code.to_numpy()[:, None]
    )
    difference = abs(
        facts.distance.to_numpy(float)[indices]
        - cards.distance.to_numpy(float)[:, None]
    )
    weights = np.where(
        actual,
        np.exp2(-ages.clip(0, LOOKBACK) / HALF_LIFE) * np.exp(-difference / 600),
        0.0,
    )
    names = ("early", "front", "first", "late", "middle", "close", "change")
    terms = facts[list(names)].to_numpy(float)[indices]
    known = actual[:, :, None] & np.isfinite(terms)
    center = np.array([0.5, 0.30, 0, 0, 0, 0, 0])
    residual = np.where(known, terms - center, 0.0)
    support = (weights[:, :, None] * known).sum(axis=1)
    means = np.sum(weights[:, :, None] * residual, axis=1) / (1.0 + support)
    secondary = np.sum(
        weights
        * known[:, :, 0]
        * (np.where(known[:, :, 0], terms[:, :, 0], 0.5) - 0.5) ** 2,
        axis=1,
    )
    mobility = secondary / (1.0 + support[:, 0]) - means[:, 0] ** 2
    both = (known[:, :, 0] & known[:, :, 2]).sum(axis=1)
    return np.column_stack(
        [means, np.maximum(mobility, 0), support[:, 0] / (1 + support[:, 0])]
    ), both


def _design(panel, cards, history):
    traits, support = _traits(cards, history)
    out = {}
    draw = cards.frame.to_numpy(float, na_value=np.nan)
    number = cards.horse_number.to_numpy(float)
    for count, rows in panel.rows_by_size.items():
        early, front, first, late, middle, close, change, switch, observed = traits[
            rows
        ].transpose(2, 0, 1)
        gate = draw[rows]
        stall = (number[rows] - 1) / max(1, count - 1)
        seat = np.where(np.isfinite(gate), (gate - 4.5) / 4.0, 0.0)
        diagonal = np.eye(count, dtype=bool)[None, :, :]
        valid = (observed[:, :, None] > 0) & (observed[:, None, :] > 0) & ~diagonal

        def mean_pair(x):
            return np.where(valid, x, 0).sum(axis=2) / max(1, count - 1)

        own_a = early[:, :, None]
        opp_a = early[:, None, :]
        opp_front = np.clip(front[:, None, :] + 0.30, 0.0, 1.0)
        close_early = np.exp(-5 * abs(first[:, :, None] - first[:, None, :]))
        efront = np.clip(front + 0.30, 0.0, 1.0)
        late_gap = late[:, :, None] - late[:, None, :]
        first_gap = first[:, :, None] - first[:, None, :]
        late_overlap = np.exp(-4 * abs(late_gap))
        near_gate = np.exp(-5 * abs(stall[:, :, None] - stall[:, None, :]))
        inner_gate = (stall[:, None, :] < stall[:, :, None]).astype(float)
        support_scale = 0.5 + 0.5 * observed
        speed_press = mean_pair(opp_front * close_early)
        front_press = mean_pair(opp_front * (opp_a >= (own_a - 0.05)))
        close_press = mean_pair((1 - opp_front) * late_overlap)
        early_graph = np.stack(
            (
                efront * speed_press,
                early * front_press,
                efront * mean_pair(opp_front * np.tanh(first_gap * 3)),
            ),
            axis=2,
        )
        lead = np.stack(
            (
                efront * front_press * (-close).clip(0),
                efront * speed_press * middle,
                late * front_press,
            ),
            axis=2,
        )
        draw_graph = np.stack(
            (
                efront * mean_pair(opp_front * close_early * near_gate),
                efront * mean_pair(opp_front * ((opp_a - own_a).clip(0)) * near_gate),
                (1 - efront) * mean_pair((1 - opp_front) * late_overlap * near_gate),
            ),
            axis=2,
        )
        inside_graph = np.stack(
            (
                efront * mean_pair(opp_front * close_early * inner_gate),
                efront * mean_pair(opp_front * close_early * (1 - inner_gate)),
                seat * efront * mean_pair(opp_front * close_early * near_gate),
            ),
            axis=2,
        )
        late_graph = np.stack(
            (
                (1 - efront) * close_press,
                close * close_press,
                middle * close_press,
            ),
            axis=2,
        )
        late_dom = np.stack(
            (
                (1 - efront) * mean_pair((1 - opp_front) * np.tanh(late_gap * 3)),
                mean_pair((1 - opp_front) * np.tanh(late_gap * 3) * (opp_a >= own_a)),
                close * mean_pair((1 - opp_front) * np.tanh(late_gap * 3)),
            ),
            axis=2,
        )
        patient = np.stack(
            (
                change * (1 - efront) * front_press,
                late * (1 - efront) * speed_press,
                close * np.square(1 - efront) * speed_press,
            ),
            axis=2,
        )
        flexible = np.stack(
            (
                switch * front_press,
                switch * close_press,
                middle * front_press * (1 - efront),
                switch * (front_press - close_press),
            ),
            axis=2,
        )
        plain = traits[rows][..., :8]
        all_graph = np.concatenate(
            (early_graph, draw_graph, late_dom, flexible), axis=2
        )
        groups = (
            plain,
            early_graph,
            lead,
            draw_graph,
            inside_graph,
            late_graph,
            late_dom,
            patient,
            flexible,
            all_graph,
        )
        for name, raw in zip(FAMILIES, groups, strict=True):
            if name not in out:
                out[name] = np.empty((len(panel.p), raw.shape[2]))
            out[name][rows] = (
                raw * np.where(observed > 0, support_scale, 0.0)[..., None]
            )
    return out, support


def _sources(pins):
    history = p.forecast.dirt.t.HISTORY
    source_report = form_study._document(prior.TURF / "report.json", "report_sha", pins)
    cards = form_study._read(
        history,
        source_report["source_sha"][str(history)],
        pins,
        columns=[*KEYS, *CARD],
        filters=[("race_date", ">=", "2022-01-01")],
    )
    path = RELEASE_ROOT / "release/form.parquet"
    archive = form_study._document(path.with_name("manifest.json"), "release_sha", pins)
    form = form_study._read(
        path,
        archive["files"][path.name],
        pins,
        columns=[*KEYS, *RAW],
        filters=[("race_date", ">=", "2020-08-01")],
    )
    dataset = p.forecast.c.MORNING
    receipt = form_study._document(
        RELEASE_ROOT
        / "deployment/turf-connection-20261202-v1/flat-publisher-preflight.json",
        "preflight_sha",
        pins,
    )
    pins[str(dataset)] = common.file_sha(dataset)
    common.require(
        pins[str(dataset)] == receipt["source_sha"][str(dataset)],
        "STYLE_MORNING_MANIFEST",
    )
    manifest = publisher.rank._manifest(dataset, "jrdb-morning-dataset-v1")
    return cards, form, archive, manifest


def _align(panel, cards):
    return panel.rows[KEYS].merge(
        cards[[*KEYS, *CARD]], on=KEYS, how="left", validate="one_to_one"
    )


def _morning(surface, panel, form, archive, manifest):
    stamps = sorted(panel.rows.race_date.unique())
    original = form_study._morning_raw(manifest, stamps)
    parts, source = [], {}
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        common.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "STYLE_AM_ARCHIVE_CLOCK",
        )
        end = day - timedelta(days=LAG)
        actual = publisher.morning.build_features(day, original[stamp], cutoff)
        formal = publisher._recent(end, cutoff)
        added = [publisher._result_fields(m)[0][[*KEYS, *RAW]] for m in formal]
        original_form = pd.concat(
            [form.loc[form.race_date.le(end.isoformat())], *added], ignore_index=True
        )
        facts = _facts(
            original_form.loc[original_form.track_code.eq(form_study.SURFACES[surface])]
        )
        mask = panel.days == stamp
        day_panel = scores._subset(panel, mask)
        cards = _align(day_panel, actual)
        common.require(
            cards.track_code.eq(form_study.SURFACES[surface]).all()
            and cards.distance.gt(0).all(),
            "STYLE_AM_CARD",
        )
        values, counts = _design(day_panel, cards, facts)
        mutated, check = _design(
            day_panel,
            cards.assign(
                win_odds=120.4,
                place_odds=876.0,
                odds10_win=300.0,
                odds10_place=57.0,
                market_rank=18,
            ),
            facts,
        )
        for name in values:
            np.testing.assert_array_equal(values[name], mutated[name])
        np.testing.assert_array_equal(counts, check)
        parts.append((values, counts))
        source[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": [publisher.morning.reference(m) for m in formal],
        }
    return (
        {k: np.concatenate([x[0][k] for x in parts]) for k in FAMILIES},
        np.concatenate([x[1] for x in parts]),
        source,
    )


def _gates(panel, support):
    counts = np.add.reduceat((support >= 1).astype(int), panel.starts)
    skilled = np.add.reduceat((support >= 3).astype(int), panel.starts)
    return {
        "min_two_observed": counts >= 2,
        "broad_support": (skilled / panel.sizes >= 0.4) & (counts >= 2),
    }


def _rules():
    return {
        common.digest(r)[:16]: r
        for family, penalty, share, gate in product(FAMILIES, PENALTIES, SHARES, GATES)
        for r in (dict(family=family, penalty=penalty, share=share, gate=gate),)
    }


def _evaluate(history, morning, hist, saved, rules, surface, store):
    hist_x, hist_count = hist
    _, saved_count, _ = saved

    def subset(mask):
        return (
            scores._subset(history, mask),
            {k: v[mask[history.races]] for k, v in hist_x.items()},
            hist_count[mask[history.races]],
        )

    def train(panel, design):
        return {
            (key, penalty): scores._fit(
                panel, prior._center(panel, design[key]), "runner_calibrated", penalty
            )
            for key, penalty in product(FAMILIES, PENALTIES)
        }

    def record(panel, values, counts, fit, frozen=()):
        centered = {k: prior._center(panel, v) for k, v in values.items()}
        return form_study._record(
            panel, centered, _gates(panel, counts), rules, fit, capture=frozen
        )

    cut = "2022-07-01"
    learn, x, _ = subset(history.days < cut)
    fit = train(learn, x)
    dev, x, count = subset(
        np.char.startswith(history.days.astype(str), "2022") & (history.days >= cut)
    )
    preliminary, _, _ = record(dev, x, count, fit)
    frozen = sorted(
        min(
            (key for key, r in rules.items() if r["family"] == name),
            key=lambda key: (preliminary[key]["worst_relative"], key),
        )
        for name in FAMILIES
    )
    selected = common.seal(
        {
            "frozen_settings": frozen,
            "development_scores": preliminary,
            "fit_last": str(learn.days.max()),
            "selection_last": str(dev.days.max()),
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", selected)
    all_results, samples, frames, chronology = {}, {}, [], {}
    for year in PERIODS:
        limit = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        a, x, _ = subset(history.days <= limit)
        if year != "morning":
            fit = train(a, x)
            target, x, counts = subset(
                np.char.startswith(history.days.astype(str), year)
            )
        else:
            target, x, counts = morning, saved[0], saved_count
        common.require(
            a.days.max() < target.days.min(), "STYLE_TRAIN_AND_SCORE_OVERLAP"
        )
        result, evidence, vectors = record(target, x, counts, fit, frozen)
        all_results[year], samples[year] = result, evidence
        journal = target.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        for k in frozen:
            journal[[f"{k}_{head}" for head in HEADS]] = vectors[k]
        frames.append(journal)
        chronology[year] = {
            "training_last": str(a.days.max()),
            "races": len(target.sizes),
        }
        print(surface, year, len(target.sizes), flush=True)

    def outcome(key):
        evidence = {year: data[key] for year, data in samples.items()}
        return {
            "teacher": prior._summary(evidence, ("2023", "2024")),
            "morning": prior._summary(evidence, ("morning",)),
            "by_year": {year: r[key] for year, r in all_results.items()},
        }

    board = {key: outcome(key) for key in rules}
    passes = [
        key
        for key, value in board.items()
        if value["teacher"]["all_three_improved"]
        and value["morning"]["all_three_improved"]
    ]
    path = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(frames, ignore_index=True)
    )
    return {
        "settings": len(rules),
        "frozen_selection_sha": selected["selection_sha"],
        "frozen_settings": frozen,
        "frozen_passes": sorted(set(frozen) & set(passes)),
        "exploratory_passes_including_frozen": passes,
        "outcomes": board,
        "prediction_sha": common.file_sha(path),
        "chronology": chronology,
        "morning_rows_with_run_observations": int((saved_count > 0).sum()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(Path(output).resolve())
    pins = {
        str(Path(f)): common.file_sha(Path(f))
        for f in (
            __file__,
            baseline.__file__,
            form_study.__file__,
            scores.__file__,
            prior.__file__,
        )
    }
    active, raw = baseline.load(pins)
    cards, form, archive, manifest = _sources(pins)
    rules = _rules()
    bundles, receipts = {}, {}
    for surface, (history_frame, morning_frame) in raw.items():
        history = p.Panel(history_frame)
        morning = p.Panel(morning_frame)
        aligned = _align(history, cards)
        common.require(
            aligned.track_code.eq(form_study.SURFACES[surface]).all()
            and aligned.distance.gt(0).all(),
            "STYLE_ARCHIVE_CARD",
        )
        hist = _design(
            history,
            aligned,
            _facts(form.loc[form.track_code.eq(form_study.SURFACES[surface])]),
        )
        saved = _morning(surface, morning, form, archive, manifest)
        bundles[surface] = (history, morning, hist, saved)
        receipts[surface] = saved[2]
    registration = common.seal(
        {
            "baseline": active["model_version"],
            "release_sha": active["release_sha"],
            "inputs_sha": pins,
            "rules": rules,
            "original_morning_receipts": receipts,
            "same_day_win_place_odds_prediction_input": False,
            "fit_and_selection": "2022 H1 fit/H2 selection, followed by refits using earlier years. The saved morning refit ends in 2025.",
            "chronology": "JRDB SED outcome use stops at D-7. Take up to 10 previous starts within 420 days, then restrict to the same surface.",
            "methods": "Pairwise overlap in early and late speed; pressure from plausible leaders, gate neighbors and inner/outer draw; adaptation of run style.",
            "selection_standard": "All three errors lower in both 2023–24 and saved morning, only settings frozen in 2022 count.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {
        surface: _evaluate(*values, rules, surface, store)
        for surface, values in bundles.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "release_sha": active["release_sha"],
                "same_day_odds_mutation_invariant": True,
                "production_changed": False,
                "surfaces": results,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
