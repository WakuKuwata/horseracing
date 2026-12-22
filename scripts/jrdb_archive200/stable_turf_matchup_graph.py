"""Compare past turf matchup evidence with and without field-wide reconciliation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_expanded_morning as morning
from . import stable_v12_pace_scenarios as pace
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores
from . import stable_v7_feature_residual as residual

p, c, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS = p.KEYS, p.HEADS
FORM_COLUMNS = (
    *KEYS,
    "track_code",
    "distance",
    "finish_order",
    "finish_time",
    "abnormal_code",
)
LAG = publisher.ability.LAG
WINDOW = 365
MAX_STARTS = 7
CUT = "2024-07-01"
RIDGE = 2.0
FAMILIES = (
    "direct_mean",
    "direct_graph",
    "common_rival_mean",
    "common_rival_graph",
    "all_mean",
    "all_graph",
    "all_graph_flat_context",
)
PENALTIES = (0.025, 0.12, 0.5)
SHARES = (0.2, 0.5, 0.8)


@dataclass
class RaceHistory:
    by_horse: dict
    dates: np.ndarray
    race_ids: np.ndarray
    venue: np.ndarray
    horses: np.ndarray
    distance: np.ndarray
    finish: np.ndarray
    clock: np.ndarray
    start: np.ndarray
    stop: np.ndarray


def _ordinal(raw):
    return pd.to_datetime(raw).to_numpy(dtype="datetime64[D]").astype(int)


def _history(form):
    rows = form.loc[form.track_code.eq(1) & form.distance.gt(0)].sort_values(
        KEYS[:2] + ["horse_number"], kind="stable"
    )
    c.require(not rows.duplicated(KEYS).any(), "TURF_MATCHUP_HISTORY_KEYS")
    race = rows.race_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
    stops = np.r_[starts[1:], len(rows)]
    sizes = np.repeat(stops - starts, stops - starts)
    order = rows.finish_order.to_numpy(float, na_value=np.nan)
    usable = (
        (sizes >= 2)
        & (order >= 1)
        & (order <= sizes)
        & ~rows.abnormal_code.isin([3, 4]).to_numpy(bool)
    )
    quality = np.where(usable, 0.5 - (order - 1) / np.maximum(sizes - 1, 1), np.nan)
    time = (
        rows.finish_time.to_numpy(float, na_value=np.nan)
        * 1000
        / rows.distance.to_numpy(float)
    )
    clock = np.where(usable & (time >= 48) & (time <= 95), time, np.nan)
    dates = _ordinal(rows.race_date)
    return RaceHistory(
        rows.groupby("horse_id", sort=False).indices,
        dates,
        race,
        rows.race_id.str[4:6].to_numpy(),
        rows.horse_id.to_numpy(),
        rows.distance.to_numpy(float),
        quality,
        clock,
        np.repeat(starts, stops - starts),
        np.repeat(stops, stops - starts),
    )


def _edges(history, group, target_day, trip):
    n = len(group)
    target_horses = {horse: i for i, horse in enumerate(group.horse_id)}
    target_venue = group.race_id.iat[0][4:6]
    direct_count = np.zeros((n, n))
    direct_weight = np.zeros((n, n))
    direct_margin = np.zeros((n, n))
    direct_flat = np.zeros((n, n))
    direct_seen = set()
    common = [defaultdict(list) for _ in range(n)]

    for i, horse in enumerate(group.horse_id):
        own = history.by_horse.get(horse)
        if own is None:
            continue
        start, stop = np.searchsorted(
            history.dates[own], [target_day - WINDOW, target_day - LAG + 1]
        )
        eligible = own[start:stop]
        eligible = eligible[np.isfinite(history.finish[eligible])][-MAX_STARTS:]
        for entry in eligible[::-1]:
            d = history.dates[entry]
            distance = history.distance[entry]
            weight = np.exp(-(target_day - d) / 175 - abs(distance - trip) / 550) * (
                0.8 + 0.2 * (history.venue[entry] == target_venue)
            )
            peer = np.arange(history.start[entry], history.stop[entry])
            peer = peer[(peer != entry) & np.isfinite(history.finish[peer])]
            rank = history.finish[entry] - history.finish[peer]
            timing = np.tanh((history.clock[peer] - history.clock[entry]) / 1.15)
            margin = np.where(np.isfinite(timing), 0.65 * rank + 0.35 * timing, rank)
            for row, signal in zip(peer, margin, strict=True):
                rival = history.horses[row]
                j = target_horses.get(rival)
                if j is not None:
                    left, right = sorted((i, j))
                    trial = history.race_ids[entry], left, right
                    if trial not in direct_seen:
                        direct_seen.add(trial)
                        oriented = signal if i == left else -signal
                        direct_count[left, right] += 1
                        direct_weight[left, right] += weight
                        direct_margin[left, right] += oriented * weight
                        direct_flat[left, right] += oriented
                    continue
                # One earlier race is kept as a fallback when the closest
                # appearances against a common horse were on the same card.
                observations = common[i][rival]
                if len(observations) < 2:
                    observations.append(
                        (d, distance, history.race_ids[entry], weight, signal)
                    )

    via_count = np.zeros((n, n))
    via_weight = np.zeros((n, n))
    via_margin = np.zeros((n, n))
    via_flat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            for middle in sorted(common[i].keys() & common[j].keys()):
                best_weight, best_signal = 0.0, 0.0
                for ld, lt, race_a, lw, left in common[i][middle]:
                    for rd, rt, race_b, rw, right in common[j][middle]:
                        if race_a == race_b or abs(ld - rd) > 120 or abs(lt - rt) > 500:
                            continue
                        comparable = np.sqrt(lw * rw) * np.exp(
                            -abs(ld - rd) / 85 - abs(lt - rt) / 360
                        )
                        if comparable > best_weight:
                            best_weight, best_signal = (
                                comparable,
                                np.clip(left - right, -1.0, 1.0),
                            )
                if best_weight:
                    via_count[i, j] += 1
                    via_weight[i, j] += best_weight
                    via_margin[i, j] += best_weight * best_signal
                    via_flat[i, j] += best_signal
    return (
        (direct_count, direct_weight, direct_margin, direct_flat),
        (via_count, via_weight, via_margin, via_flat),
    )


def _evidence(count, confidence, margin, flat, *, bridge, contextual=True):
    denominator, numerator = (confidence, margin) if contextual else (count, flat)
    target = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )
    # Multiple common rivals from one old field must not make an indirect
    # comparison count as many independent trials.
    weight = (
        (0.65 if bridge else 1.0)
        * denominator
        / (denominator + (2.0 if bridge else 1.0))
    )
    return weight + weight.T, target - target.T


def _mix(first, second):
    wa, a = first
    wb, b = second
    w = wa + wb
    signal = np.divide(wa * a + wb * b, w, out=np.zeros_like(a), where=w > 0)
    return w, signal


def _project(evidence, base_pair):
    w, observed = evidence
    drive = (w * (observed - base_pair)).sum(axis=1)
    denominator = w.sum(axis=1)
    simple = drive / (denominator + RIDGE)
    laplacian = np.diag(denominator + RIDGE) - w
    reconciled = np.linalg.solve(laplacian, drive)
    np.testing.assert_allclose(reconciled.sum(), 0.0, atol=1e-12, rtol=0.0)
    return simple, reconciled


def _window_features(panel, cards, history):
    pd.testing.assert_frame_equal(panel.rows[KEYS], cards[KEYS], check_dtype=False)
    c.require(
        cards.track_code.eq(1).all() and cards.distance.gt(0).all(),
        "TURF_MATCHUP_TARGET_CARD",
    )
    values = {name: np.zeros((len(cards), 3)) for name in FAMILIES}
    last = 0
    encountered = np.zeros((len(panel.sizes), 3), dtype=int)
    for ix, (size, day) in enumerate(zip(panel.sizes, panel.days, strict=True)):
        block = slice(last, last + size)
        group = cards.iloc[block]
        c.require(group.distance.nunique() == 1, "TURF_MATCHUP_MIXED_DISTANCE")
        first, second = _edges(
            history[day] if isinstance(history, dict) else history,
            group,
            date.fromisoformat(day).toordinal() - date(1970, 1, 1).toordinal(),
            group.distance.iat[0],
        )
        direct = _evidence(*first, bridge=False)
        indirect = _evidence(*second, bridge=True)
        union = _mix(direct, indirect)
        plain = _mix(
            _evidence(*first, bridge=False, contextual=False),
            _evidence(*second, bridge=True, contextual=False),
        )
        parent = np.log(np.maximum(panel.p[block, 0], 1e-14))
        base_pair = np.tanh((parent[:, None] - parent[None, :]) / 2)
        direct_mean, direct_graph = _project(direct, base_pair)
        indirect_mean, indirect_graph = _project(indirect, base_pair)
        all_mean, all_graph = _project(union, base_pair)
        _, plain_graph = _project(plain, base_pair)
        groups = (
            direct_mean,
            direct_graph,
            indirect_mean,
            indirect_graph,
            all_mean,
            all_graph,
            plain_graph,
        )
        for name, term in zip(FAMILIES, groups, strict=True):
            strength = np.sqrt(np.clip(panel.p[block, 0] * size, 0, 6)) - 1
            top3_shape = (
                np.clip(size * (panel.p[block, 2] - panel.p[block, 0]), 0, 5) - 2
            )
            features = np.column_stack((term, term * strength, term * top3_shape))
            values[name][block] = features - features.mean(axis=0)
        encountered[ix] = (
            np.count_nonzero(first[0]),
            np.count_nonzero(second[0]),
            int((union[0].sum(axis=0) > 0).sum()),
        )
        last += size
    np.testing.assert_array_equal(last, len(cards))
    return values, encountered


def _inputs(pins):
    flat, _, snapshots = baseline._baselines(pins)
    formpath = baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    c.require(c.file_sha(formpath) == pins[str(formpath)], "TURF_MATCHUP_FORM_SHA")
    archive = pd.read_parquet(
        formpath,
        columns=list(FORM_COLUMNS),
        filters=[("track_code", "==", 1), ("race_date", ">=", "2023-01-01")],
    )
    catalog = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(catalog) == pins[str(catalog)], "TURF_MATCHUP_CARD_SHA")
    card_columns = [*KEYS, "track_code", "distance"]
    cards = pd.read_parquet(
        catalog, columns=card_columns, filters=[("track_code", "==", 1)]
    )
    saved_panel, saved_raw, added, day_pins = morning.load("turf", pins)
    disk_history = _history(archive)
    decoded, editions, sightings = {}, {(): disk_history}, {}
    for key, meta in day_pins.items():
        when = date.fromisoformat(key)
        cutoff = datetime.fromisoformat(meta["cutoff"])
        known = publisher._recent(when - timedelta(days=LAG), cutoff)
        c.require(
            [publisher.morning.reference(member) for member in known]
            == meta["formal_sed"],
            "TURF_MATCHUP_MORNING_MEMBERS",
        )
        editions_key = tuple(member.source_id for member in known)
        for member in known:
            if member.source_id not in decoded:
                frame = publisher._result_fields(member)[0]
                decoded[member.source_id] = frame.loc[
                    frame.track_code.eq(1), list(FORM_COLUMNS)
                ]
        if editions_key not in editions:
            editions[editions_key] = _history(
                pd.concat(
                    [archive, *(decoded[i] for i in editions_key)], ignore_index=True
                )
            )
        sightings[key] = editions[editions_key]
    sets = {}
    for name in ("2024", "2025", "2026"):
        panel = snapshots["turf"][name]
        target = panel.rows[KEYS].merge(
            cards, on=KEYS, how="left", validate="one_to_one"
        )
        sets[name] = (panel, *_window_features(panel, target, disk_history))
    original_card = saved_raw[card_columns]
    design, counts = _window_features(saved_panel, original_card, sightings)
    mutated = saved_raw.assign(win_odds=1.001, place_odds=999.0)
    changed, changed_counts = _window_features(
        saved_panel, mutated[card_columns], sightings
    )
    for family in FAMILIES:
        np.testing.assert_array_equal(changed[family], design[family])
    np.testing.assert_array_equal(changed_counts, counts)
    sets["morning"] = saved_panel, design, counts
    return flat, sets, added, day_pins


def _forecast(panel, design, recipes, coefficients):
    cache = {}
    for key, rule in recipes.items():
        group = rule["family"], rule["penalty"]
        if group not in cache:
            delta = design[group[0]]
            cache[group] = panel._balanced(delta @ coefficients[group]) - panel.p
            seen = np.max(np.abs(delta), axis=1)
            active = (np.maximum.reduceat(seen, panel.starts) > 0)[panel.races]
            cache[group][~active] = 0.0
        yield key, panel.p + rule["share"] * cache[group]


def _coverage(panel, counts, mask):
    subset = counts[mask]
    return {
        "races": int(mask.sum()),
        "days": len(set(panel.days[mask])),
        "direct_supported_fields": int((subset[:, 0] > 0).sum()),
        "bridge_supported_fields": int((subset[:, 1] > 0).sum()),
        "direct_pair_comparisons": int(subset[:, 0].sum()),
        "bridge_pair_comparisons": int(subset[:, 1].sum()),
        "runners_with_links": int(subset[:, 2].sum()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    flat, inputs, added, receipts = _inputs(pins)
    match_path = (
        p.ROOT / "stable-morning-matched-diagnostics-20261202-v2/matched-fields.parquet"
    )
    match_note, matching = pace._matched_fields(match_path, pins)
    c.require(
        match_note["flat_release_sha"] == flat["release_sha"],
        "TURF_MATCHUP_MATCHING_SHA",
    )
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(family=m, penalty=r, share=a)
            for m, r, a in product(FAMILIES, PENALTIES, SHARES)
        )
    }
    registered = c.seal(
        {
            "source_sha": pins,
            "flat_release_sha": flat["release_sha"],
            "same_day_odds_used": False,
            "morning_quote_mutation_invariant": True,
            "book": rules,
            "history_cutoff_days": LAG,
            "history_window_days": WINDOW,
            "starts_per_horse": MAX_STARTS,
            "training": "2024 H1",
            "candidate_selection": "2024 H2, one per mechanism by worst relative primary loss.",
            "pair_evidence": "Margins on common starts and separate prior meetings with the same external rival. Graph uses regularized weighted pair residuals relative to v12 win-strength differences.",
            "morning_formal_sources": receipts,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    dev, design, _ = inputs["2024"]
    early = dev.days < CUT
    train = scores._subset(dev, early)
    coefficients = {
        (family, penalty): residual._fit(
            train, design[family][early[dev.races]], penalty
        )
        for family, penalty in product(FAMILIES, PENALTIES)
    }
    dev_scores = {
        key: scores._score(dev, prob, ~early)
        for key, prob in _forecast(dev, design, rules, coefficients)
    }
    chosen = {
        min(
            (key for key, item in rules.items() if item["family"] == family),
            key=lambda key: (dev_scores[key]["worst_relative"], key),
        )
        for family in FAMILIES
    }
    frozen = {k: rules[k] for k in sorted(chosen)}
    selection = c.seal(
        {
            "registration_sha": registered["registration_sha"],
            "frozen": frozen,
            "development": dev_scores,
            "coefficients": {
                f"{m}:{r}": x.tolist() for (m, r), x in sorted(coefficients.items())
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    decisions, coverage, against = {}, {}, {}
    saved = []
    for name in ("2025", "2026", "morning"):
        panel, x, counts = inputs[name]
        masks = {name: np.ones(len(panel.sizes), bool)}
        if name == "morning":
            masks.update(morning_original=~added, morning_additional=added)
        else:
            take = (
                panel.rows.race_id.iloc[panel.starts]
                .isin(matching["turf", name])
                .to_numpy(bool)
            )
            c.require(
                take.sum() == len(matching["turf", name]), "TURF_MATCHUP_MATCHED_COHORT"
            )
            masks[f"{name}_matched"] = take
        preds = dict(_forecast(panel, x, frozen, coefficients))
        for label, mask in masks.items():
            coverage[label] = _coverage(panel, counts, mask)
            decisions[label] = {}
            against[label] = {}
            for key, q in preds.items():
                panel.check(q)
                decisions[label][key] = scores._score(panel, q, mask, detail=True)
                fam = frozen[key]["family"]
                control_family = fam.replace("_graph", "_mean")
                if fam != control_family and fam != "all_graph_flat_context":
                    control = dict(frozen[key], family=control_family)
                    (alternative,) = _forecast(panel, x, {key: control}, coefficients)
                    paired = baseline._panel(panel.rows, alternative[1])
                    against[label][key] = scores._score(paired, q, mask, detail=True)
        if name == "morning":
            for key, q in preds.items():
                rows = panel.rows[KEYS].assign(candidate=key)
                for prefix, matrix in (("v12", panel.p), ("candidate", q)):
                    for i, head in enumerate(HEADS):
                        rows[f"{prefix}_{head}"] = matrix[:, i]
                saved.append(rows)
    path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(saved, ignore_index=True)
    )
    improving = [
        key
        for key in frozen
        if all(max(group[key]["delta"].values()) < 0 for group in decisions.values())
    ]
    report = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "registration_sha": registered["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "source_sha": pins,
            "screened": len(rules),
            "same_day_odds_used": False,
            "production_changed": False,
            "morning_vectors_sha": c.file_sha(path),
            "frozen": frozen,
            "coverage": coverage,
            "vs_v12": decisions,
            "vs_equal_settings_mean": against,
            "all_primary_all_cohorts": improving,
            "evaluation_limit": "Previously reused saved mornings and historical comparisons. Historical official-archive D-7 emulates availability; only saved originals prove receipt.",
        },
        "report_sha",
    )
    print(
        store.write_json("report.json", report), len(rules), len(improving), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
