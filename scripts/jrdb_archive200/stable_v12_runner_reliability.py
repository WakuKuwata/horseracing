"""Compare runner-level and race-level trust in the same JRDB form correction."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_course_speed_distributions as clock
from . import stable_v12_pace_scenarios as pace

p, common, audit = clock.p, clock.common, clock.audit
baseline, morning, publisher, scores = (
    clock.baseline,
    clock.morning,
    clock.publisher,
    clock.scores,
)
KEYS, HEADS = clock.KEYS, clock.HEADS
LAG, FIT_END = clock.LAG, clock.FIT_END
SURFACES = ("turf", "dirt")
FAMILIES = ("form", "form_by_rank")
KINDS = (
    "uniform",
    "field_support",
    "runner_support",
    "field_agreement",
    "runner_agreement",
)
RULES = tuple(
    dict(family=family, trust=mode, share=share)
    for family, mode, share in product(FAMILIES, KINDS, (0.15, 0.35, 0.60))
)


def _evidence(facts, pars):
    known = facts.finish_order.ge(1) & ~facts.abnormal_code.isin((3, 4))
    grouped = facts.groupby(["race_date", "race_id"]).finish_order.transform("size")
    value = (1.0 - 2.0 * (facts.finish_order - 1) / np.maximum(grouped - 1, 1)).clip(
        -1, 1
    )
    keys = ["horse_id", "day", "track_code", "distance", "venue"]
    performances = facts.loc[known, keys].assign(finish=value.loc[known])
    # Every included horse can start at most once on each Japanese race date.
    ratings = clock._rated(facts, pars)[[*keys, "rating"]]
    evidence = performances.merge(ratings, on=keys, how="left", validate="one_to_one")
    return evidence.sort_values(["horse_id", "day"], kind="stable").reset_index(
        drop=True
    )


def _project(card, source):
    relevant = source.loc[source.horse_id.isin(card.horse_id)]
    horse_index = relevant.groupby("horse_id", sort=False).indices
    day, track, distance, result, rated = (
        relevant[col].to_numpy()
        for col in ("day", "track_code", "distance", "finish", "rating")
    )
    answer = np.zeros((len(card), 8))
    for i, (horse, today, route, meters) in enumerate(
        zip(
            card.horse_id,
            clock._day(card.race_date),
            card.track_code,
            card.distance,
            strict=True,
        )
    ):
        all_runs = horse_index.get(horse)
        if all_runs is None:
            continue
        stop = np.searchsorted(day[all_runs], today - LAG, side="right")
        recent = all_runs[max(0, stop - 20) : stop]
        recent = recent[day[recent] >= today - 730]
        if not len(recent):
            continue
        time_weight = np.exp2(-(today - day[recent]) / 175)
        route_weight = 0.35 + 0.65 * np.exp(-np.abs(distance[recent] - meters) / 380)
        same = track[recent] == route
        weight = time_weight * route_weight * np.where(same, 1.0, 0.30)
        known_clock = np.isfinite(rated[recent])
        weights_clock = weight * known_clock
        finish = result[recent]
        speed = np.tanh(np.nan_to_num(rated[recent]) / 1.2)
        hist = np.dot(weight, finish) / (weight.sum() + 0.5)
        pace_value = np.dot(weights_clock, speed) / (weights_clock.sum() + 0.5)
        form_delta = (finish[-1] - hist) * weight[-1]
        effective = weight.sum() ** 2 / max(np.dot(weight, weight), 1e-15)
        support = weight.sum() / (weight.sum() + 1.8) * min(1.0, effective / 2.0)
        overlap = weights_clock.sum() / (weight.sum() + 0.01)
        discrepancy = np.dot(weights_clock, np.abs(finish - speed)) / (
            weights_clock.sum() + 0.5
        )
        consensus = support * (1.0 - 0.75 * overlap * discrepancy)
        answer[i] = (
            hist,
            pace_value,
            form_delta,
            support,
            consensus,
            effective,
            same.sum(),
            overlap,
        )
    return answer


def _design(panel, evidence):
    def center(rows):
        return (
            rows
            - (np.add.reduceat(rows, panel.starts, axis=0) / panel.sizes[:, None])[
                panel.races
            ]
        )

    def field_mean(raw):
        return (np.add.reduceat(raw, panel.starts) / panel.sizes)[panel.races]

    now = np.sqrt(np.clip(panel.p[:, 0] * panel.sizes[panel.races], 0.0, 5.0))
    finish, pace_value, trend, support, agreement, _, _, overlap = evidence.T
    raw = np.column_stack([finish, pace_value, trend, finish - pace_value])
    features = {
        "form": center(raw),
        "form_by_rank": center(
            np.column_stack(
                [
                    raw,
                    finish * now,
                    pace_value * now,
                    trend * now,
                    overlap * (finish - pace_value),
                ]
            )
        ),
    }
    trust = {
        "uniform": np.ones(len(panel.p)),
        "field_support": field_mean(support),
        "runner_support": support,
        "field_agreement": field_mean(agreement),
        "runner_agreement": agreement,
    }
    np.testing.assert_allclose(
        np.add.reduceat(support, panel.starts),
        np.add.reduceat(trust["field_support"], panel.starts),
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        np.add.reduceat(agreement, panel.starts),
        np.add.reduceat(trust["field_agreement"], panel.starts),
        rtol=1e-15,
        atol=1e-15,
    )
    return features, trust


def _inputs(pins):
    active, _, base = baseline._baselines(pins)
    source = p.forecast.dirt.t.HISTORY
    archive_form = (
        baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    )
    form = pd.read_parquet(
        pace._read(archive_form, pins[str(archive_form)], pins),
        columns=[*KEYS, *clock.RAW],
        filters=[("race_date", ">=", clock.EARLIEST)],
    )
    facts = clock._facts(form)
    del form
    pars = clock._pars(facts)
    history = _evidence(facts, pars)
    del facts
    raw_cards = pd.read_parquet(
        pace._read(source, pins[str(source)], pins), columns=[*KEYS, *clock.CARD]
    )
    periods = {}
    for surface in SURFACES:
        rows = periods.setdefault(surface, {})
        for year in ("2024", "2025", "2026"):
            panel = base[surface][year]
            card = panel.rows[KEYS].merge(
                raw_cards, on=KEYS, how="left", validate="one_to_one"
            )
            common.require(
                card.track_code.eq(p.SURFACES[surface]).all()
                and card.distance.notna().all(),
                "RUNNER_RELIABILITY_CARDS",
            )
            pd.testing.assert_frame_equal(
                panel.rows[KEYS], card[KEYS], check_dtype=False
            )
            evidence = _project(card, history)
            rows[year] = panel, *_design(panel, evidence), evidence, None
        panel, card, extra, receipts = morning.load(surface, pins)
        parts, shocked_parts = [], []
        for stamp, runners in card.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
            members = publisher._recent(day - timedelta(days=LAG), cutoff)
            common.require(
                [publisher.morning.reference(member) for member in members]
                == receipts[stamp]["formal_sed"],
                "RUNNER_RELIABILITY_FORMAL",
            )
            current = history.loc[history.horse_id.isin(runners.horse_id)]
            parts_recent = [
                _evidence(
                    clock._facts(
                        publisher._result_fields(member)[0][[*KEYS, *clock.RAW]]
                    ),
                    pars,
                )
                for member in members
            ]
            all_evidence = pd.concat(
                [current, *parts_recent], ignore_index=True
            ).sort_values(["horse_id", "day"], kind="stable")
            parts.append(_project(runners, all_evidence))
            shocked_parts.append(
                _project(runners.assign(win_odds=1.1, place_odds=999.0), all_evidence)
            )
        evidence = np.vstack(parts)
        np.testing.assert_array_equal(evidence, np.vstack(shocked_parts))
        rows["morning"] = panel, *_design(panel, evidence), evidence, extra
    return active, periods


def _forecasts(period, coefs, rules):
    panel, features, trust, _, _ = period
    cache = {}
    for key, rule in rules.items():
        family, mode = rule["family"], rule["trust"]
        name = family, mode
        if name not in cache:
            raw = features[family] @ coefs[family]
            cache[name] = panel._balanced(raw * trust[mode][:, None])
        values = panel.p + rule["share"] * (cache[name] - panel.p)
        panel.check(values)
        yield key, values


def _criteria(rows, ids):
    return [
        k for k in ids if all(max(v[k]["delta"].values()) < 0 for v in rows.values())
    ]


@threadpool_limits.wrap(limits=1)
def run(output, matched):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(s)): common.file_sha(Path(s))
        for s in (
            __file__,
            clock.__file__,
            scores.__file__,
            pace.__file__,
            publisher.__file__,
        )
    }
    anchor, periods = _inputs(pins)
    matched = matched.resolve()
    diagnostic, matches = pace._matched_fields(matched, pins)
    common.require(
        pins[str(matched)] == diagnostic["match_pairs_sha"]
        and anchor["release_sha"] == diagnostic["flat_release_sha"],
        "RUNNER_RELIABILITY_MATCHED",
    )
    book = {common.digest(rule): rule for rule in RULES}
    register = common.seal(
        {
            "release_sha": anchor["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "rules": book,
            "fit_end": FIT_END,
            "lag_days": LAG,
            "design": "Each family fits one shared early-2024 coefficient. A runner-level trust weight attenuates that same logit correction before the rank mass projection. A paired field-average control applies the same total weight.",
            "selection": "Freeze one recipe per trust mechanism, second half of 2024, lowest worst relative three-score loss.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    result = {}
    for surface, years in periods.items():
        learn, features, _, _, _ = years["2024"]
        early = learn.days <= FIT_END
        training = scores._subset(learn, early)
        slopes = {
            family: scores._fit(
                training,
                features[family][early[learn.races]],
                "runner_calibrated",
                0.18,
            )
            for family in FAMILIES
        }
        development = {
            key: scores._score(learn, values, ~early)
            for key, values in _forecasts(years["2024"], slopes, book)
        }
        locked = {
            min(
                (k for k, r in book.items() if r["trust"] == mode),
                key=lambda k: (development[k]["worst_relative"], k),
            )
            for mode in KINDS
        }
        fixed = {k: book[k] for k in sorted(locked)}
        proof = common.seal(
            {
                "registration_sha": register["registration_sha"],
                "development": development,
                "locked": fixed,
                "coefficients": {
                    name: value.tolist() for name, value in slopes.items()
                },
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", proof)
        scores_by_time, paired, morning_vectors = {}, {}, []
        for period in ("2025", "2026", "morning"):
            panel, _, trust, forevidence, extra = years[period]
            full = np.ones(len(panel.sizes), bool)
            if period == "morning":
                cohorts = {
                    "morning_all": full,
                    "morning_original": ~extra,
                    "morning_additional": extra,
                }
            else:
                matched_ids = matches[surface, period]
                race_ids = panel.rows.race_id.iloc[panel.starts].astype(str)
                common.require(
                    race_ids.isin(matched_ids).sum() == len(matched_ids),
                    "RUNNER_RELIABILITY_MATCHED_ROWS",
                )
                cohorts = {
                    period: full,
                    f"{period}_matched": race_ids.isin(matched_ids).to_numpy(bool),
                }
            compare = dict(fixed)
            for key, rule in fixed.items():
                if rule["trust"] in ("runner_support", "runner_agreement"):
                    equal = dict(rule, trust=rule["trust"].replace("runner", "field"))
                    compare[f"paired_{key}"] = equal
            all_forecasts = dict(_forecasts(years[period], slopes, compare))
            for name, mask in cohorts.items():
                scores_by_time[name] = {
                    k: scores._score(panel, all_forecasts[k], mask, detail=True)
                    for k in fixed
                }
                paired[name] = {}
                for key in fixed:
                    ref_key = f"paired_{key}"
                    if ref_key not in compare:
                        continue
                    pair_panel = p.Panel(
                        panel.rows.assign(
                            **dict(zip(HEADS, all_forecasts[ref_key].T, strict=True))
                        )
                    )
                    paired[name][key] = scores._score(
                        pair_panel, all_forecasts[key], mask, detail=True
                    )
            if period == "morning":
                trust_stats = {
                    "runners": len(panel.p),
                    "no_rated_or_ranked_history": int(
                        (trust["runner_support"] == 0).sum()
                    ),
                    "runners_with_two_effective_starts": int(
                        (forevidence[:, 5] >= 2).sum()
                    ),
                    "runner_support_mean": float(trust["runner_support"].mean()),
                    "runner_agreement_mean": float(trust["runner_agreement"].mean()),
                }
                for key, vals in all_forecasts.items():
                    frame = panel.rows[KEYS].assign(candidate=key)
                    for prefix, matrix in (("v12", panel.p), ("candidate", vals)):
                        for i, head in enumerate(HEADS):
                            frame[f"{prefix}_{head}"] = matrix[:, i]
                    morning_vectors.append(frame)
        morning_path = store.write_parquet(
            f"{surface}-morning-vectors.parquet",
            pd.concat(morning_vectors, ignore_index=True),
        )
        passes = _criteria(scores_by_time, fixed)
        result[surface] = {
            "screened": len(book),
            "fixed": fixed,
            "selection_sha": proof["selection_sha"],
            "all_three": passes,
            "all_four": [
                k
                for k in passes
                if all(
                    v[k]["runner_win_brier_delta"] < 0 for v in scores_by_time.values()
                )
            ],
            "scores": scores_by_time,
            "vs_equal_strength_field_control": paired,
            "morning_trust": trust_stats,
            "morning_vectors_sha": common.file_sha(morning_path),
        }
        print(surface, len(book), len(fixed), passes, trust_stats, flush=True)
    print(
        store.write_json(
            "report.json",
            common.seal(
                {
                    "registration_sha": register["registration_sha"],
                    "release_sha": anchor["release_sha"],
                    "same_day_odds_used": False,
                    "results": result,
                    "source_sha": pins,
                    "limits": [
                        "Rank and speed agreement are correlated observations of the same races, not independent evidence.",
                        "A horse with zero evidence contributes a neutral correction. Normalization of other horses changes the field probabilities.",
                        "Saved morning dates were used in earlier studies and archived cards are reconstructed.",
                    ],
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.matched)
