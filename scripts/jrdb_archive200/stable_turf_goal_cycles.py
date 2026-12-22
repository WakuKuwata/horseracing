"""Run ten forward-trained turf experiments around the adopted probability bundle."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_conditional_heads as reference
from . import stable_turf_goal_warmup as warmup

flat, c = reference.flat, reference.c
KEYS, HEADS = reference.KEYS, reference.HEADS
OUT = warmup.OUT.with_name("stable-turf-goal-cycles-20261203-v2")
YEARS = ("2023", "2024", "2025", "2026", "morning")
ANCHORS = tuple(date(int(year), month, 1) for year in YEARS[:4] for month in (1, 7))
LAG = 8
CHANNELS = ((0, 3), (0, 2), (1, 3), (2, 3), (0, 1), (1, 2))
L1_LIMIT = 0.40
RIDGES = (0.0015, 0.010)
SHARES = (0.35, 0.70, 1.0)
METRICS = ("winner_nll", "top2_brier", "place_brier")

HYPOTHESES = {
    "current_figure": (
        "idm",
        "relative_idm_spread",
        "relative_idm_gap",
        "relative_late_rank",
    ),
    "finish_progression": (
        "form_finish_frac_last",
        "last5_weighted_finish",
        "last5_finish_trend",
        "last5_finish_span",
        "form_finish_gain_frac_last",
    ),
    "course_and_distance": (
        "course_surface_finish",
        "band_surface_finish",
        "form_last_distance_gap",
        "form_time_gap_km_mean3",
    ),
    "race_shape": (
        "early_position_vs_field",
        "early_late_balance",
        "early_pressure",
        "finish_gain_vs_field",
        "late_advantage_under_pressure",
    ),
    "rest_and_workouts": (
        "rest_log",
        "workout_fresh_index",
        "workout_rest_strength",
        "workout_relative_finish",
        "cha_workout_days_ago",
    ),
    "draw_weight_maturity": ("frame", "carried_weight", "age", "form_surface_starts"),
    "lineage": (
        "sire_surface_distance_win_advantage",
        "sire_surface_distance_top3_advantage",
        "damsire_surface_distance_win_advantage",
        "damsire_surface_distance_top3_advantage",
    ),
    "connections": (
        "jockey_venue_surface_win_advantage",
        "jockey_venue_surface_top3_advantage",
        "trainer_age_surface_win_advantage",
        "trainer_age_surface_top3_advantage",
    ),
    "volatility_and_novices": (
        "last5_finish_sd",
        "last5_clock_sd",
        "last5_runs",
        "form_surface_starts",
        "form_last_same_surface",
    ),
    "agreement_across_versions": (
        "component_win_delta",
        "component_top2_delta",
        "component_top3_delta",
        "ordinal_win_delta",
        "ordinal_top2_delta",
        "ordinal_top3_delta",
    ),
}
DERIVED = HYPOTHESES["agreement_across_versions"]
CARD = list(
    dict.fromkeys(
        [
            "distance",
            "field_size",
            "track_code",
            "course_surface_count",
            "band_surface_count",
            "sire_surface_distance_support",
            "damsire_surface_distance_support",
            "jockey_venue_surface_support",
            "trainer_age_surface_support",
            "workout_available_share",
            "early_observed_share",
            *(
                name
                for cols in HYPOTHESES.values()
                for name in cols
                if name not in DERIVED
            ),
        ]
    )
)


def _sources(pins):
    panel, period, base, streams, adopted, active = reference._load(pins)
    read = flat.production._doc
    warm = read(warmup.OUT / "report.json", "report_sha", pins)
    register = read(warmup.OUT / "registration.json", "registration_sha", pins)
    c.require(
        warm["registration_sha"] == register["registration_sha"]
        and register["same_day_jra_odds_in_input"] is False,
        "TURF_GOAL_WARMUP_PROVENANCE",
    )
    for fits in warm["fits"].values():
        for files in fits.values():
            for name, signed in files.items():
                flat._checked_file(warmup.OUT / name, signed, pins)
    tape = flat.production._table(
        warmup.OUT / "warmup.parquet", warm["predictions_sha"], pins
    )
    _, exposures = flat.production.load(pins)
    archive = exposures["turf"][0]
    older = flat.p.Panel(archive.loc[archive.race_date.str.startswith("2022")])
    current = flat.p.Panel(pd.concat((older.rows, panel.rows), ignore_index=True))
    baseline = np.vstack(
        (flat._join(older.rows[KEYS], tape, HEADS)[HEADS].to_numpy(float), base)
    )
    current.check(baseline)
    period = np.concatenate((np.full(len(older.p), "2022"), period))
    side = flat.SOURCE / "morning-replay/morning-features.parquet"
    paths = (flat.SOURCE / "features.parquet", side)
    # Bind both source tables even when the adopted component loader did not read them.
    source_proof = flat.production._doc(
        flat.SOURCE / "registration.json", "registration_sha", pins
    )
    am_proof = flat.production._doc(
        side.with_name("morning-inputs.json"), "morning_sha", pins
    )
    flat._checked_file(paths[0], source_proof["sources"][str(paths[0])], pins)
    flat._checked_file(paths[1], am_proof["files"][paths[1].name]["sha256"], pins)
    card = pd.concat(
        [
            pd.read_parquet(
                p,
                columns=[*KEYS, *CARD],
                filters=[("track_code", "==", 1), ("race_date", ">=", "2022-01-01")],
            )
            for p in paths
        ],
        ignore_index=True,
    )
    card = flat._join(current.rows[KEYS], card, CARD)
    # The optional ordinal stream does not have a 2022 vintage. Leave that contrast unknown.
    for kind, values in (
        ("component", streams[1] - streams[0]),
        ("ordinal", streams[3] - base),
    ):
        for i, head in enumerate(("win", "top2", "top3")):
            card[f"{kind}_{head}_delta"] = np.r_[
                np.full(len(older.p), np.nan), values[:, i]
            ]
    return current, period, baseline, card, adopted, active


def _num(card, col):
    return pd.to_numeric(card[col], errors="coerce").to_numpy(float, na_value=np.nan)


def _feature(card, panel, name, baseline, indicators):
    names = HYPOTHESES[name]
    context_name = {
        "current_figure": "relative_idm_spread",
        "finish_progression": "form_surface_starts",
        "course_and_distance": "course_surface_count",
        "race_shape": "early_observed_share",
        "rest_and_workouts": "workout_available_share",
        "draw_weight_maturity": "distance",
        "lineage": "sire_surface_distance_support",
        "connections": "jockey_venue_surface_support",
        "volatility_and_novices": "last5_runs",
        "agreement_across_versions": "field_size",
    }[name]
    # Within-field percentile transforms limit the impact of scale drift and extreme readings.
    ranks = []
    for col in names:
        values = _num(card, col)
        valid = np.isfinite(values)
        n = np.add.reduceat(valid, panel.starts)[panel.races]
        rank = (
            pd.Series(values)
            .where(valid)
            .groupby(panel.races, sort=False)
            .rank()
            .to_numpy()
        )
        centered = np.where(valid, (2 * rank - n - 1) / np.maximum(n - 1, 1), 0)
        ranks.append(centered)
        if col in indicators:
            ranks.append(valid.astype(float) * 2 - 1)
    clean = np.column_stack(ranks)
    # Absolute support and baseline concentration alter the effect locally without changing the slot totals.
    context = _num(card, context_name)
    scale = {"distance": 1600, "field_size": 14}.get(context_name, 3.0)
    if context_name in {"workout_available_share", "early_observed_share"}:
        scale = 0.5
    bounded = np.tanh(np.nan_to_num(context, nan=scale) / scale - 1)
    strength = np.tanh(
        np.log(np.maximum(baseline[:, 0] * panel.sizes[panel.races], 1e-8))
    )
    enriched = np.column_stack(
        (clean, clean * bounded[:, None], clean * strength[:, None])
    )
    return clean, enriched


def _swaps(panel, baseline, x):
    """Construct linear, equal and opposite horse-pair swaps of locked rank slots."""
    mass = reference._mass(baseline).clip(min=0)
    width = x.shape[1]
    basis = np.zeros((len(x), 3, width * len(CHANNELS)))
    for size, rows in panel.rows_by_size.items():
        marks = x[rows]
        for index, (low, high) in enumerate(CHANNELS):
            usable = np.minimum(mass[rows, low], mass[rows, high])
            edge = np.minimum(usable[:, :, None], usable[:, None, :])
            swap = (edge.sum(axis=2)[..., None] * marks - edge @ marks) / (
                2 * (size - 1)
            )
            columns = slice(width * index, width * (index + 1))
            for head in range(low, high):
                basis[rows, head, columns] = swap
    return basis


def _terms(panel, base, basis):
    """Fit a joint local log-loss and Brier approximation, balanced across heads."""
    _, winner, top2, paid, paid_rows, depth = panel.labels
    win = base[winner, 0]
    transformed = basis[winner, 0] / win[:, None].clip(min=1e-12)
    denominator = len(win) * np.mean(-np.log(win.clip(min=1e-12)))
    gradient = -transformed.sum(axis=0) / denominator
    curvature = (transformed.T @ transformed) / denominator
    for probability, design, outcome in (
        (base[:, 1], basis[:, 1], top2),
        (base[paid_rows, depth], basis[paid_rows, depth], paid),
    ):
        error = probability - outcome
        scale = max(error @ error, 1e-12)
        gradient += (2 / scale) * (design.T @ error)
        curvature += (2 / scale) * (design.T @ design)
    return gradient / 3, curvature / 3


def _coefficients(gradient, curvature, ridge):
    coefficients = np.linalg.solve(curvature + ridge * np.eye(len(gradient)), -gradient)
    norm = np.abs(coefficients).sum()
    return coefficients * min(1.0, L1_LIMIT / max(norm, 1e-12))


def _loss(panel, probability):
    panel.check(probability)
    values = flat.comparison._vector_scores(panel, probability)
    return {
        name: float(values[name][0].sum() / values[name][1].sum()) for name in METRICS
    }


def _compare(panel, baseline, candidate):
    p, q = _loss(panel, baseline), _loss(panel, candidate)
    delta = {name: q[name] - p[name] for name in METRICS}
    return {
        "races": len(panel.days),
        "delta": delta,
        "all_three_improved": all(d < 0 for d in delta.values()),
        "mean_relative_change": float(
            np.mean([delta[name] / p[name] for name in METRICS])
        ),
    }


def _cycle(output, index, name, panel, period, baseline, card, previous, indicators):
    store = ArtifactStore((output / f"round-{index:02d}").resolve())
    sign = c.seal(
        {
            "round": index,
            "hypothesis": name,
            "features": HYPOTHESES[name],
            "missing_indicators": indicators,
            "ridges": RIDGES,
            "shares": SHARES,
            "initial_reference_sha": previous,
            "confirmation": ("2023", "2026", "morning"),
            "sample_reused": True,
        },
        "round_sha",
    )
    store.write_json("registration.json", sign)
    features = _feature(card, panel, name, baseline, indicators)
    day = panel.rows.race_date.to_numpy()
    slices = {}
    for anchor in ANCHORS:
        start = anchor.isoformat()
        stop = date(
            anchor.year + (anchor.month == 7), 1 if anchor.month == 7 else 7, 1
        ).isoformat()
        cutoff = (anchor - timedelta(days=LAG)).isoformat()
        learn = (day <= cutoff) & (period != "morning")
        goal = (day >= start) & (day < stop)
        train = flat.p.Panel(panel.rows.loc[learn])
        test = flat.p.Panel(panel.rows.loc[goal])
        c.require(str(train.days[-1]) <= cutoff, "TURF_GOAL_FUTURE_RESULT")
        slices[anchor.year, start] = (learn, goal, train, test)
    masks = {
        role: (
            np.isin(period, ("2024", "2025"))
            if role == "development"
            else period == role
        )
        for role in (*YEARS, "development")
    }
    panels = {role: flat.p.Panel(panel.rows.loc[mask]) for role, mask in masks.items()}
    recipes = [
        (feature, ridge, share)
        for feature in range(len(features))
        for ridge in RIDGES
        for share in SHARES
    ]
    tags = {
        triple: f"{'interactions' if triple[0] else 'percentiles'}-{triple[1]}-{triple[2]}"
        for triple in recipes
    }
    forecasts = {tag: baseline.copy() for tag in tags.values()}
    fits = {
        start: {"through": str(train.days[-1]), "past_races": len(train.days)}
        for (_, start), (_, _, train, _) in slices.items()
    }
    for family, design in enumerate(features):
        basis = _swaps(panel, baseline, design)
        # Predictions at each historical half-year anchor are recomputed using only preceding outcomes.
        for (_, start), (learn, goal, train, test) in slices.items():
            g, h = _terms(train, baseline[learn], basis[learn])
            test_basis = basis[goal]
            for ridge in RIDGES:
                weights = _coefficients(g, h, ridge)
                fits[start][f"{family}-{ridge}"] = weights.tolist()
                move = np.einsum("nkd,d->nk", test_basis, weights)
                for share in SHARES:
                    tag = tags[family, ridge, share]
                    probability = baseline[goal] + share * move
                    test.check(probability)
                    forecasts[tag][goal] = probability
    development = {}
    for tag, prediction in forecasts.items():
        development[tag] = {
            role: _compare(panels[role], baseline[masks[role]], prediction[masks[role]])
            for role in ("2024", "2025", "development")
        }
    eligible = [
        tag
        for tag in forecasts
        if all(q["all_three_improved"] for q in development[tag].values())
    ]

    def order(tag):
        return development[tag]["development"]["mean_relative_change"], tag

    finalists = sorted(eligible, key=order)[:1]
    diagnostic = finalists or [min(forecasts, key=order)]
    selection = c.seal(
        {
            "round_sha": sign["round_sha"],
            "nominees": finalists,
            "diagnostic": diagnostic,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    confirmed = {}
    for tag in diagnostic:
        confirmed[tag] = {}
        for role in ("2023", "2026", "morning"):
            pick = masks[role]
            confirmed[tag][role] = flat.comparison._summary(
                {
                    "cohort": reference._observe(
                        panels[role], forecasts[tag][pick], baseline[pick]
                    )
                },
                ("cohort",),
            )
    adopted = next(
        (
            tag
            for tag in finalists
            if all(x["all_three_improved"] for x in confirmed[tag].values())
        ),
        None,
    )
    target = period != "2022"
    written = store.write_parquet(
        "predictions.parquet",
        panel.rows.loc[target, KEYS].assign(
            period=period[target],
            **{
                f"{name}:{head}": prediction[target, i]
                for name, prediction in {
                    "baseline": baseline,
                    **{tag: forecasts[tag] for tag in diagnostic},
                }.items()
                for i, head in enumerate(HEADS)
            },
        ),
    )
    report = c.seal(
        {
            "round_sha": sign["round_sha"],
            "selection_sha": selection["selection_sha"],
            "development": development,
            "confirmation": confirmed,
            "anchor_fits": fits,
            "adopted_research_recipe": adopted,
            "predictions_sha": c.file_sha(written),
        },
        "report_sha",
    )
    store.write_json("report.json", report)
    print(
        index,
        name,
        len(forecasts),
        "recipes",
        "approved" if adopted else "no promotion",
        flush=True,
    )
    return report, baseline if adopted is None else forecasts[adopted]


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    warmup.run()
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, warmup.__file__, reference.__file__)
    }
    panel, period, baseline, card, adopted, active = _sources(pins)
    warm = card.loc[period == "2022"]
    schemas = {
        name: [col for col in columns if not np.isfinite(_num(warm, col)).all()]
        for name, columns in HYPOTHESES.items()
    }
    # Target-day prices are ignored by the card projection and by every learned transform.
    corrupted = card.assign(
        jra_win_odds=1000.0, jra_place_odds_low=29.0, jra_place_odds_high=90.0
    )
    for name in HYPOTHESES:
        actual = _feature(card, panel, name, baseline, schemas[name])
        modified = _feature(corrupted, panel, name, baseline, schemas[name])
        for first, second in zip(actual, modified, strict=True):
            np.testing.assert_array_equal(first, second)
    registration = c.seal(
        {
            "sources": pins,
            "source_training_sha": adopted["report_sha"],
            "serving_reference": active,
            "rounds": HYPOTHESES,
            "warmup_indicator_schemas": schemas,
            "lag": LAG,
            "anchor_policy": [d.isoformat() for d in ANCHORS],
            "channels": CHANNELS,
            "l1_limit": L1_LIMIT,
            "same_day_jra_odds_in_input": False,
            "target_price_mutation_invariant": True,
            "comparison_schedule": "2022 warm-up, 2024/25 development, frozen 2023/2026/archive and saved morning confirmation; evaluated previously",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    previous = adopted["report_sha"]
    rounds = []
    for index, name in enumerate(HYPOTHESES, 1):
        report, baseline = _cycle(
            store.root,
            index,
            name,
            panel,
            period,
            baseline,
            card,
            previous,
            schemas[name],
        )
        rounds.append(
            {
                "round": index,
                "hypothesis": name,
                "adopted_research_recipe": report["adopted_research_recipe"],
                "report_sha": report["report_sha"],
                "prior_training_sha": previous,
            }
        )
        if report["adopted_research_recipe"]:
            previous = report["report_sha"]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "rounds": rounds,
                "logical_last_training_sha": previous,
                "physical_deployment_changed": False,
                "populations": {
                    role: int(panel.rows.loc[period == role, "race_id"].nunique())
                    for role in YEARS
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(run(cli.parse_args().output), flush=True)
