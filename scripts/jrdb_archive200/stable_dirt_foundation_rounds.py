"""Run ten chronological dirt foundation experiments against the latest qualified recipe."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_finish_margin_2023_replay as earlier
from . import stable_dirt_finish_margin_study as margin
from . import stable_dirt_production_training as adopted

c, flat, train, scores = margin.c, margin.flat, margin.train, margin.scores
OUT = margin.OUT.with_name("stable-dirt-foundation-rounds-20261203-v1")
YEARS = ("2023", "2024", "2025", "2026")
DEV = ("2024", "2025")
CONFIRM = ("2023", "2026", "morning")
WEIGHTS = (0.05, 0.15, 0.30, 0.50)
REFERENCE = "vs_halfyear_foundation"
HEADS = ("winner_nll", "top2_brier", "place_brier")
ROUNDS = (
    ("field_concentration", "relative_idm_spread", "center", (0.22, 0.08, 0.04), 48),
    ("pace_disagreement", "early_pressure", "center", (0.12, 0.25, 0.30), 48),
    ("workout_coverage", "workout_available_share", "high", (0.20, 0.18, 0.25), 48),
    ("distance_change", "form_last_distance_gap", "low", (0.19, 0.22, 0.18), 48),
    ("surface_transition", "form_last_same_surface", "low", (0.18, 0.26, 0.24), 48),
    ("debut_uncertainty", "form_surface_starts", "low", (0.24, 0.17, 0.12), 48),
    ("closing_speed", "late_speed_vs_field", "center", (0.10, 0.24, 0.25), 48),
    ("rest_interaction", "previous_days_ago", "center", (0.20, 0.13, 0.23), 48),
    (
        "historical_clock_dispersion",
        "past_field_clock_spread_300d",
        "high",
        (0.19, 0.21, 0.25),
        48,
    ),
    ("field_size_and_payout_depth", "field_size", "low", (0.06, 0.10, 0.37), 48),
)


def _objective(rows, proposal):
    _, field, direction, amplitudes, _ = proposal
    ranker = flat.refinement.rank
    ranks, counts, starts, stages = ranker._stage_layout(rows)
    feature = pd.to_numeric(rows[field], errors="coerce").to_numpy(
        float, na_value=np.nan
    )
    present = np.isfinite(feature)
    available = np.add.reduceat(present, starts)
    measure = np.add.reduceat(np.where(present, feature, 0), starts) / np.maximum(
        available, 1
    )
    if direction == "center" and field == "late_speed_vs_field":
        # The signed relative values average to zero. Their dispersion measures disagreement.
        measure = np.add.reduceat(
            np.where(present, abs(feature), 0), starts
        ) / np.maximum(available, 1)
    central = np.quantile(measure[available > 0], [0.20, 0.80])
    span = max(float(central[1] - central[0]), 1e-9)
    context = np.clip(2 * (measure - central[0]) / span - 1, -1, 1)
    if direction == "low":
        context = -context
    elif direction == "center":
        context = 1 - 2 * abs(context)
    context = np.repeat(np.where(available, context, 0), counts)
    stages = tuple(
        (risk, target, (1 + strength * context) / 3)
        for (risk, target), strength in zip(stages, amplitudes, strict=True)
    )

    def objective(raw, dataset):
        c.require(np.array_equal(ranks, dataset.get_label()), "DIRT_ROUNDS_LABEL_ORDER")
        grad, hess = np.zeros_like(raw), np.zeros_like(raw)
        for risk, actual, weight in stages:
            probability = ranker._stage_prob(raw, risk, counts, starts)
            grad += weight * (probability - actual)
            hess += weight * probability * (1 - probability)
        return grad, np.maximum(hess, ranker.race.PROFILE["hessian_floor"])

    return ranks, objective


def _baseline(rows, panels, rules, pins):
    main, old = adopted._proof(pins, train.policy())
    artifact = train.OUTPUT / adopted.FIRST / adopted.policy()["id"]
    registered = flat.production._doc(artifact / "report.json", "report_sha", pins)
    for file, checksum in registered["files"].items():
        flat._checked_file(artifact / file, checksum, pins)
    name = adopted.CASE
    archive = pd.read_parquet(earlier.OUT / f"{name}.parquet")
    future = pd.read_parquet(margin.OUT / f"predictions/{name}-archive.parquet")
    morning = pd.read_parquet(margin.OUT / f"predictions/{name}-morning.parquet")
    frames = [archive, future]
    for year in DEV:
        for bounds in rules[year]:
            anchor = bounds["anchor"]
            test = rows.loc[
                rows.race_date.ge(anchor)
                & rows.race_date.lt(bounds["next_anchor"])
                & rows.track_code.eq(2)
            ]
            base, base_spec = margin.prior.reference._lookup(pins, anchor)
            specialized = {
                Path(k).name: flat._checked_file(margin.OUT / k, s, pins)
                for k, s in main["fits"][anchor][adopted.MARGIN].items()
            }
            models = {
                adopted.CONTROL: (base, base_spec),
                adopted.MARGIN: (
                    margin.lgb.Booster(model_file=str(specialized["model.txt"])),
                    c.read(specialized["model-inputs.json"]),
                ),
            }
            frames.append(adopted._predict_blend(test, models, 2))
    incumbent = pd.concat(frames, ignore_index=True), morning
    for role, panel in panels.items():
        forecast = incumbent[int(role == "morning")]
        panel.check(
            flat._join(panel.rows[flat.KEYS], forecast, flat.HEADS)[
                flat.HEADS
            ].to_numpy(float)
        )
    return incumbent, registered["report_sha"], main["report_sha"], old["report_sha"]


def _fit(proposal, years, schedule, rules, rows, saved, contract, store, index):
    record, predictions = {}, []
    for year in years:
        for bounds in rules[year]:
            anchor = bounds["anchor"]
            learn, tune = train._split(
                rows, "flat", bounds, schedule, rows.race_date.max()
            )
            section = rows.loc[
                rows.race_date.ge(anchor)
                & rows.race_date.lt(bounds["next_anchor"])
                & rows.track_code.eq(2)
            ]
            capture = saved.loc[
                saved.race_date.ge(anchor)
                & saved.race_date.lt(bounds["next_anchor"])
                & saved.track_code.eq(2)
            ]
            model, inputs = train._fit_flat(
                learn,
                tune,
                contract,
                date.fromisoformat(anchor),
                objective=_objective(learn, proposal),
            )
            c.require(
                model.current_iteration() == proposal[-1], "DIRT_ROUNDS_TREE_COUNT"
            )
            path = f"round-{index:02d}/fits/{anchor}"
            files = (
                store.write_bytes(
                    f"{path}/model.txt", model.model_to_string().encode()
                ),
                store.write_json(f"{path}/model-inputs.json", inputs),
            )
            record[anchor] = {
                "files": {str(f.relative_to(store.root)): c.file_sha(f) for f in files},
                "trained_through": learn.race_date.max(),
                "calibrated_through": tune.race_date.max(),
            }
            replay = flat._predict(model, capture, inputs) if len(capture) else None
            if replay is not None:
                prices = train.hurdle.baseline.deployed.PRICE_MUTATION
                pd.testing.assert_frame_equal(
                    replay,
                    flat._predict(model, capture.assign(**prices), inputs),
                    check_exact=True,
                )
            predictions.append(
                {"child": (flat._predict(model, section, inputs), replay)}
            )
            print(index, proposal[0], anchor, flush=True)
    return scores._combine(predictions)["child"], record


def _evaluate(panels, base, child, weights):
    forecasts, summary = {}, {}
    for weight in weights:
        vectors, events = [], {}
        for role, panel in panels.items():
            i = int(role == "morning")
            old = flat._join(panel.rows[flat.KEYS], base[i], flat.HEADS)[
                flat.HEADS
            ].to_numpy(float)
            patch = flat._join(panel.rows[flat.KEYS], child[i], flat.HEADS)[
                flat.HEADS
            ].to_numpy(float)
            new = (1 - weight) * old + weight * patch
            panel.check(new)
            vectors.append(
                (
                    role,
                    panel.rows[flat.KEYS].assign(
                        **dict(zip(flat.HEADS, new.T, strict=True))
                    ),
                )
            )
            events[role] = (
                flat.comparison._vector_scores(panel, old),
                flat.comparison._vector_scores(panel, new),
                panel.days,
            )
        summary[weight] = {
            role: flat.comparison._summary(events, [role]) for role in events
        }
        if tuple(events) == DEV:
            summary[weight]["pooled"] = flat.comparison._summary(events, DEV)
        forecasts[weight] = dict(vectors)
    return forecasts, summary


def _pick(summary, dev):
    return sorted(
        (
            w
            for w, data in summary.items()
            if all(part["all_three_improved"] for part in data.values())
        ),
        key=lambda w: (dev[w]["pooled"]["delta"][HEADS[0]], w),
    )


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, train.__file__, train.CONFIG, adopted.__file__)
    }
    rows, saved, numeric, cats, controls, _, receipts, limit = margin.prior._source(
        pins
    )
    schedule = train.policy()
    rules = {
        year: [train.period(date(int(year), month, 1), schedule) for month in (1, 7)]
        for year in YEARS
    }
    panels = scores._panels(controls, (*YEARS, "morning"))["dirt"]
    incumbent, foundation, report, early = _baseline(rows, panels, rules, pins)
    c.require(
        set(field for _, field, *_ in ROUNDS) <= set(numeric), "DIRT_ROUNDS_FEATURES"
    )
    origin = c.seal(
        {
            "sources": pins,
            "rounds": ROUNDS,
            "blend_weights": WEIGHTS,
            "rules": rules,
            "baseline": foundation,
            "research_report": report,
            "earlier_report": early,
            "saved_morning": receipts,
            "archive_limit": limit,
            "same_day_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", origin)
    state, history = foundation, []
    for index, proposal in enumerate(ROUNDS, 1):
        phase = f"round-{index:02d}"
        trial = c.seal(
            {
                "root": origin["registration_sha"],
                "round": index,
                "recipe": proposal,
                "baseline": state,
            },
            "registration_sha",
        )
        store.write_json(f"{phase}/registration.json", trial)
        contract = {
            "numeric": numeric,
            "categorical": cats,
            "recipe": {
                **flat.refinement.PROFILES["deep"],
                **schedule["flat_recipe"]["tree_overrides"],
                "trees": proposal[-1],
            },
        }
        development, fits = _fit(
            proposal, DEV, schedule, rules, rows, saved, contract, store, index
        )
        dev_vectors, dev = _evaluate(
            {key: panels[key] for key in DEV}, incumbent, development, WEIGHTS
        )
        shortlist = _pick(dev, dev)
        selection = c.seal(
            {"parent": trial["registration_sha"], "shortlist": shortlist},
            "selection_sha",
        )
        store.write_json(f"{phase}/selection.json", selection)
        confirmation, accepted, checksums = {}, None, {}
        if shortlist:
            holdout, extra = _fit(
                proposal,
                ("2023", "2026"),
                schedule,
                rules,
                rows,
                saved,
                contract,
                store,
                index,
            )
            fits.update(extra)
            confirmed, confirmation = _evaluate(
                {key: panels[key] for key in CONFIRM}, incumbent, holdout, shortlist
            )
            if winners := _pick(confirmation, dev):
                accepted = winners[0]
                value = {**dev_vectors[accepted], **confirmed[accepted]}
                incumbent = (
                    pd.concat([value[k] for k in YEARS], ignore_index=True),
                    value["morning"],
                )
                for role, frame in zip(("archive", "morning"), incumbent, strict=True):
                    file = store.write_parquet(f"{phase}/adopted-{role}.parquet", frame)
                    checksums[str(file.relative_to(store.root))] = c.file_sha(file)
        result = c.seal(
            {
                "round": index,
                "registration_sha": trial["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "base_before": state,
                "development": {str(w): result for w, result in dev.items()},
                "confirmation": {str(w): result for w, result in confirmation.items()},
                "selected_weight": accepted,
                "fits": fits,
                "predictions": checksums,
            },
            "report_sha",
        )
        file = store.write_json(f"{phase}/report.json", result)
        if accepted is not None:
            state = result["report_sha"]
        history.append(
            {
                "round": index,
                "result": c.file_sha(file),
                "adopted_weight": accepted,
                "baseline_after": state,
            }
        )
        print(
            "DONE",
            index,
            proposal[0],
            "shortlist",
            shortlist,
            "adopted",
            accepted,
            flush=True,
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": origin["registration_sha"],
                "rounds": history,
                "latest_baseline": state,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
