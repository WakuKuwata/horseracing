"""Evaluate lagged course, distance and recent form residuals on the signed v8 turf route."""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_cross_surface_feature_transfer as transfer
from . import stable_dirt_draw_release as release
from . import stable_turf_feature_combinations as previous
from . import stable_v7_dirt_transfer_search as form

residual, probe = previous.residual, previous.probe
common, KEYS, METRICS = previous.common, previous.KEYS, previous.METRICS
ROOT, serving = release.ROOT, release.serving
SPLITS = ("2023", "2024", "2025", "2026", "morning")
TRAIN_SCOPES = ("all", "middle")
PENALTIES, SHARES = (0.06, 0.24), (0.25, 0.50)
FAMILIES = (
    "clock_workout",
    "local_clock",
    "local_form",
    "trajectory",
    "pace_setup",
    "local_clock_workout",
    "trajectory_workout",
    "local_full",
)
GATES = ("all", "short", "middle", "long", "middle_clock_workout_supported")


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def active_coefficients(report, pins):
    active_path = serving.dirt_draw_activation_path(ROOT)
    active = probe.roi._sealed(active_path, "active_sha")
    now = datetime.now(UTC)
    parent = serving.turf_identity_activation(ROOT, now=now)
    common.require(
        active["model_version"] == release.MODEL
        and serving.release_for(
            ROOT, date.fromisoformat(active["effective_date"]), now=now
        )
        == active
        and report["release_sha"]
        == parent["release_sha"]
        == active["turf_identity_release_sha"],
        "V8_TURF_RELEASE_BINDING",
    )
    manifest_path = release.release_path(ROOT)
    manifest = probe.roi._sealed(manifest_path, "release_sha")
    for path in (
        active_path,
        serving.turf_identity_activation_path(ROOT),
        serving.turf_identity_release_path(ROOT),
        manifest_path,
        *(manifest_path.with_name(name) for name in manifest["files"]),
        Path(release.__file__),
    ):
        pins[str(path)] = common.file_sha(path)
    return active, release.load(ROOT, active, parent)


def historical_source(pins):
    path = form.core.refine.RELEASE / "manifest.json"
    archive = probe.roi._sealed(path, "release_sha")
    raw = path.with_name("form.parquet")
    common.require(
        common.file_sha(raw) == archive["files"][raw.name], "V8_TURF_HISTORY_BINDING"
    )
    pins.update({str(path): common.file_sha(path), str(raw): common.file_sha(raw)})
    return archive, past_rows(pd.read_parquet(raw, columns=[*KEYS, *form.PAST]))


def past_rows(raw):
    turf = raw.loc[raw.track_code.eq(1)]
    meta = turf[["horse_id", "race_date", "race_id"]].assign(
        seen_on=pd.to_datetime(turf.race_date).astype("datetime64[us]"),
        venue=turf.race_id.str[4:6],
    )[["horse_id", "seen_on", "venue"]]
    common.require(
        not meta.duplicated(["horse_id", "seen_on"]).any(),
        "V8_TURF_MULTIPLE_PRIOR_STARTS",
    )
    return form._field_scores(turf).merge(
        meta, on=["horse_id", "seen_on"], validate="one_to_one"
    )


def morning_histories(panel, history, archive, pins):
    manifest_path = form.core.MORNING
    manifest = form.core.refine.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    pins[str(manifest_path)] = common.file_sha(manifest_path)
    histories, proofs, cached = {}, {}, {}
    for stamp in np.unique(panel.days):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        end = date.fromisoformat(stamp) - timedelta(days=form.ability.LAG)
        common.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "V8_TURF_MORNING_ARCHIVE_LATE",
        )
        members = form.deployed._recent(end, cutoff)
        for member in members:
            if member.source_id not in cached:
                current = form.deployed._result_fields(member)[0][[*KEYS, *form.PAST]]
                cached[member.source_id] = past_rows(current)
        histories[stamp] = pd.concat(
            [history, *(cached[m.source_id] for m in members)], ignore_index=True
        )
        proofs[stamp] = {
            "cutoff": cutoff.isoformat(),
            "last_eligible_race": end.isoformat(),
            "extra_formal_sed": [form.core.morning.reference(m) for m in members],
        }
    return histories, proofs


def weighted(runs, values, weight, nrows):
    result = {}
    index = runs.row.to_numpy(dtype=int)
    for name in values:
        value = runs[name].to_numpy(dtype=float, na_value=np.nan)
        mask = np.isfinite(value)
        n = np.bincount(index[mask], weights=weight[mask], minlength=nrows)
        total = np.bincount(
            index[mask], weights=weight[mask] * value[mask], minlength=nrows
        )
        result[name] = np.divide(total, n, out=np.full(nrows, np.nan), where=n > 0)
    return pd.DataFrame(result)


def local_form(cards, history):
    targets = cards[["race_date", "race_id", "horse_id", "distance"]].reset_index(
        drop=True
    )
    targets = targets.assign(
        row=np.arange(len(targets)),
        target_day=pd.to_datetime(targets.race_date),
        target_venue=targets.race_id.str[4:6],
    )
    runs = targets.merge(
        history, on="horse_id", how="inner", suffixes=("_target", "_past")
    )
    runs = runs.loc[runs.target_day.ge(runs.effective_on)].copy()
    distance = (runs.distance_target - runs.distance_past).abs().to_numpy(dtype=float)
    age = (runs.target_day - runs.seen_on).dt.days.to_numpy(dtype=float)
    common.require((age >= form.ability.LAG).all(), "V8_TURF_FUTURE_FORM")
    recent = np.exp(-age / 115)
    local = recent * np.exp(-distance / 450)
    course = local * (1 + runs.target_venue.eq(runs.venue).to_numpy(dtype=bool))
    short = (age <= 75) * np.exp(-distance / 700)
    older = ((age > 75) & (age <= 365)) * np.exp(-distance / 700)
    n = len(targets)
    local_scores = weighted(runs, form.PAST_SCORES, local, n).add_prefix("local_")
    course_scores = weighted(runs, ("clock", "finish"), course, n).add_prefix("course_")
    before = weighted(runs, ("clock", "finish", "late"), older, n)
    after = weighted(runs, ("clock", "finish", "late"), short, n)
    delta = (after - before).add_prefix("change_")
    index = runs.row.to_numpy(dtype=int)
    count = np.bincount(index[(age <= 365) & (distance <= 450)], minlength=n)
    return pd.concat([local_scores, course_scores, delta], axis=1).assign(
        near_starts=np.log1p(count)
    )


def structures(panel, cards, feature_rows, prior):
    frame = panel.rows[KEYS].merge(cards, on=KEYS, how="inner", validate="one_to_one")
    common.require(
        len(frame) == len(panel.rows) and frame.track_code.eq(1).all(),
        "V8_TURF_CARD_MATCH",
    )
    history = (
        pd.concat(
            [
                local_form(part, prior[stamp]).set_axis(part.index)
                for stamp, part in frame.groupby("race_date", sort=True)
            ]
        ).reindex(frame.index)
        if isinstance(prior, dict)
        else local_form(frame, prior)
    )
    base = residual._design(panel, feature_rows)
    normalize = lambda data: form._standardize(data, panel)  # noqa: E731
    local = normalize(
        history[
            [
                "local_clock",
                "course_clock",
                "local_finish",
                "course_finish",
                "near_starts",
            ]
        ]
    )
    pace = normalize(history[["local_early", "local_late", "local_position_gain"]])
    trajectory = normalize(
        history[["change_clock", "change_finish", "change_late", "near_starts"]]
    )
    known_early = history.local_early.notna().to_numpy()
    used = np.maximum(np.add.reduceat(known_early, panel.starts), 1)
    pressure = (
        np.add.reduceat(history.local_early.lt(0.25).to_numpy(), panel.starts) / used
    )
    pressure = np.repeat(pressure - 0.25, panel.sizes)
    pace_setup = np.column_stack(
        [pace, pace[:, 1] * pressure, pace[:, 2] * pressure, pace[:, 0] * pressure]
    )
    clock_workout = np.column_stack(
        [
            base["speed"],
            base["workout"],
            normalize(pd.DataFrame(base["speed"][:, 1] * base["workout"][:, 0])),
        ]
    )
    matrices = {
        "clock_workout": clock_workout,
        "local_clock": local[:, [0, 1, 4]],
        "local_form": local,
        "trajectory": trajectory,
        "pace_setup": pace_setup,
        "local_clock_workout": np.column_stack(
            [
                local[:, [0, 1, 4]],
                base["workout"],
                normalize(pd.DataFrame(local[:, 0] * base["workout"][:, 0])),
            ]
        ),
        "trajectory_workout": np.column_stack(
            [
                trajectory,
                base["workout"],
                normalize(pd.DataFrame(trajectory[:, 0] * base["workout"][:, 0])),
            ]
        ),
        "local_full": np.column_stack([local, trajectory, pace_setup, base["workout"]]),
    }
    distance = frame.distance.to_numpy(dtype=int)
    common.require(
        (distance > 0).all()
        and np.array_equal(distance, np.repeat(distance[panel.starts], panel.sizes)),
        "V8_TURF_RACE_DISTANCE",
    )
    band = distance[panel.starts]
    confirmed = frame[KEYS].merge(
        feature_rows[[*KEYS, "workout_relative_index"]], on=KEYS, validate="one_to_one"
    )
    available = history.local_clock.notna() & confirmed.workout_relative_index.notna()
    covered = np.add.reduceat(available.to_numpy(dtype=int), panel.starts) / panel.sizes
    gates = {
        "all": np.ones(len(band), bool),
        "short": band <= 1400,
        "middle": (band > 1400) & (band <= 2000),
        "long": band > 2000,
    }
    gates["middle_clock_workout_supported"] = gates["middle"] & (covered >= 2 / 3)
    return (
        frame,
        matrices,
        gates,
        {name: int(n) for name, n in history.notna().sum().items()},
    )


def read_cards(pins):
    history, morning = (
        probe.forecast.dirt.t.HISTORY,
        probe.forecast.c.REPLAY.with_name("morning-features.parquet"),
    )
    columns = [*KEYS, "distance", "track_code", *release.FEATURES]
    return {
        stamp: pd.read_parquet(path, columns=columns)
        for stamp, path in (("historical", history), ("morning", morning))
        if str(path) in pins and common.file_sha(path) == pins[str(path)]
    }


def summarize(panel, values, gate=None, intervals=False):
    mask = np.ones(len(panel.days), dtype=bool) if gate is None else gate
    actual = previous.subset(
        probe.accuracy._events(panel.rows, values, panel.labels), mask
    )
    control = previous.subset(panel.base, mask)
    scores, baseline = previous.summarize(actual), previous.summarize(control)
    delta = {m: scores[m] - baseline[m] for m in METRICS}
    days = panel.days[mask]
    bounds = None
    if intervals and len(np.unique(days)) >= 5:
        ci = probe.accuracy._day_bounds(actual, control, days)
        bounds = {m: ci[m] for m in METRICS}
    return {
        "fields": len(days),
        "days": len(np.unique(days)),
        "loss": scores,
        "baseline": baseline,
        "delta_vs_v8": delta,
        "paired_day95": bounds,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    features, pins = residual._feature_inputs()
    report_path = probe.INPUT / "report.json"
    report = probe.roi._sealed(report_path, "report_sha")
    registration_path = probe.INPUT / "registration.json"
    registered = probe.roi._sealed(registration_path, "registration_sha")
    common.require(
        report["registration_sha"] == registered["registration_sha"]
        and registered["market_prices_at_target_used"] is False,
        "V8_TURF_ODDS_PRESENT",
    )
    active, coefficient = active_coefficients(report, pins)
    for path in (
        Path(__file__),
        Path(form.__file__),
        Path(previous.__file__),
        Path(residual.__file__),
        Path(transfer.__file__),
        Path(probe.__file__),
        report_path,
        registration_path,
    ):
        pins[str(path)] = common.file_sha(path)
    for split in SPLITS:
        path = probe.roi._pinned(probe.INPUT, report, f"{split}/forecasts.parquet")
        pins[str(path)] = common.file_sha(path)
    archive, history = historical_source(pins)
    panels = {
        split: panel
        for (surface, split), panel in probe._prepared()
        if surface == "turf"
    }
    morning, proofs = morning_histories(panels["morning"], history, archive, pins)
    cards = read_cards(pins)
    rules = [
        dict(family=f, fit_scope=scope, penalty=p, gate=g, share=s)
        for f, scope, p, g, s in product(
            FAMILIES, TRAIN_SCOPES, PENALTIES, GATES, SHARES
        )
        if scope != "middle" or g in ("middle", "middle_clock_workout_supported")
    ]
    lookup = {common.digest(rule): rule for rule in rules}
    spec = common.seal(
        {
            "adoption_release_sha": active["release_sha"],
            "v7_parent_sha": active["turf_identity_release_sha"],
            "v7_replay_report_sha": report["report_sha"],
            "pins": pins,
            "rules": lookup,
            "fit": "2023 only, pooled turf or 1401–2000m turf",
            "select": "2024 only, minimum worst relative three-loss change then sum; one leader per family",
            "holdout": ["2025", "2026", "morning"],
            "previously_examined_holdout_cohorts": True,
            "uses_target_actual_win_or_place_odds": False,
            "source_form": "Signed archive of official preceding results, lagged seven days. Saved mornings may add only formal editions available at the captured cutoff.",
            "morning_receipts": proofs,
        },
        "registration_sha",
    )
    store.write_json("registration.json", spec)
    designs, gates, coverage, baselines = {}, {}, {}, {}
    for split, panel in panels.items():
        key = "morning" if split == "morning" else "historical"
        frame, designs[split], gates[split], coverage[split] = structures(
            panel, cards[key], features[key], morning if key == "morning" else history
        )
        evaluated = release.apply(frame, panel.sizes, panel.p, coefficient)
        common.require(np.array_equal(evaluated, panel.p), "V8_TURF_V7_NOT_EXACT")
        baselines[split] = {
            "runners": len(panel.p),
            "fields": len(panel.starts),
            "forecast_sha": digest(evaluated),
        }
        print(f"{split}: {len(panel.starts)} turf fields, signed v8 parity", flush=True)

    training = panels["2023"]
    fit_scopes = {"all": (training, np.ones(len(training.p), bool))}
    eligible = gates["2023"]["middle"][training.races]
    fit_scopes["middle"] = probe.Panel(training.rows.loc[eligible]), eligible
    fits = {
        (f, scope, p): residual._fit(panel, designs["2023"][f][mask], p)
        for scope, (panel, mask) in fit_scopes.items()
        for f, p in product(FAMILIES, PENALTIES)
    }

    def predictions(split, keys):
        panel = panels[split]
        balanced = {}
        for key in keys:
            rule = lookup[key]
            fit = rule["family"], rule["fit_scope"], rule["penalty"]
            if fit not in balanced:
                balanced[fit] = (
                    panel._balanced(designs[split][fit[0]] @ fits[fit]) - panel.p
                )
            movement = np.where(
                gates[split][rule["gate"]][panel.races, None], balanced[fit], 0
            )
            p = panel.p + rule["share"] * movement
            panel.check(p)
            yield key, p

    dev = panels["2024"]
    board = {}
    for key, values in predictions("2024", lookup):
        board[key] = summarize(dev, values)

    def rank(key):
        value = board[key]
        relative = [value["delta_vs_v8"][m] / value["baseline"][m] for m in METRICS]
        return max(relative), sum(relative), key

    selected = {
        family: min(
            (key for key, rule in lookup.items() if rule["family"] == family), key=rank
        )
        for family in FAMILIES
    }
    control = common.digest(
        dict(
            family="clock_workout",
            fit_scope="all",
            penalty=0.24,
            gate="all",
            share=0.25,
        )
    )
    selection = common.seal(
        {
            "registration_sha": spec["registration_sha"],
            "selected": selected,
            "prior_clock_workout_control": control,
            "development": board,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    frozen = sorted(set(selected.values()) | {control})
    reports = {}
    for split in spec["holdout"]:
        panel = panels[split]
        reports[split] = {
            key: {
                **summarize(panel, values, intervals=True),
                "gate_fields": int(gates[split][lookup[key]["gate"]].sum()),
                "by_distance": {
                    name: summarize(panel, values, gate, intervals=True)
                    for name, gate in gates[split].items()
                    if name in ("short", "middle", "long") and gate.any()
                },
                "forecast_sha": digest(values),
            }
            for key, values in predictions(split, frozen)
        }
    passing = [
        key
        for key in frozen
        if all(
            all(d < 0 for d in report[key]["delta_vs_v8"].values())
            for report in reports.values()
        )
    ]
    weights = store.write_json(
        "coefficients.json",
        [
            dict(family=f, fit_scope=s, penalty=p, values=x.tolist())
            for (f, s, p), x in fits.items()
        ],
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": spec["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "coefficients_sha": common.file_sha(weights),
                "trial_count": len(lookup),
                "fit_count": len(fits),
                "baseline_parity": baselines,
                "observed_feature_counts": coverage,
                "pass_all_heads_in_every_confirmation": passing,
                "reports": reports,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
