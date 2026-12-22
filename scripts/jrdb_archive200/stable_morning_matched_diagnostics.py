"""Compare current release losses on saved morning and comparable archive fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_conditional_reliability as obstacle_data
from . import stable_v12_expanded_morning as expanded
from . import stable_v12_v4_depth_calibration as reference

p, c, audit = reference.probe, reference.common, reference.audit
KEYS, METRICS = p.KEYS, (*p.METRICS, "runner_win_brier")
ARCHIVE = ("2025", "2026")
FLAT_COLUMNS = (
    "venue_code",
    "joken_code",
    "distance",
    "cyb_workout_index",
    "cyb_finish_index",
    "form_first3f_frac_last",
    "form_early_pos_frac_last",
    "form_surface_starts",
)
JUMP_COLUMNS = (
    "venue",
    "open_race",
    "distance",
    "jump_starts",
    "flat_starts",
)
STAGES = ("venue_distance", "field_class", "input_coverage")
NEIGHBORS = 8
CALIPERS = {
    "turf": {"trip": 200, "heads": 2, "coverage": (0.20, 0.25, 0.20)},
    "dirt": {"trip": 200, "heads": 2, "coverage": (0.20, 0.25, 0.20)},
    "obstacle": {"trip": 350, "heads": 2, "coverage": (0.25, 0.25, 0.20)},
}


def _flat_meta(pins):
    archive_path = p.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(archive_path) == pins[str(archive_path)], "MATCHED_ARCHIVE_BYTES"
    )
    replay = audit._sealed(p.forecast.c.REPLAY, "morning_sha", pins)
    morning_path = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    requirement = replay["files"][morning_path.name]
    c.require(
        requirement["sha256"] == c.file_sha(morning_path),
        "MATCHED_MORNING_REPLAY_BYTES",
    )
    pins[str(morning_path)] = requirement["sha256"]
    return (
        pd.read_parquet(
            archive_path,
            columns=[*KEYS, *FLAT_COLUMNS],
            filters=[("race_date", ">=", "2025-01-01")],
        ),
        pd.read_parquet(morning_path, columns=[*KEYS, *FLAT_COLUMNS]),
    )


def _jump_meta(pins):
    folder = obstacle_data.DATA
    manifest = audit._sealed(folder / "manifest.json", "manifest_sha", pins)
    paths = [
        obstacle_data.baseline._manifest_file(folder, manifest, x)
        for x in ("features.parquet", "morning-features.parquet")
    ]
    for path in paths:
        pins[str(path)] = c.file_sha(path)
    return tuple(
        pd.read_parquet(path, columns=[*KEYS, *JUMP_COLUMNS]) for path in paths
    )


def _field_frame(panel, meta, surface):
    aligned = panel.rows[KEYS].merge(meta, on=KEYS, how="left", validate="one_to_one")
    pd.testing.assert_frame_equal(
        panel.rows[KEYS],
        aligned[KEYS],
        check_dtype=False,
        check_exact=True,
    )
    venue_key = "venue" if surface == "obstacle" else "venue_code"
    c.require(
        aligned[venue_key].notna().all() and aligned.distance.gt(0).all(),
        "MATCHED_NATIVE_METADATA",
    )
    venue = pd.to_numeric(aligned[venue_key]).to_numpy(int)
    distance = aligned.distance.to_numpy(int)
    if surface == "obstacle":
        values = [
            aligned.jump_starts.gt(0).fillna(False),
            aligned.jump_starts.ge(3).fillna(False),
            aligned.flat_starts.gt(0).fillna(False),
        ]
        categories = np.where(aligned.open_race.fillna(False), "open", "novice")
        names = ("hurdle_history", "three_or_more_hurdle_starts", "flat_history")
    else:
        values = [
            aligned[["cyb_workout_index", "cyb_finish_index"]].notna().any(axis=1),
            aligned.form_surface_starts.gt(0).fillna(False)
            & aligned.form_first3f_frac_last.notna(),
            aligned.form_early_pos_frac_last.notna(),
        ]
        categories = (
            aligned.joken_code.astype("string")
            .str.strip()
            .fillna("unknown")
            .to_numpy(str)
        )
        names = (
            "workout_cyb",
            "same_surface_history_and_early_clock",
            "early_position",
        )
    coverage = np.column_stack(
        [
            np.add.reduceat(col.to_numpy(float), panel.starts) / panel.sizes
            for col in values
        ]
    )
    for val in (venue, distance, categories):
        np.testing.assert_array_equal(val, val[panel.starts][panel.races])
    first = panel.rows.iloc[panel.starts][KEYS[:2]].reset_index(drop=True)
    features = first.assign(
        venue=venue[panel.starts],
        distance=distance[panel.starts],
        race_class=categories[panel.starts],
        field_size=panel.sizes,
    )
    for i, name in enumerate(names):
        features[name] = coverage[:, i]
    features["day_of_year"] = pd.to_datetime(features.race_date).dt.dayofyear
    return features, names


def _distance(saved, history, names, surface):
    bounds = CALIPERS[surface]
    rows, candidates = [], []
    disc = history[list(names)].to_numpy(float)
    for i, field in enumerate(saved.itertuples(index=False)):
        gap = np.abs(history.distance.to_numpy(int) - field.distance)
        count = np.abs(history.field_size.to_numpy(int) - field.field_size)
        shift = np.abs(history.day_of_year.to_numpy(int) - field.day_of_year)
        season = np.minimum(shift, 366 - shift)
        cover = np.abs(disc - np.asarray([getattr(field, k) for k in names]))
        geometry = history.venue.eq(field.venue).to_numpy(bool) & (
            gap <= bounds["trip"]
        )
        body = (
            geometry
            & (count <= bounds["heads"])
            & history.race_class.eq(field.race_class).to_numpy(bool)
        )
        observed = body & (cover <= np.asarray(bounds["coverage"])).all(axis=1)
        profiles = (
            (geometry, gap / bounds["trip"] + season / 90.0),
            (body, gap / bounds["trip"] + season / 90.0 + count / bounds["heads"]),
            (
                observed,
                gap / bounds["trip"]
                + season / 90.0
                + count / bounds["heads"]
                + cover.sum(axis=1),
            ),
        )
        for name, (eligible, cost) in zip(STAGES, profiles, strict=True):
            chosen = np.flatnonzero(eligible)
            candidates.append(
                {"stage": name, "saved_index": i, "eligible_historical": len(chosen)}
            )
            least = chosen[np.argsort(cost[chosen], kind="stable")[:NEIGHBORS]]
            for j in least:
                row = history.iloc[j]
                rows.append(
                    {
                        "surface": surface,
                        "stage": name,
                        "saved_index": i,
                        "historical_index": int(j),
                        "saved_date": field.race_date,
                        "saved_race_id": field.race_id,
                        "historical_date": row.race_date,
                        "historical_race_id": row.race_id,
                        "cost": float(cost[j]),
                        "weight": 1.0 / len(least),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(candidates)


def _events(panel):
    truth = panel.rows.win.to_numpy(float)
    numbers = np.add.reduceat(np.square(panel.p[:, 0] - truth), panel.starts)
    events = {m: panel.base[m] for m in p.METRICS}
    events["runner_win_brier"] = numbers, panel.sizes
    return events


def _difference(saved, archive):
    return np.asarray(saved[0]) - np.asarray(archive[0]) * np.asarray(
        saved[1]
    ) / np.asarray(archive[1])


def _paired_day(values, denom, dates):
    if len(np.unique(dates)) < 2:
        return None
    _, groups = np.unique(dates, return_inverse=True)
    counts = np.bincount(groups, weights=denom)
    sums = np.bincount(groups, weights=values)
    picks = np.random.default_rng(20261202).integers(
        len(counts), size=(6000, len(counts))
    )
    denominator = counts[picks].sum(axis=1)
    valid = denominator > 0
    return (
        np.quantile(
            sums[picks].sum(axis=1)[valid] / denominator[valid], [0.025, 0.975]
        ).tolist()
        if valid.any()
        else None
    )


def _diagnostic(matches, candidates, morning, history, features, ref, names):
    result = {}
    for stage, section in matches.groupby("stage", sort=False):
        indices = section.saved_index.unique()
        s, h = section.saved_index.to_numpy(int), section.historical_index.to_numpy(int)
        w = section.weight.to_numpy(float)
        stage_n = len(morning.sizes)
        estimates = {}
        for metric in METRICS:
            n, count = (np.asarray(z, float) for z in _events(morning)[metric])
            ref_n, ref_d = (np.asarray(z, float) for z in _events(history)[metric])
            historical_n = np.bincount(s, weights=w * ref_n[h], minlength=stage_n)[
                indices
            ]
            historical_d = np.bincount(s, weights=w * ref_d[h], minlength=stage_n)[
                indices
            ]
            eligible = (historical_d > 0) & (count[indices] > 0)
            pos = indices[eligible]
            if not len(pos):
                continue
            counts = count[pos]
            diff = _difference(
                (n[pos], counts), (historical_n[eligible], historical_d[eligible])
            )
            estimates[metric] = {
                "saved": float(n[pos].sum() / counts.sum()),
                "matched_archive": float((n[pos] - diff).sum() / counts.sum()),
                "saved_minus_matched": float(diff.sum() / counts.sum()),
                "conditional_saved_day95": _paired_day(diff, counts, morning.days[pos]),
                "eligible_saved_races": len(pos),
            }
        coverage_gap = {
            key: float(
                features[key].to_numpy(float)[indices].mean()
                - np.dot(w, ref[key].to_numpy(float)[h]) / len(indices)
            )
            for key in names
        }
        count = candidates.loc[candidates.stage.eq(stage), "eligible_historical"]
        result[stage] = {
            "saved_matched": len(indices),
            "saved_unmatched": len(morning.sizes) - len(indices),
            "saved_days": len(np.unique(morning.days[indices])),
            "unique_historical_races": int(section.historical_index.nunique()),
            "potential_matches_median": float(count.median()),
            "coverage_gap": coverage_gap,
            "baseline_loss_gap": estimates,
        }
    return result


def _overview(panel, fields, names):
    return {
        "days": len(np.unique(panel.days)),
        "races": len(panel.sizes),
        "venues": {str(k): int(v) for k, v in fields.venue.value_counts().items()},
        "classes": {
            str(k): int(v) for k, v in fields.race_class.value_counts().items()
        },
        "input_coverage_mean_by_race": {k: float(fields[k].mean()) for k in names},
        "metrics": {
            k: float(n.sum() / d.sum()) for k, (n, d) in _events(panel).items()
        },
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(src)): c.file_sha(Path(src)) for src in (__file__, reference.__file__)
    }
    flat, obstacle, panels = reference._baselines(pins)
    native = {"flat": _flat_meta(pins), "obstacle": _jump_meta(pins)}
    registration = c.seal(
        {
            "archived_years": list(ARCHIVE),
            "controls_per_saved_race": NEIGHBORS,
            "matching_stages": list(STAGES),
            "class_matching": "Exact native flat joken_code or hurdle open/novice",
            "calipers": CALIPERS,
            "chronology": "Archived race cards are reconstructed. Saved morning cards are receipt-verified.",
            "selection_inputs": "Native field covariates only. Losses and result labels do not enter matching.",
            "source_sha": pins,
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results, pair_tables = {}, []
    for surface, periods in panels.items():
        meta, source_cards = native["obstacle" if surface == "obstacle" else "flat"]
        morning = periods["morning"]
        if surface != "obstacle":
            morning, _, addition, _ = expanded.load(surface, pins)
        else:
            addition = np.zeros(len(morning.sizes), bool)
        history = p.Panel(
            pd.concat([periods[y].rows for y in ARCHIVE], ignore_index=True)
        )
        s, names = _field_frame(morning, source_cards, surface)
        h, _ = _field_frame(history, meta, surface)
        matches, potential = _distance(s, h, names, surface)
        matches["saved_additional"] = addition[matches.saved_index.to_numpy(int)]
        pair_tables.append(matches)
        results[surface] = {
            "saved": _overview(morning, s, names),
            "all_archive": _overview(history, h, names),
            "matched": _diagnostic(matches, potential, morning, history, s, h, names),
            "original_saved_fields": int((~addition).sum()),
            "additional_saved_fields": int(addition.sum()),
        }
        print(
            surface,
            {k: v["saved_matched"] for k, v in results[surface]["matched"].items()},
            results[surface]["saved"]["input_coverage_mean_by_race"],
            flush=True,
        )
    pairs = store.write_parquet(
        "matched-fields.parquet", pd.concat(pair_tables, ignore_index=True)
    )
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "flat_release_sha": flat["release_sha"],
                    "obstacle_release_sha": obstacle["release_sha"],
                    "registration_sha": registration["registration_sha"],
                    "match_pairs_sha": c.file_sha(pairs),
                    "sources": pins,
                    "results": results,
                    "same_day_odds_used": False,
                    "interval": "Bootstrap whole saved dates conditional on the chosen archive controls; matched controls can repeat.",
                    "limits": [
                        "Matching compares observed conditions and availability only.",
                        "Calendar days are few and historical archive cards carry no original-morning timestamps.",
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
    run(parser.parse_args().output)
