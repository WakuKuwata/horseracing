"""Test past formal JRDB trip incidents and turf running paths against v12/v4."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.layout.bac import LAYOUT as BAC
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_v4_balanced_objective as comparison
from .candidate_layout import FIELDS
from .stable_v7_residual_morning_parity import _morning_raw

p, c = comparison.p, comparison.c
scores, source = comparison.prior, comparison.source
KEYS, HEADS = p.KEYS, p.HEADS
SED = publisher.LAYOUT
LAG = publisher.ability.LAG
SURFACES = {"turf": 1, "dirt": 2, "obstacle": 3}
INCIDENTS = ("front_trouble", "middle_trouble", "back_trouble")
NAMES = (
    "runs",
    "merit_last",
    "merit_recent",
    "current_other",
    "form_on_target",
    "last_event",
    "last_event_segment",
    "event_front",
    "event_middle",
    "event_back",
    "event_severity",
    "repeated",
    "isolated",
    "event_bad_finishes",
    "event_other_surface",
    "path_support",
    "path_wide",
    "path_inside",
)
PENALTIES = (0.06, 0.24)
SHARES = (0.35, 0.70)
SPLIT = "2024-07-01"


def _raw_fields(member, layout):
    rows, rejects, _ = publisher.split_records(member.raw, layout.data_length)
    c.require(not rejects and rows, "TRIP_RESEARCH_MEMBER_FRAMING")
    return rows


def _parse_sed(member):
    """Read only formal result fields required by the past-run hypotheses."""
    field = {f.name: f for f in (*SED.fields, *FIELDS["SED"])}
    day = member.day
    stamp = day.strftime("%Y%m%d").encode()
    fields = _raw_fields(member, SED)
    race_ids = {}
    prior_runs = []
    for line, _, raw in fields:
        key = raw[:8]
        if key not in race_ids:
            race_ids[key] = publisher.race_id_from_key(
                key.decode("ascii"), file_year=day.year
            )
        rid = race_ids[key]
        if rid is None:
            continue
        status = raw[field["abnormal_code"].slice]
        if status not in (b" ", b"0", b"3", b"4", b"5", b"6"):
            continue
        c.require(raw[18:26] == stamp, "TRIP_RESEARCH_SED_DATE")
        horse = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )

        def number(name):
            value = raw[field[name].slice].strip()
            return int(value) if value.isdigit() else np.nan

        surface, rank, count = map(number, ("track_code", "finish_order", "head_count"))
        if surface not in SURFACES.values() or not (3 <= count <= 18):
            continue
        if status == b" " and not (1 <= rank <= count):
            continue
        merit = (
            0.5 - (rank - 1) / (count - 1)
            if status not in (b"3", b"4") and 1 <= rank <= count
            else -0.5
        )
        path = number("corner4_course")
        path = path if 1 <= path <= 5 else np.nan
        # Keep blank or unparseable fields as NaN. Only a positive code marks an event.
        values = [number(name) for name in INCIDENTS]
        prior_runs.append(
            (day.toordinal(), rid, horse, int(surface), merit, *values, path)
        )
    return prior_runs


def _parse_bac(member):
    fields = {f.name: f for f in BAC.fields}
    output = {}
    day = member.day
    stamp = day.strftime("%Y%m%d").encode()
    for _, _, raw in _raw_fields(member, BAC):
        key = publisher.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if key is None:
            continue
        c.require(
            key not in output and raw[fields["race_date"].slice] == stamp,
            "TRIP_RESEARCH_BAC_KEY",
        )
        output[key] = tuple(
            raw[fields[k].slice] for k in ("turn_code", "inout_code", "course")
        )
    return output


def _archived_course(day, group):
    candidates = [
        _parse_bac(publisher.long_dataset._member(publisher.ROOT, ref, day))
        for ref in group["BAC"]
    ]
    if len(candidates) > 1:
        (ref,) = group["KYI"]
        entries = publisher.long_dataset._member(publisher.ROOT, ref, day)
        roster = {
            rid
            for entry in publisher.long_dataset._decode(entries)
            if (rid := publisher.race_id_from_key(entry.key, file_year=day.year))
            is not None
        }
        candidates = [card for card in candidates if card.keys() == roster]
    c.require(len(candidates) == 1, "TRIP_RESEARCH_AMBIGUOUS_BAC")
    return candidates[0]


def _archived(pins):
    inv, proof = publisher.long_dataset._inventory(
        publisher.ROOT, publisher.HISTORY_START, publisher.HISTORY_END
    )
    pins[str(publisher.ROOT / proof["path"])] = proof["sha256"]
    manifest = publisher.serving.artifact_root(publisher.ROOT) / "release/manifest.json"
    release = source.audit._sealed(manifest, "release_sha", pins)
    c.require(release["archive"] == proof, "TRIP_RESEARCH_ARCHIVE_RECEIPT")
    runs, course, raw_refs = [], {}, {}
    for day, group in sorted(inv.items()):
        (ref,) = group["SED"]
        member = publisher.long_dataset._member(publisher.ROOT, ref, day)
        if publisher.morning.has_formal_details(member):
            runs.extend(_parse_sed(member))
            raw_refs[day.isoformat()] = ref["sha256"]
        if day.year >= 2024 and group.get("BAC"):
            course.update(_archived_course(day, group))
    return _table(runs), course, raw_refs, release


def _table(rows):
    return pd.DataFrame(
        rows,
        columns=("day", "race_id", "horse_id", "surface", "merit", *INCIDENTS, "path"),
    )


def _ledger(table):
    sorted_rows = table.sort_values(["horse_id", "day"]).reset_index(drop=True)
    c.require(
        not sorted_rows.duplicated(["horse_id", "day"]).any(), "TRIP_RESEARCH_HORSE_DAY"
    )
    groups = sorted_rows.groupby("horse_id").indices
    value = sorted_rows[["day", "surface", "merit", *INCIDENTS, "path"]].to_numpy(float)
    return groups, value


def _project(rows, ledger, track):
    groups, values = ledger
    features = np.zeros((len(rows), len(NAMES)))
    missing = np.empty(0, dtype=int)
    for i, (horse, stamp) in enumerate(zip(rows.horse_id, rows.race_date, strict=True)):
        past = values[groups.get(horse, missing)]
        upper = date.fromisoformat(stamp).toordinal() - LAG
        first = np.searchsorted(past[:, 0], upper - 450)
        last = np.searchsorted(past[:, 0], upper, side="right")
        past = past[first:last]
        same = past[past[:, 1] == track][-5:]
        other = past[past[:, 1] != track][-5:]
        if not len(same):
            if len(other):
                features[i, [3, 14]] = other[-1, 2], np.any(other[:, 3:6] > 0)
            continue
        merits, amounts, path = same[:, 2], same[:, 3:6], same[:, 6]
        weights = np.exp2(-(upper - same[:, 0]) / 120)
        events = amounts > 0
        found = events.any(axis=1)
        known_path = np.isfinite(path)
        count = np.count_nonzero(found)
        sum_weights = 1 + weights.sum()
        average = weights @ merits / sum_weights
        features[i] = (
            np.log1p(len(same)),
            merits[-1],
            average,
            other[-1, 2] if len(other) else 0,
            1,
            found[-1],
            events[-1] @ np.array([1.0, 0.5, -1.0]),
            *(weights @ events / sum_weights),
            weights @ np.nan_to_num(amounts).sum(axis=1) / (4 * sum_weights),
            count >= 2,
            count == 1,
            weights @ (found * (0.5 - merits)) / sum_weights,
            np.any(other[:, 3:6] > 0),
            np.count_nonzero(known_path) / 5,
            weights @ (path >= 4) / (1 + weights @ known_path),
            weights @ (path <= 2) / (1 + weights @ known_path),
        )
    return features


def _saved_sources(panels, archive, release, pins):
    path = p.forecast.c.MORNING
    c.require(c.file_sha(path) == pins[str(path)], "TRIP_RESEARCH_SAVED_RECEIPT")
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    days = sorted(set().union(*(set(x["morning"].days) for x in panels.values())))
    cards = _morning_raw(manifest, days)
    features, course, receipts = {}, {}, {}
    for stamp in days:
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        day = date.fromisoformat(stamp)
        upper = day - timedelta(days=LAG)
        c.require(
            cutoff.astimezone(publisher.morning.JST).date() == day
            and datetime.fromisoformat(release["archive_ready_at"]) <= cutoff,
            "TRIP_RESEARCH_SAVED_CLOCK",
        )
        members = publisher._recent(upper, cutoff)
        c.require(
            all(
                member.day <= upper and publisher.morning.available(member) <= cutoff
                for member in members
            ),
            "TRIP_RESEARCH_SAVED_HISTORY_CLOCK",
        )
        extra = _table([x for member in members for x in _parse_sed(member)])
        led = (
            _ledger(pd.concat([archive, extra], ignore_index=True))
            if len(extra)
            else None
        )
        course.update(_parse_bac(cards[stamp]["BAC"]))
        for surface, track in SURFACES.items():
            panel = panels[surface]["morning"]
            target = panel.rows.loc[panel.rows.race_date.eq(stamp)]
            if len(target):
                features[surface, stamp] = (
                    target.index.to_numpy(),
                    _project(target, led, track) if led else None,
                )
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "bac": publisher.morning.reference(cards[stamp]["BAC"]),
            "formal_sed": [publisher.morning.reference(x) for x in members],
        }
    return features, course, receipts


def _design(panel, features, course=None):
    def columns(*names):
        return features[:, [NAMES.index(name) for name in names]]

    merit = columns("merit_last", "merit_recent")
    availability = columns("runs", "current_other", "form_on_target")
    incident = columns("event_front", "event_middle", "event_back", "event_severity")
    groups = {
        "rank_and_coverage_control": np.column_stack([merit, availability]),
        "latest_incident": columns("last_event", "last_event_segment"),
        "segment_history": incident,
        "isolated_or_repeated": columns("isolated", "repeated", "event_bad_finishes"),
        "surface_transfer": columns("event_other_surface", "event_bad_finishes"),
    }
    groups["combined_incidents"] = np.column_stack(
        [
            matrix
            for name, matrix in groups.items()
            if name != "rank_and_coverage_control"
        ]
    )
    active = np.any(features[:, 5:15] != 0, axis=1)
    eligible = {
        "all": np.ones(len(panel.sizes), bool),
        "affected": np.logical_or.reduceat(active, panel.starts),
    }
    if course is not None:
        codes = [course.get(race, (b"", b"", b"")) for race in panel.rows.race_id]
        geometry = np.asarray(codes, dtype="S1")
        frame = (
            panel.rows.horse_number.to_numpy(float)
            / np.maximum.reduceat(
                panel.rows.horse_number.to_numpy(float), panel.starts
            )[panel.races]
            - 0.5
        )
        outside = geometry[:, 1] == b"2"
        changed_rail = np.isin(geometry[:, 2], [b"4", b"5", b"6"])
        has_course = np.isin(geometry[:, 1], [b"1", b"2"])
        has_rail = np.isin(geometry[:, 2], [b"1", b"2", b"3", b"4", b"5", b"6"])
        geo = np.column_stack(
            [
                frame,
                frame * outside,
                frame * changed_rail,
                frame * (geometry[:, 0] == b"2"),
                frame * has_rail,
            ]
        )
        paths = columns("path_support", "path_wide", "path_inside")
        contrast = paths[:, 1] - paths[:, 2]
        groups["geometry_only_control"] = geo
        groups["observed_path_and_geometry"] = np.column_stack(
            [
                *paths.T,
                contrast * frame,
                contrast * outside * has_course,
                contrast * changed_rail * has_rail,
            ]
        )
        eligible["geometry"] = np.logical_or.reduceat(paths[:, 0] > 0, panel.starts) & (
            has_course[panel.starts] | has_rail[panel.starts]
        )
    base = groups["rank_and_coverage_control"]
    for name in list(groups):
        if name == "rank_and_coverage_control":
            continue
        parts = [base]
        if name == "observed_path_and_geometry":
            parts.append(groups["geometry_only_control"][:, -5:])
        groups[name] = np.column_stack([*parts, groups[name]])
    centered = {}
    for name, arr in groups.items():
        means = (np.add.reduceat(arr, panel.starts, axis=0) / panel.sizes[:, None])[
            panel.races
        ]
        centered[name] = arr - means
    return centered, eligible


def _rules(surface):
    families = (
        "rank_and_coverage_control",
        "latest_incident",
        "segment_history",
        "isolated_or_repeated",
        "surface_transfer",
        "combined_incidents",
    )
    gates = {"rank_and_coverage_control": ("all",)}
    if surface == "turf":
        families += ("geometry_only_control", "observed_path_and_geometry")
        gates.update({key: ("all", "geometry") for key in families[-2:]})
    return {
        c.digest(rule): rule
        for family in families
        for penalty, share, gate in product(
            PENALTIES, SHARES, gates.get(family, ("all", "affected"))
        )
        if (rule := dict(family=family, penalty=penalty, share=share, gate=gate))
    }


def _forecast(panel, design, fits, rules):
    matrices, scopes = design
    cache = {}

    def effects(family, penalty):
        key = family, penalty
        if key not in cache:
            cache[key] = panel._balanced(matrices[family] @ fits[key]) - panel.p
        return cache[key]

    for key, row in rules.items():
        family, penalty, share, gate = (
            row[k] for k in ("family", "penalty", "share", "gate")
        )
        control = (
            "geometry_only_control"
            if family == "observed_path_and_geometry"
            else "rank_and_coverage_control"
        )
        mask = scopes[gate]
        change = share * mask[panel.races, None]
        revised = panel.p + change * effects(family, penalty)
        neutral = panel.p + change * effects(control, penalty)
        panel.check(revised)
        panel.check(neutral)
        yield key, revised, neutral, mask


def _score(panel, revised, neutral, mask, *, detail=False):
    result = scores._score(panel, revised, mask, detail=detail)
    if mask.any():
        other = scores._score(panel, neutral, mask)
        result["delta_vs_same_input_control"] = {
            metric: value - other["delta"][metric]
            for metric, value in result["delta"].items()
        }
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, comparison.__file__, publisher.__file__)
    }
    flat, obstacle, panels, additional, matched = comparison._data(pins)
    archive, archived_course, raw_refs, release = _archived(pins)
    led = _ledger(archive)
    saved, morning_course, morning_refs = _saved_sources(panels, archive, release, pins)
    rules = {surface: _rules(surface) for surface in SURFACES}
    registry = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "same_day_odds_used": False,
            "source_sha": pins,
            "archived_formal_sed": raw_refs,
            "morning_receipts": morning_refs,
            "past_source_lag_days": LAG,
            "older_archive_is_retrospective": True,
            "blank_is_unobserved_not_zero": True,
            "adjustment_fit_before": SPLIT,
            "select_from": SPLIT,
            "select_through": "2024-12-31",
            "selection": "Freeze per family on greatest relative improvement of its worst primary metric over the same full development fields.",
            "rules": rules,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    outcomes = {}
    for surface, track in SURFACES.items():
        current = panels[surface]["2024"]
        learn_mask = current.days < SPLIT
        learn = scores._subset(current, learn_mask)
        dev = scores._subset(current, ~learn_mask)
        course = archived_course if surface == "turf" else None
        learn_x, _ = _design(learn, _project(learn.rows, led, track), course)
        fits = {
            (family, penalty): scores._fit(learn, matrix, "runner_calibrated", penalty)
            for (family, matrix), penalty in product(learn_x.items(), PENALTIES)
        }
        dev_design = _design(dev, _project(dev.rows, led, track), course)
        board = {
            key: _score(dev, values, neutral, np.ones(len(dev.sizes), bool))
            for key, values, neutral, _ in _forecast(
                dev, dev_design, fits, rules[surface]
            )
        }
        locked = {
            key: rules[surface][key]
            for family in learn_x
            if (
                key := min(
                    (
                        name
                        for name, rule in rules[surface].items()
                        if rule["family"] == family
                    ),
                    key=lambda name: (board[name]["worst_relative"], name),
                )
            )
        }
        selection = c.seal(
            {
                "registration_sha": registry["registration_sha"],
                "development": board,
                "locked": locked,
                "fixed_before_reading_holdout_metrics": True,
                "fit_races": len(learn.sizes),
                "development_races": len(dev.sizes),
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        periods, vectors, coverage = {}, [], {}
        for period in ("2025", "2026", "morning"):
            panel = panels[surface][period]
            features = _project(panel.rows, led, track)
            if period == "morning":
                for (branch, _), (indices, revised) in saved.items():
                    if branch == surface and revised is not None:
                        features[indices] = revised
            use = {period: np.ones(len(panel.sizes), bool)}
            if period == "morning" and surface in additional:
                use["morning_original"] = ~additional[surface]
                use["morning_additional"] = additional[surface]
            if (surface, period) in matched:
                use[f"{period}_matched"] = (
                    panel.rows.race_id.iloc[panel.starts]
                    .isin(matched[surface, period])
                    .to_numpy(bool)
                )
            geometry = (
                (morning_course if period == "morning" else archived_course)
                if surface == "turf"
                else None
            )
            design = _design(panel, features, geometry)
            coverage[period] = {
                "races": len(panel.sizes),
                "runners": len(panel.rows),
                "has_same_surface_history": int((features[:, 4] > 0).sum()),
                "has_same_surface_recorded_incident": int(
                    (features[:, 7:10] > 0).any(axis=1).sum()
                ),
                "affected_races": int(design[1]["affected"].sum()),
                "geometry_races": int(
                    design[1].get("geometry", np.empty(0, bool)).sum()
                ),
            }
            for key, values, neutral, apply in _forecast(panel, design, fits, locked):
                for label, mask in use.items():
                    periods.setdefault(label, {})[key] = _score(
                        panel,
                        values,
                        neutral,
                        mask,
                        detail=True,
                    )
                if period == "morning":
                    vector = panel.rows[KEYS].assign(
                        candidate=key, applied=apply[panel.races]
                    )
                    for group, matrix in (
                        ("base", panel.p),
                        ("candidate", values),
                        ("control", neutral),
                    ):
                        for i, head in enumerate(HEADS):
                            vector[f"{group}_{head}"] = matrix[:, i]
                    vectors.append(vector)
        passing = [
            key
            for key in locked
            if all(
                max(rows[key]["delta"].values()) < 0
                and rows[key]["runner_win_brier_delta"] < 0
                for rows in periods.values()
            )
        ]
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", pd.concat(vectors)
        )
        outcomes[surface] = {
            "screened": len(rules[surface]),
            "selection_sha": selection["selection_sha"],
            "fixed": locked,
            "cohort_coverage": coverage,
            "outcomes": periods,
            "morning_vectors_sha": c.file_sha(path),
            "all_cohorts_all_four_improved": passing,
        }
    recorded = archive[list(INCIDENTS)].gt(0)
    coverage = {
        surface: {
            "rows": int((archive.surface == track).sum()),
            "explicit_field_rows": {
                name: int(archive.loc[archive.surface == track, name].notna().sum())
                for name in INCIDENTS
            },
            "reported_incident_rows": int(
                recorded.loc[archive.surface == track].any(axis=1).sum()
            ),
        }
        for surface, track in SURFACES.items()
    }
    report = c.seal(
        {
            "registration_sha": registry["registration_sha"],
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "same_day_odds_used": False,
            "archive_coverage": coverage,
            "results": outcomes,
            "limitations": [
                "Historical formal originals are retrospective; the saved morning check binds the archive as available at each recorded cutoff and verifies newer receipts.",
                "Positive formal incident values reflect JRDB-recorded events. Blank values are not evidence that a past trip was fair.",
            ],
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
