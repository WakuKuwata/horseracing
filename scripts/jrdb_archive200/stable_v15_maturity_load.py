"""Replay assigned-load and maturation contrasts against the released v15 baseline."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_v4_joint_scores as scores
from . import stable_v14_form_distributions as form_study
from . import stable_v15_research_baseline as base
from .stable_v7_residual_morning_parity import _morning_raw

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, LABELS, HEADS = base.KEYS, base.LABELS, base.HEADS
PRECEDENT = base.precedent.prior
RELEASE_ROOT = publisher.serving.artifact_root(publisher.ROOT)
COLUMNS = ("track_code", "distance", "carried_weight", "age", "sex_code")
FAMILIES = (
    "assigned_load_control",
    "calendar_maturity",
    "load_allowance_context",
    "personal_load_shift",
    "personal_load_stability",
    "historic_body_mass_ratio",
    "historic_body_mass_trajectory",
    "within_horse_load_sensitivity",
    "relative_demographic_opposition",
    "combined_profiles",
)
PERIODS = ("2023", "2024", "2025", "2026", "morning")
PENALTIES, SHARES = (0.03, 0.15), (0.2, 0.5, 0.8)
GATES = ("all", "majority_with_individual_history")
DAYS, STARTS, LAG = 550, 12, 7
AUX = ("weight", "jockey_weight", "track_code", "distance")


def _read_sources(pins):
    pth = p.forecast.dirt.t.HISTORY
    model = base._doc(base.DIRECTORY / "report.json", "report_sha", pins)
    c.require(
        c.file_sha(pth) == model["input_sha"][str(pth)], "V15_MATURITY_CARDS_HASH"
    )
    pins[str(pth)] = model["input_sha"][str(pth)]
    native = pd.read_parquet(
        pth, columns=[*KEYS, *COLUMNS], filters=[("race_date", ">=", "2022-01-01")]
    )

    inventory = publisher.ROOT / "artifacts/source-exclusive180/dataset-base"
    qualified_path = inventory / "qualification.final.json"
    qualified = c.read(qualified_path)
    receipt_path = inventory / "export-receipt.json"
    proof_path = inventory / qualified["raw_column_proof_file"]
    archive_path = RELEASE_ROOT / "release/manifest.json"
    archive = base._doc(archive_path, "release_sha", pins)
    c.require(
        c.file_sha(proof_path) == qualified["raw_column_proof_file_sha"]
        and c.file_sha(qualified_path) == archive["archive"]["qualification_sha256"]
        and c.file_sha(receipt_path) == qualified["export_receipt_file_sha"],
        "V15_MATURITY_ARCHIVE_PROVENANCE",
    )
    pins[str(qualified_path)] = c.file_sha(qualified_path)
    pins[str(proof_path)] = c.file_sha(proof_path)
    pins[str(receipt_path)] = c.file_sha(receipt_path)
    receipt = c.read(receipt_path)
    origin = receipt["column_lineage_specification"]["raw_columns"]
    c.require(
        all(
            origin[col]["legacy_lookup"] is False
            and "SED" in origin[col]["permitted_origin"]
            for col in ("jockey_weight", "weight")
        ),
        "V15_MATURITY_ARCHIVE_COLUMN_LINEAGE",
    )
    rawpath = inventory / "raw.parquet"
    c.require(
        c.file_sha(rawpath) == receipt["files"][rawpath.name],
        "V15_MATURITY_ARCHIVE_HASH",
    )
    pins[str(rawpath)] = receipt["files"][rawpath.name]
    raw = pd.read_parquet(
        rawpath,
        columns=[*KEYS, "weight", "jockey_weight", "track_type", "distance"],
        filters=[
            ("race_date", ">=", date(2020, 1, 1)),
            ("track_type", "in", ["芝", "ダ", "ダート"]),
        ],
    )
    raw["race_date"] = raw.race_date.dt.strftime("%Y-%m-%d")
    raw["track_code"] = raw.track_type.map({"芝": 1, "ダ": 2, "ダート": 2})
    raw = raw[[*KEYS, *AUX]]

    morning_path = p.forecast.c.MORNING
    preflight = base._doc(
        base.RECEIPT.parent / "flat-publisher-preflight.json", "preflight_sha", pins
    )
    pins[str(morning_path)] = c.file_sha(morning_path)
    c.require(
        pins[str(morning_path)] == preflight["source_sha"][str(morning_path)],
        "V15_MATURITY_MORNING_PROVENANCE",
    )
    return (
        native,
        raw,
        archive,
        publisher.rank._manifest(morning_path, "jrdb-morning-dataset-v1"),
    )


def _formal_loads(member):
    day = member.day
    names = ("weight", "jockey_weight", "track_code", "distance")
    layout = {field.name: field for field in publisher.LAYOUT.fields}
    source, rejected, _ = publisher.split_records(
        member.raw, publisher.LAYOUT.data_length
    )
    c.require(not rejected, "V15_MATURITY_FORMAL_FRAMING")
    rows = []
    for line, _, raw in source:
        rid = publisher.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        c.require(
            raw[18:26] == day.strftime("%Y%m%d").encode(), "V15_MATURITY_FORMAL_DAY"
        )
        vals = tuple(publisher.decode_field(raw, layout[col], line) for col in names)
        if vals[2] not in (1, 2):
            continue
        horse = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )
        rows.append((day.isoformat(), rid, horse, int(raw[8:10]), *vals))
    return pd.DataFrame(rows, columns=[*KEYS, *names])


def _align(panel, cards):
    frame = panel.rows[KEYS].merge(
        cards[[*KEYS, *COLUMNS]], on=KEYS, how="left", validate="one_to_one"
    )
    result = frame.assign(
        **{k: pd.to_numeric(frame[k], errors="coerce") for k in COLUMNS}
    )
    c.require(
        len(result) == len(panel.rows)
        and result.carried_weight.between(40, 70).all()
        and result.age.between(2, 15).all()
        and result.sex_code.isin((1, 2, 3)).all()
        and result.track_code.isin((1, 2)).all()
        and result.distance.ge(800).all(),
        "V15_MATURITY_CARD_COVERAGE",
    )
    return result


def _day(x):
    return np.asarray(x, dtype="datetime64[D]").astype(np.int64)


def _traits(cards, past):
    known = pd.concat([past.horse_id, cards.horse_id], ignore_index=True)
    groups, _ = pd.factorize(known, sort=True)
    old, query = np.split(groups, [len(past)])
    old_day, today = _day(past.race_date), _day(cards.race_date)
    stride = 1_000_000
    c.require((groups >= 0).all() and today.max() < stride, "V15_MATURITY_DATE_INDEX")
    indexed = old * stride + old_day
    order = np.argsort(indexed, kind="stable")
    sorted_key = indexed[order]
    c.require(
        np.unique(sorted_key).size == len(sorted_key),
        "V15_MATURITY_HORSE_DAY_DUPLICATE",
    )
    stops = np.searchsorted(sorted_key, query * stride + today - LAG, side="left")
    idx = stops[:, None] - np.arange(1, STARTS + 1)
    take = order[idx.clip(0)]
    older = today[:, None] - old_day[take]
    present = (idx >= 0) & (old[take] == query[:, None]) & (older <= DAYS)
    c.require(np.all(older[present] > LAG), "V15_MATURITY_FORWARD_READ")
    cells = past[[*AUX, "win_residual", "top2_residual", "top3_residual"]].to_numpy(
        float
    )[take]
    load, mass = cards.carried_weight.to_numpy(float), cells[:, :, 0]
    burden, surface, distance = cells[:, :, 1], cells[:, :, 2], cells[:, :, 3]
    closer = np.exp(-abs(distance - cards.distance.to_numpy(float)[:, None]) / 720)
    same = surface == cards.track_code.to_numpy()[:, None]
    recency = (
        np.exp2(-older.clip(8, DAYS) / 180) * present * (0.45 + 0.55 * same) * closer
    )
    load_ok = present & (burden >= 40) & (burden <= 70)
    mass_ok = present & (mass >= 350) & (mass <= 650)

    def weighted(v, mask, weights=recency):
        effective = np.where(mask, weights, 0.0)
        total = effective.sum(axis=1)
        raw = np.sum(np.where(mask, v, 0.0) * effective, axis=1)
        return raw / np.maximum(1e-10, total), total

    old_load, load_count = weighted(burden, load_ok)
    old_mass, mass_count = weighted(mass, mass_ok)
    earliest = np.arange(STARTS)[None, :] <= 1
    last_load, _ = weighted(burden, load_ok & earliest)
    late_mass, late_count = weighted(mass, mass_ok & earliest)
    early_mass, early_count = weighted(mass, mass_ok & ~earliest)
    with_load = load_ok.sum(axis=1) >= 1
    with_mass = mass_ok.sum(axis=1) >= 1
    known_last = (load_ok & earliest).any(axis=1)
    load_shift = np.where(with_load, (load - old_load) / 3, 0)
    last_shift = np.where(known_last, (load - last_load) / 3, 0)
    load_var, _ = weighted((burden - old_load[:, None]) ** 2, load_ok)
    safe_mass = np.where(with_mass, old_mass, 480.0)
    old_ratio, _ = weighted(
        np.divide(burden, mass, out=np.zeros_like(mass), where=mass_ok & load_ok),
        mass_ok & load_ok,
    )
    ratio_supported = (mass_ok & load_ok).any(axis=1)
    body_delta = np.where(
        (late_count > 0) & (early_count > 0), (late_mass - early_mass) / 30, 0
    )
    curve = np.where(ratio_supported, (load / safe_mass - old_ratio) * 50.0, 0.0)
    adjusted = (burden - old_load[:, None]) / 3
    slopes = []
    for result in cells[:, :, 4:].transpose(2, 0, 1):
        ok = load_ok & same & np.isfinite(result)
        support = (recency * ok).sum(axis=1)
        result_avg, _ = weighted(result, ok)
        cross, _ = weighted(adjusted * (result - result_avg[:, None]), ok)
        variation, _ = weighted(adjusted * adjusted, ok)
        slopes.append(cross / (0.33 + variation) * support / (2.0 + support))
    return (
        np.column_stack(
            (
                load_shift,
                last_shift,
                np.sqrt(load_var) / 3,
                load_count / (2 + load_count),
                (safe_mass - 480) / 70,
                np.where(with_mass, (load / safe_mass - 0.116) * 42, 0),
                curve,
                body_delta,
                mass_count / (2 + mass_count),
                *slopes,
            )
        ),
        load_ok.sum(axis=1),
    )


def _design(panel, cards, past):
    traits, support = _traits(cards, past)
    w, age, sex = cards[["carried_weight", "age", "sex_code"]].to_numpy(float).T
    dist = ((cards.distance.to_numpy(float) - 1700) / 900.0).clip(-1.1, 1.8)
    days = pd.to_datetime(cards.race_date).dt.dayofyear.to_numpy() / 365.25
    young, prime, old = age <= 3, (age >= 4) & (age <= 5), age >= 7
    female, gelding = sex == 2, sex == 3
    center = lambda x: PRECEDENT._center(panel, np.asarray(x)[:, None])[:, 0]  # noqa: E731
    current = center(w) / 3
    gap = (w - 55) / 4
    older_opp = (np.add.reduceat((~young).astype(float), panel.starts) / panel.sizes)[
        panel.races
    ]
    female_opp = (np.add.reduceat(female.astype(float), panel.starts) / panel.sizes)[
        panel.races
    ]
    vs_favorites = np.add.reduceat(w * panel.p[:, 0], panel.starts)[panel.races]
    age_vs_favorites = np.add.reduceat(age * panel.p[:, 0], panel.starts)[panel.races]
    shift, last, var, known, kg, ratio, burden, growth, measured, win, pair, place = (
        traits.T
    )
    scale = np.log(np.maximum(panel.p[:, 0] * panel.sizes[panel.races], 1e-8)).clip(
        -3, 3
    )
    actual = (
        (
            current,
            current * abs(current),
            current * dist,
            np.maximum(0.0, gap) * current,
        ),
        (
            (age == 2) * (days - 0.5),
            (age == 3) * days,
            prime * days,
            old * (days - 0.5),
            (age - 5) * scale,
        ),
        (
            current * young * older_opp,
            current * female,
            current * gelding,
            (current - gap) * female * (1 - female_opp),
            young * older_opp,
        ),
        (shift, last, shift * dist, shift * young, last * known),
        (
            var * shift,
            np.abs(shift) * known,
            (last - shift) * known,
            var * dist * shift,
            shift * scale * known,
        ),
        (kg, ratio, burden, ratio * dist, burden * measured),
        (
            growth,
            growth * young,
            growth * old,
            growth * ratio,
            growth * measured,
            growth * shift,
        ),
        (
            shift * win,
            shift * pair,
            shift * place,
            win * last,
            place * last,
            pair * dist,
        ),
        (
            (w - vs_favorites) / 3 * young,
            (age - age_vs_favorites) / 4 * current,
            current * (older_opp - 0.5),
            scale * young * days,
            (w - vs_favorites) / 3 * scale,
        ),
    )
    out = {
        name: np.column_stack(x) for name, x in zip(FAMILIES[:-1], actual, strict=True)
    }
    out[FAMILIES[-1]] = np.column_stack(tuple(out.values()))
    return out, support


def _describe_morning(panel, past, archive, manifest):
    stamps = sorted(panel.rows.race_date.unique())
    original = _morning_raw(manifest, stamps)
    outputs, count, proof = [], [], {}
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        c.require(
            datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
            "V15_MATURITY_AM_ARCHIVE_READY",
        )
        day_panel = scores._subset(panel, panel.days == stamp)
        cards = publisher.morning.build_features(day, original[stamp], cutoff)
        cards = _align(day_panel, cards.loc[cards.entry_status.eq("started")])
        end = day - timedelta(days=LAG + 1)
        records = publisher._recent(end, cutoff)
        extra = [
            _formal_loads(member).assign(
                win_residual=np.nan, top2_residual=np.nan, top3_residual=np.nan
            )
            for member in records
        ]
        existing = past.loc[past.race_date.le(end.isoformat())]
        history = pd.concat([existing, *extra], ignore_index=True)
        c.require(
            history.race_date.le(end.isoformat()).all(),
            "V15_MATURITY_AM_ARCHIVE_BOUNDARY",
        )
        result, support = _design(day_panel, cards, history)
        changed, support_copy = _design(
            day_panel,
            cards.assign(
                win_odds=45.0,
                place_odds=202.0,
                odds10_win=900.0,
                odds10_place=20.0,
                jra_win_odds=1.0,
                jra_place_odds_low=8.4,
                kijun_odds=33.0,
                market_rank=18,
                weight=501.0,
                weight_diff=-35,
            ),
            history,
        )
        for family in FAMILIES:
            np.testing.assert_array_equal(result[family], changed[family])
        np.testing.assert_array_equal(support, support_copy)
        outputs.append(result)
        count.append(support)
        proof[stamp] = {
            "cutoff": cutoff.isoformat(),
            "last_history_day": str(history.race_date.max()),
            "used_formal_sed": [
                publisher.morning.reference(member) for member in records
            ],
        }
    return (
        {k: np.concatenate([item[k] for item in outputs]) for k in FAMILIES},
        np.concatenate(count),
        proof,
    )


def _rules():
    return {
        c.digest(rule)[:16]: rule
        for family, penalty, share, gate in product(FAMILIES, PENALTIES, SHARES, GATES)
        for rule in (dict(family=family, penalty=penalty, share=share, gate=gate),)
    }


def _gates(panel, count):
    return {
        "all": np.ones(len(panel.sizes), bool),
        "majority_with_individual_history": np.add.reduceat(
            (count >= 2).astype(int), panel.starts
        )
        >= (panel.sizes / 2),
    }


def _surface(history, morning, described, saved, rules, surface, store):
    history_x, history_count = described

    def subset(mask):
        return (
            scores._subset(history, mask),
            {k: x[mask[history.races]] for k, x in history_x.items()},
            history_count[mask[history.races]],
        )

    def train(panel, design):
        return {
            (name, penalty): scores._fit(
                panel,
                PRECEDENT._center(panel, design[name]),
                "runner_calibrated",
                penalty,
            )
            for name, penalty in product(FAMILIES, PENALTIES)
        }

    def record(panel, design, count, fit, capture=()):
        return form_study._record(
            panel,
            {name: PRECEDENT._center(panel, x) for name, x in design.items()},
            _gates(panel, count),
            rules,
            fit,
            capture=capture,
        )

    learn, x, _ = subset(history.days < "2022-07-01")
    fit = train(learn, x)
    development, x, count = subset(
        (history.days >= "2022-07-01") & (history.days <= "2022-12-31")
    )
    result, _, _ = record(development, x, count, fit)
    locked = sorted(
        min(
            (key for key, recipe in rules.items() if recipe["family"] == family),
            key=lambda key: (result[key]["worst_relative"], key),
        )
        for family in FAMILIES
    )
    election = c.seal(
        {
            "fit_through": str(learn.days.max()),
            "selection_through": str(development.days.max()),
            "frozen_settings": locked,
            "development_scores": result,
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", election)
    annual, events, frames = {}, {}, []
    for year in PERIODS:
        fit_end = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        train_panel, x, _ = subset(history.days <= fit_end)
        if year == "morning":
            target, x, count = morning, saved[0], saved[1]
        else:
            fit = train(train_panel, x)
            target, x, count = subset(
                np.char.startswith(history.days.astype(str), year)
            )
        c.require(
            train_panel.days.max() < target.days.min(),
            "V15_MATURITY_EVALUATION_OVERLAP",
        )
        annual[year], events[year], predictions = record(target, x, count, fit, locked)
        observed = target.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        for key in locked:
            observed[[f"{key}_{head}" for head in HEADS]] = predictions[key]
        frames.append(observed)
        print(surface, year, len(target.sizes), flush=True)
    evaluated = {}
    for key in rules:
        evidence = {year: value[key] for year, value in events.items()}
        evaluated[key] = {
            "teacher": PRECEDENT._summary(evidence, ("2023", "2024")),
            "morning": PRECEDENT._summary(evidence, ("morning",)),
            "by_year": {year: value[key] for year, value in annual.items()},
        }
    passed = [
        k
        for k, e in evaluated.items()
        if all(e[part]["all_three_improved"] for part in ("teacher", "morning"))
    ]
    path = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(frames, ignore_index=True)
    )
    return {
        "settings": len(rules),
        "frozen_passes": [k for k in passed if k in locked],
        "exploratory_passes_including_frozen": passed,
        "frozen_settings": locked,
        "frozen_selection_sha": election["selection_sha"],
        "prediction_sha": c.file_sha(path),
        "observed_prior_load_count_morning": int((saved[1] > 0).sum()),
        "outcomes": evaluated,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(k)): c.file_sha(Path(k))
        for k in (__file__, base.__file__, form_study.__file__, scores.__file__)
    }
    active, tapes = base.load(pins)
    native, history, archive, original_manifest = _read_sources(pins)
    earlier = []
    for historical, _ in tapes.values():
        row = historical[[*KEYS]].copy()
        for head, outcome, column in zip(
            HEADS,
            ("win", "top2", "top3"),
            ("win_residual", "top2_residual", "top3_residual"),
            strict=True,
        ):
            row[column] = historical[outcome].to_numpy(float) - historical[
                head
            ].to_numpy(float)
        earlier.append(row)
    history = history.merge(
        pd.concat(earlier), on=KEYS, how="left", validate="one_to_one"
    )
    design, panels, morning_proof = {}, {}, {}
    for surface, (before, after) in tapes.items():
        raw, morning = p.Panel(before), p.Panel(after)
        hist = _design(raw, _align(raw, native), history)
        saved = _describe_morning(morning, history, archive, original_manifest)
        # Physically truncate at D-8 for a sampled complete historical day.
        sample = "2024-11-24"
        mask = raw.days == sample
        probe = scores._subset(raw, mask)
        verified, count = _design(
            probe, _align(probe, native), history.loc[history.race_date <= "2024-11-16"]
        )
        for key in FAMILIES:
            np.testing.assert_array_equal(hist[0][key][mask[raw.races]], verified[key])
        np.testing.assert_array_equal(hist[1][mask[raw.races]], count)
        panels[surface], design[surface], morning_proof[surface] = (
            (raw, morning),
            (hist, saved),
            saved[2],
        )
    rules = _rules()
    plan = c.seal(
        {
            "release_sha": active["release_sha"],
            "rules": rules,
            "source_sha": pins,
            "fit_and_selection": "2022 H1 fit, 2022 H2 choose one configuration per family, then refit through preceding year only",
            "teacher": ("2023", "2024"),
            "diagnostic_years": ("2025", "2026"),
            "same_day_win_place_odds_prediction_input": False,
            "morning_history": "Exact release v15 against signed original cards. Use assigned load now; body measurements only from verified past SED/TYB. Formal additions retained only through D-8 and if received by cutoff.",
            "past_measurements_and_residuals": "Horse results and recorded body/carried weights strictly older than the target's D-7. Older residuals come from signed chronological v15 and 2022 warm-up baselines.",
            "morning_receipts": morning_proof,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    sides = {
        name: _surface(*panels[name], *design[name], rules, name, store)
        for name in base.SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": plan["registration_sha"],
                "same_day_odds_mutation_bitwise_invariant": True,
                "physical_archive_truncation_bitwise_equal": True,
                "predicted_body_weight_from_current_card": False,
                "production_changed": False,
                "surfaces": sides,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
