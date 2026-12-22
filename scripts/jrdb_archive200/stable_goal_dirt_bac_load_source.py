"""Build signed pre-race BAC weight rules and KYI same-age/sex load contrasts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_dirt_reference_place_residual as member_source


c, flat, publisher = member_source.c, member_source.flat, member_source.publisher
KEYS = member_source.KEYS
RULE, KG = "dirt_bac_declared_weight_rule", "dirt_carried_kg_vs_other_same_age_sex"
OUT = member_source.OUT.with_name("stable-goal-dirt-bac-load-source-20261205-v1")
INPUTS = ("field_size", "age", "sex_code", "carried_weight")


def _program(day, bac, kyi, expected):
    bureau = publisher.long_dataset

    def race_key(row):
        return publisher.race_id_from_key(row.key, file_year=day.year)

    sizes, rules, cards = {}, {}, defaultdict(dict)
    for card in bureau._decode(bac):
        rid = race_key(card)
        if rid in expected:
            c.require(
                rid not in sizes and card.race_date == day and card.track_code == 2,
                "DIRT_BAC_LOAD_DATED_PROGRAM",
            )
            sizes[rid], rules[rid] = card.head_count, card.juryo_code
    for runner in bureau._decode(kyi):
        rid = race_key(runner)
        if rid not in expected:
            continue
        hid = publisher.horse_id_from_blood_no(runner.blood_reg_no, race_year=day.year)
        no = runner.horse_number
        c.require(hid and no not in cards[rid], "DIRT_BAC_LOAD_KYI_UNIQUE_RUNNER")
        cards[rid][no] = (
            hid,
            not runner.cancelled,
            runner.carried_weight,
            runner.sex_code,
        )
    sources = []
    for race, program in expected.items():
        available = cards.get(race, {})
        active = {(h, n) for n, (h, running, _, _) in available.items() if running}
        if sizes.get(race) != len(available) or program != active:
            continue
        rule = rules[race]
        for h, n in sorted(active):
            _, _, raw, sex = available[n]
            sources.append(
                (
                    day.isoformat(),
                    race,
                    h,
                    n,
                    str(rule) if rule in (1, 2, 3, 4) else None,
                    float(raw) if raw is not None else None,
                    day.year - int(h[:4]),
                    sex,
                )
            )
    return sources


def originals(rows, pins):
    ld = publisher.long_dataset
    lo, hi = (date.fromisoformat(rows.race_date.agg(mode)) for mode in ("min", "max"))
    observed, evidence = ld._inventory(c.ROOT, lo, hi)
    signed = flat.production._doc(
        flat.refinement.RELEASE / "manifest.json", "release_sha", pins
    )
    c.require(signed["archive"] == evidence, "DIRT_BAC_LOAD_ORIGINAL_INVENTORY")
    path = c.ROOT / evidence["path"]
    flat._checked_file(path, evidence["sha256"], pins)
    flat._checked_file(
        path.with_name("qualification.final.json"),
        evidence["qualification_sha256"],
        pins,
    )
    all_rows, members, missing = [], {}, []
    for stamp, card in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        parts = observed.get(day, {})
        kyi, bac = ld._single(parts, "KYI"), parts.get("BAC", ())
        if kyi is None or not bac:
            missing.append(stamp)
            continue
        listing = ld._member(c.ROOT, kyi, day)
        program = member_source._program_member(day, bac, listing)
        wanted = {
            race: set(
                field[["horse_id", "horse_number"]].itertuples(index=False, name=None)
            )
            for race, field in card.groupby("race_id", sort=False)
        }
        all_rows.extend(_program(day, program, listing, wanted))
        members[stamp] = {
            member.kind: publisher.morning.reference(member)["member_sha256"]
            for member in (program, listing)
        }
    verified = pd.DataFrame(
        all_rows,
        columns=[*KEYS, RULE, "raw_kyi_weight", "registered_age", "raw_kyi_sex"],
    )
    c.require(
        not verified.duplicated(KEYS).any(), "DIRT_BAC_LOAD_AUTHENTIC_ROSTER_UNIQUE"
    )
    return verified, members, missing


def _matched_weight(rows, official):
    known = rows[[*KEYS, *INPUTS]].merge(
        official, on=KEYS, validate="one_to_one", how="left"
    )
    pd.testing.assert_frame_equal(
        rows[KEYS], known[KEYS], check_exact=True, check_dtype=False
    )
    actual_size = known.groupby("race_id", sort=False).horse_id.transform("size")
    legal = known.field_size.eq(actual_size) & known.carried_weight.eq(
        known.raw_kyi_weight
    ).fillna(False)
    intact = legal.groupby(known.race_id, sort=False).transform("all")
    known[RULE] = known[RULE].astype("string").where(intact)
    return known


def _relative(rows):
    dtype = float
    weight, age, sex = (
        pd.to_numeric(rows[key]).to_numpy(dtype, na_value=np.nan)
        for key in ("raw_kyi_weight", "registered_age", "raw_kyi_sex")
    )
    rules = rows[RULE].isin(("1", "2")).to_numpy(bool)
    known = (
        rules
        & np.isfinite(weight)
        & (weight >= 40)
        & (weight <= 80)
        & (age >= 2)
        & (age <= 15)
        & np.isin(sex, (1, 2, 3))
    )
    count = member_source.ODDS.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, count.cumsum()[:-1]]
    result = np.full(len(rows), np.nan)
    for size in np.unique(count):
        offsets = np.arange(size)
        groups = starts[count == size, None] + offsets
        w, a, s = weight[groups], age[groups], sex[groups]
        peer = (
            (a[:, :, None] == a[:, None, :])
            & (s[:, :, None] == s[:, None, :])
            & (offsets[:, None] != offsets[None, :])
            & known[groups][:, None, :]
        )
        n = peer.sum(axis=2)
        sorted_others = np.sort(np.where(peer, w[:, None, :], np.inf), axis=2)
        low, high = (
            np.take_along_axis(sorted_others, index[..., None], axis=2)[..., 0]
            for index in (((n - 1) // 2).clip(0), n // 2)
        )
        result[groups] = np.where(
            known[groups] & (n >= 2), w - (low + high) / 2, np.nan
        )
    return result


def project(rows, original):
    joined = _matched_weight(rows, original)
    relative = _relative(joined)
    result = joined[[*KEYS, RULE]].assign(**{KG: relative})
    have = result[KG].notna()
    return result, {
        "known_rule_races": joined.dropna(subset=[RULE]).race_id.nunique(),
        "rules_by_race": joined.drop_duplicates("race_id")[RULE]
        .value_counts()
        .to_dict(),
        "verified_roster_rows": int(joined.registered_age.notna().sum()),
        "source_weight_equal_rows": int(
            joined.carried_weight.eq(joined.raw_kyi_weight).sum()
        ),
        "raw_and_existing_registered_age_equal_rows": int(
            joined.age.eq(joined.registered_age).sum()
        ),
        "raw_and_existing_sex_equal_rows": int(
            joined.sex_code.eq(joined.raw_kyi_sex).sum()
        ),
        "supported_relative_kg_races": joined.loc[have, "race_id"].nunique(),
        "supported_relative_kg_runners": int(have.sum()),
        "supported_nonzero_relative_weight_rows": int(np.count_nonzero(relative[have])),
    }


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(item).resolve()): c.file_sha(item)
        for item in (__file__, member_source.__file__, publisher.__file__)
    }
    plan = flat.production._doc(
        flat.SOURCE / "registration.json", "registration_sha", pins
    )
    table = flat.SOURCE / "features.parquet"
    rows = flat._order(
        pd.read_parquet(
            flat._checked_file(table, plan["sources"][str(table)], pins),
            columns=[*KEYS, *INPUTS],
            filters=[
                ("race_date", ">=", "2024-01-01"),
                ("race_date", "<", "2025-01-01"),
                ("track_code", "==", 2),
            ],
        )
    )
    facts, observed, missing = originals(rows, pins)
    projected, checks = project(rows, facts)
    poisoned, _ = project(
        rows.assign(**member_source.archive.signed.parent.ODDS_PROBES, body_weight=999),
        facts,
    )
    pd.testing.assert_frame_equal(projected, poisoned, check_exact=True)
    c.require(
        checks["known_rule_races"] >= 1000
        and checks["supported_relative_kg_races"] > 0
        and checks["supported_nonzero_relative_weight_rows"] > 0,
        "DIRT_BAC_LOAD_MATERIAL_PHYSICAL_SUPPORT",
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "definition": "BAC literal categorical assignment rule 1/2/3/4; own KYI carried kg minus median of at least two other horses in exact same registered age and sex on rule 1/2 only. Keep signed direction, use NaN for unknown.",
                "code_labels": {
                    "1": "handicap",
                    "2": "allowance under specified conditions",
                    "3": "age-based",
                    "4": "fixed",
                },
                "source_safety": "Only source-declared BAC/KYI and legally known birth year from horse registry ID. No currently measured horse mass or target outcome.",
                "precedent": "Dirt global median was a post-hoc overlay; v15 applies broad age and sex multipliers after global centering; turf context used literal BAC weight rule with no same age×sex comparator in dirt refits.",
                "why_sparse_numeric_support_does_not_invalidate_broad_categorical": "Optional signed kg has no intended meaning outside rule 1/2, which are a small portion of the authenticated fields. The independently fixed source values are unchanged from the initial outcome-free guard attempt.",
                "source_only_year": 2024,
                "input_races": rows.race_id.nunique(),
                "input_runners": len(rows),
                "support": checks,
                "source_member_hashes": observed,
                "missing_dates": missing,
                "current_JRA_odds_and_body_mass_mutation_invariant": True,
                "fits_or_outcomes": False,
                "source_pins": pins,
            },
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
