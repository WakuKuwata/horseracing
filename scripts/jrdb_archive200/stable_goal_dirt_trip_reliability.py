"""Weight only authenticated positive formal SED trouble in two existing form means."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import ability_ablation as ability
from . import stable_goal_annual_dirt_v24_place_residual_latest as v24
from . import stable_trip_incident_research as incidents


c, flat = v24.c, v24.flat
publisher = incidents.publisher
KEYS = v24.KEYS
FIELDS = ("finish_frac", "time_gap_km")
MEANS = tuple(f"form_{field}_mean3" for field in FIELDS)
MARK = "prior_positive_segment_trouble"
WEIGHT = 0.5
LAG = ability.LAG
_SIGNED_RESEARCH_FIELDS = {f.name: f.slice for f in incidents.FIELDS["SED"]}
SEGMENTS = tuple(_SIGNED_RESEARCH_FIELDS[name] for name in incidents.INCIDENTS)


def _positive_keys(member):
    records, bad, _ = publisher.split_records(member.raw, publisher.LAYOUT.data_length)
    c.require(records and not bad, "DIRT_TRIP_FORMAL_SED_FRAMING")
    day = member.day
    stamp = day.strftime("%Y%m%d").encode()
    for _, _, raw in records:
        marks = (raw[part].strip() for part in SEGMENTS)
        if not any(value.isdigit() and int(value) > 0 for value in marks):
            continue
        rid = publisher.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        c.require(raw[18:26] == stamp, "DIRT_TRIP_FORMAL_SED_DATE")
        horse = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )
        c.require(horse is not None, "DIRT_TRIP_FORMAL_SED_HORSE_KEY")
        yield day.isoformat(), rid, horse, int(raw[8:10])


def historical(asof_max, pins):
    """Read only signed formal runs eligible under the largest target cutoff."""
    location = flat.refinement.RELEASE
    read = flat.production._doc
    release = read(location / "manifest.json", "release_sha", pins)
    path = flat._checked_file(
        location / "form.parquet", release["files"]["form.parquet"], pins
    )
    cap = (date.fromisoformat(asof_max) - timedelta(days=LAG)).isoformat()
    form = pd.read_parquet(path, filters=[("race_date", "<=", cap)])
    c.require(
        not form.empty
        and form.race_date.le(cap).all()
        and not form.duplicated(KEYS).any(),
        "DIRT_TRIP_SIGNED_FORM_KEYS_AND_CUTOFF",
    )
    before, after = map(
        date.fromisoformat, (form.race_date.min(), form.race_date.max())
    )
    archive, proof = publisher.long_dataset._inventory(c.ROOT, before, after)
    c.require(proof == release["archive"], "DIRT_TRIP_SIGNED_SOURCE_INVENTORY")
    index = c.ROOT / proof["path"]
    flat._checked_file(index, proof["sha256"], pins)
    flat._checked_file(
        index.with_name("qualification.final.json"), proof["qualification_sha256"], pins
    )
    for norm in (ability, incidents):
        file = Path(norm.__file__).resolve()
        pins[str(file)] = c.file_sha(file)
    marked, sources = [], {}
    for stamp in sorted(form.race_date.unique()):
        day = date.fromisoformat(stamp)
        (entry,) = archive[day]["SED"]
        member = publisher.long_dataset._member(c.ROOT, entry, day)
        c.require(
            publisher.morning.has_formal_details(member),
            "DIRT_TRIP_NONFORMAL_HISTORY_EDITION",
        )
        marked.extend(_positive_keys(member))
        sources[stamp] = publisher.morning.reference(member)["member_sha256"]
    flags = pd.DataFrame(marked, columns=KEYS)
    c.require(
        not flags.empty and not flags.duplicated(KEYS).any() and max(sources) <= cap,
        "DIRT_TRIP_SIGNED_POSITIVE_MARKS",
    )
    observed = form.merge(
        flags.assign(**{MARK: True}), on=KEYS, how="left", validate="one_to_one"
    )
    observed[MARK] = observed[MARK].eq(True)
    signed = {
        "formal_history_release_sha": release["release_sha"],
        "physical_archive_signed": proof,
        "last_allowed_formal_date": cap,
        "source_days": sources,
        "signed_form_runners": len(form),
        "positive_source_rows": len(flags),
        "matching_positive_form_runners": int(observed[MARK].sum()),
        "matching_positive_form_runners_by_prior_surface": {
            str(code): int(n)
            for code, n in observed.loc[observed[MARK], "track_code"]
            .value_counts()
            .items()
        },
    }
    return observed, signed


def facts(form):
    stable = form.sort_values(["race_date", "race_id", "horse_number"]).reset_index(
        drop=True
    )
    ordinary, _ = ability.form_history(stable)
    c.require(
        ordinary.horse_id.eq(stable.horse_id).all(), "DIRT_TRIP_FORM_CANONICAL_ORDER"
    )
    names = [f"form_{field}_last" for field in FIELDS]
    group = ordinary.groupby("horse_id", sort=False)
    support = stable[MARK].groupby(stable.horse_id, sort=False)
    marks = np.column_stack(
        [stable[MARK], support.shift().eq(True), support.shift(2).eq(True)]
    )
    result = ordinary[["horse_id", "effective_on", *MEANS]].copy()
    result["latest_prior_day"] = pd.to_datetime(stable.race_date).astype(
        "datetime64[us]"
    )
    for raw, mean in zip(names, MEANS, strict=True):
        last = np.column_stack(
            [
                array.to_numpy(dtype=float, na_value=np.nan)
                for array in (ordinary[raw], group[raw].shift(), group[raw].shift(2))
            ]
        )
        finite = np.isfinite(last)
        known = finite & marks
        use = (finite.sum(axis=1) >= 2) & known.any(axis=1)
        w = np.where(finite, np.where(known, WEIGHT, 1.0), 0.0)
        amounts = np.where(finite, last, 0.0)
        weighted = result[mean].to_numpy(copy=True)
        weighted[use] = (amounts[use] * w[use]).sum(axis=1) / w[use].sum(axis=1)
        result[mean + "_weighted"] = weighted
        result[mean + "_has_two_with_mark"] = use
    return result


def project(rows, book):
    date_values = pd.to_datetime(rows.race_date).astype("datetime64[us]")
    into = ability._asof(rows, book, ["horse_id"], date_values)
    age_days = (date_values - into.latest_prior_day).dt.days
    c.require(age_days.dropna().ge(LAG).all(), "DIRT_TRIP_D_MINUS_SEVEN")
    shifted = rows[KEYS].copy()
    counts = {}
    for mean in MEANS:
        baseline = rows[mean].to_numpy(float, na_value=np.nan)
        unweighted = into[mean].to_numpy(float, na_value=np.nan)
        np.testing.assert_array_equal(baseline, unweighted)
        candidate = into[mean + "_weighted"].to_numpy(float, na_value=np.nan)
        supported = into[mean + "_has_two_with_mark"].eq(True).to_numpy(bool)
        distinct = (
            supported & np.isfinite(candidate) & (np.abs(baseline - candidate) > 1e-13)
        )
        shifted[mean + "_trip_core"] = np.where(distinct, candidate, baseline)
        shifted[mean + "_changed"] = distinct
        counts[mean] = {
            "incumbent_unweighted_exact": True,
            "known_ordinary_values": int(np.isfinite(baseline).sum()),
            "at_least_two_and_some_explicit_positive_runners": int(supported.sum()),
            "strictly_changed_rows": int(distinct.sum()),
            "strictly_changed_races": rows.loc[distinct, "race_id"].nunique(),
        }
    return shifted, counts


def replace_core_inputs(rows):
    return rows.assign(
        **{name: rows[name + "_trip_core"].astype(rows[name].dtype) for name in MEANS}
    )
