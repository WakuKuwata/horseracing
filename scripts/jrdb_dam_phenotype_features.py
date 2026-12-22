"""Build low-career maternal race-clock inputs from dated JRDB UKC originals."""

from __future__ import annotations

from collections import Counter
import datetime as dt
from functools import lru_cache

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from scripts.jrdb_maternal_clock_features import KEYS, LOW_CAREER, filed_rows, relative_key, raw197

FEATURES = ("dam_link", "dam_clock_count", "dam_mean_clock")


@lru_cache(maxsize=150_000)
def horse_identity(number, birth, file_year):
    birthday = dt.date.fromisoformat(f"{birth[:4]}-{birth[4:6]}-{birth[6:]}")
    return horse_id_from_blood_no(number, race_year=file_year, birth_date=birthday), birthday.isoformat()


def name_key(name, year):
    if "\ufffd" in name:
        return None
    return relative_key(name, year)


def scan_ukc(targets):
    files, checks = {}, Counter()
    wanted = {day: set(rows.horse_id) for day, rows in targets.groupby("race_date", sort=False)}
    first_female = {}
    children = []
    start = dt.date(2007, 1, 1)
    end = dt.date.fromisoformat(targets.race_date.max())
    for day, _ in raw197.raw_days("UKC", start, end):
        stamp = day.isoformat()
        available = day.strftime("%Y%m%d")
        today = wanted.get(stamp, set())
        horses, collisions = {}, set()
        for _, _, raw in filed_rows("UKC", stamp, raw197.RECORD["UKC"], files):
            date = raw197.text(raw, 269, 8)
            birth = raw197.text(raw, 158, 8)
            if not (len(date) == 8 and date.isascii() and date.isdigit() and "19000101" <= date <= available):
                checks["unknown_or_late_update_date"] += 1
                continue
            try:
                horse, birthday = horse_identity(raw197.text(raw, 1, 8), birth, day.year)
            except (ValueError, JrdbDecodeError):
                checks["invalid_horse_identity"] += 1
                continue
            if birthday > stamp:
                checks["future_birth_date"] += 1
                continue
            sex = raw197.text(raw, 45, 1)
            if sex != "2" and horse not in today:
                continue
            own = name_key(raw197.text(raw, 9, 36), birth[:4]) if sex == "2" else None
            dam = name_key(raw197.text(raw, 86, 36), raw197.text(raw, 170, 4)) if horse in today else None
            row = own, dam, birthday, sex
            if horse in horses and horses[horse] != row:
                collisions.add(horse)
            horses[horse] = row
        checks["conflicting_horses_within_day"] += len(collisions)
        for horse, (own, dam, birthday, _) in horses.items():
            if horse in collisions:
                continue
            if own is not None:
                first_female.setdefault((own, horse), (stamp, birthday))
            if horse in today:
                children.append((stamp, horse, dam, birthday))
    keyed = pd.DataFrame(children, columns=["race_date", "horse_id", "dam_key", "foal_birth"])
    female = pd.DataFrame(
        [(key, horse, seen, birth) for (key, horse), (seen, birth) in first_female.items()],
        columns=["dam_key", "dam_id", "first_seen", "dam_birth"],
    )
    assert not keyed.duplicated(["race_date", "horse_id"]).any()
    return keyed, female, files, dict(checks)


def resolve_mothers(targets, children, female):
    ranked = female.sort_values(["dam_key", "first_seen", "dam_id"], kind="stable").copy()
    ranked["competing_since"] = ranked.groupby("dam_key", sort=False).first_seen.shift(-1)
    first = ranked.drop_duplicates("dam_key")
    matched = targets.merge(children, on=["race_date", "horse_id"], how="left", validate="many_to_one")
    matched = matched.merge(first, on="dam_key", how="left", validate="many_to_one")
    observed = matched.first_seen.notna() & matched.first_seen.le(matched.race_date)
    ambiguous = observed & matched.competing_since.notna() & matched.competing_since.le(matched.race_date)
    valid = observed & ~ambiguous & matched.dam_id.ne(matched.horse_id) & matched.dam_birth.lt(matched.foal_birth)
    matched["dam_id"] = matched.dam_id.where(valid)
    matched["dam_key_ambiguous"] = ambiguous
    assert matched[KEYS].equals(targets[KEYS].reset_index(drop=True))
    return matched


def maternal_clocks(targets, clocks):
    """Aggregate only maternal clocks whose race day precedes the foal's birth day."""
    linked = targets.loc[targets.dam_id.notna(), ["dam_id", "foal_birth"]].drop_duplicates()
    past = clocks.loc[clocks.horse_id.isin(linked.dam_id)].rename(
        columns={"horse_id": "dam_id", "race_date": "dam_clock_date"},
    )
    assert past.reference_last_day.lt(past.dam_clock_date).all()
    assert np.isfinite(past.clock_target).all()
    daily = past.groupby(["dam_id", "dam_clock_date"], as_index=False).clock_target.agg(
        clock_sum="sum", dam_clock_count="size",
    )
    daily[["clock_sum", "dam_clock_count"]] = daily.groupby("dam_id")[["clock_sum", "dam_clock_count"]].cumsum()
    daily["dam_clock_date"] = pd.to_datetime(daily.dam_clock_date)
    linked["birth_cutoff"] = pd.to_datetime(linked.foal_birth)
    joined = pd.merge_asof(
        linked.sort_values("birth_cutoff"), daily.sort_values("dam_clock_date"),
        left_on="birth_cutoff", right_on="dam_clock_date", by="dam_id",
        allow_exact_matches=False, direction="backward",
    )
    assert joined.loc[joined.dam_clock_date.notna(), "dam_clock_date"].lt(
        joined.loc[joined.dam_clock_date.notna(), "birth_cutoff"],
    ).all()
    joined["dam_clock_count"] = joined.dam_clock_count.fillna(0)
    joined["dam_mean_clock"] = joined.clock_sum / joined.dam_clock_count.replace(0, np.nan)
    result = targets.merge(joined.drop(columns=["clock_sum", "birth_cutoff"]),
                           on=["dam_id", "foal_birth"], how="left", validate="many_to_one")
    assert result[KEYS].equals(targets[KEYS].reset_index(drop=True))
    result["dam_link"] = result.dam_id.notna().astype(float)
    assert result.dam_clock_count.notna().eq(result.dam_link.eq(1)).all()
    assert result.dam_mean_clock.notna().eq(result.dam_clock_count.gt(0)).all()
    return result
