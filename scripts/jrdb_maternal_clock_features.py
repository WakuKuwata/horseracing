"""Build as-of maternal sibling clock features from JRDB UKC and verified SED clocks."""

from __future__ import annotations

from collections import Counter
import datetime as dt
import hashlib
import unicodedata

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.hjc import LAYOUT as HJC
from scripts.jrdb_loop_probe197 import common as raw197

KEYS = ["race_id", "horse_id", "race_date"]
FAMILY = ["dam", "sire", "damsire"]
FEATURES = ["maternal_early_clock", "maternal_clock_sibling_count"]
PARENT_PRIOR = 20.0
MOTHER_PRIOR = 2.0
LOW_CAREER = 2


def relative_key(name, birth_year):
    name = unicodedata.normalize("NFKC", name).strip().casefold()
    if not name or not birth_year.isascii() or not birth_year.isdigit() or int(birth_year) < 1900:
        return None
    return f"{name}|{birth_year}"


def filed_rows(kind, stamp, length, manifest):
    day = stamp.replace("-", "")
    files = list((raw197.RAW / kind / day).glob(f"{kind}*.txt"))
    if not files:
        return ()
    assert len(files) == 1, (kind, stamp)
    path = files[0]
    raw = path.read_bytes()
    records, rejected, _ = split_records(raw, length)
    assert records and not rejected, (kind, stamp, len(rejected))
    manifest[str(path)] = hashlib.sha256(raw).hexdigest()
    return records


def read_pedigree(dates, manifest):
    rows, counters = [], Counter()
    for stamp in sorted(dates):
        day = dt.date.fromisoformat(stamp)
        available = day.strftime("%Y%m%d")
        per_horse, collisions = {}, set()
        for _, _, raw in filed_rows("UKC", stamp, raw197.RECORD["UKC"], manifest):
            date = raw197.text(raw, 269, 8)
            birth = raw197.text(raw, 158, 8)
            if len(date) != 8 or not date.isdigit() or not "19000101" <= date <= available:
                counters["unknown_or_late_record_date"] += 1
                continue
            try:
                birthday = dt.datetime.strptime(birth, "%Y%m%d").date()
                horse = horse_id_from_blood_no(raw197.text(raw, 1, 8), race_year=day.year, birth_date=birthday)
            except ValueError:
                counters["invalid_horse_id"] += 1
                continue
            vector = tuple(
                relative_key(raw197.text(raw, pos, 36), raw197.text(raw, year, 4))
                for pos, year in ((86, 170), (50, 166), (122, 174))
            )
            if horse in per_horse and per_horse[horse] != vector:
                collisions.add(horse)
            per_horse[horse] = vector
        rows.extend((stamp, horse, *family) for horse, family in per_horse.items() if horse not in collisions)
        counters["same_day_conflicting_horses"] += len(collisions)
        counters["days_with_usable_records"] += bool(per_horse)
    return pd.DataFrame(rows, columns=["race_date", "horse_id", *FAMILY]), dict(counters)


def group_lookup(target, source, keys):
    stats = source.groupby(keys, dropna=True).clock.agg(["sum", "size"])
    joined = target[keys].join(stats, on=keys, validate="many_to_one")
    return joined[["sum", "size"]].fillna(0).to_numpy(float).T


def family_features(target, source):
    # One clock average per other horse, formed from the valid clocks among its first three starts.
    groups = source.groupby("horse_id", sort=False)
    individuals = groups.clock_target.mean().rename("clock").to_frame()
    for key in FAMILY:
        values = groups[key]
        individuals[key] = values.first().where(values.nunique().le(1))
    individuals = individuals.reset_index()
    family_sum, family_n = group_lookup(target, individuals, ["dam"])
    own = target[["horse_id", "dam"]].merge(individuals[["horse_id", "dam", "clock"]],
                                            on=["horse_id", "dam"], how="left", validate="many_to_one")
    # pandas matches null keys. The mother group lookup above never counts unknown keys.
    known_own = own.dam.notna() & own.clock.notna()
    family_sum -= own.clock.where(known_own, 0).to_numpy()
    family_n -= known_own.to_numpy()
    own_clock = target[["horse_id"]].join(individuals.set_index("horse_id")["clock"], on="horse_id")["clock"]
    global_n = len(individuals) - family_n - own_clock.notna().to_numpy()
    global_sum = individuals.clock.sum() - family_sum - own_clock.fillna(0).to_numpy()
    total = np.divide(global_sum, global_n, out=np.zeros(len(target)), where=global_n > 0) * PARENT_PRIOR
    # A parent prior excludes the target mother's whole group and its own remaining row if
    # its earlier UKC spelled the mother differently. Give one vote to each parent prior.
    prior = np.zeros(len(target))
    for key in ("sire", "damsire"):
        group_sum, group_n = group_lookup(target, individuals, [key])
        overlap_sum, overlap_n = group_lookup(target, individuals, [key, "dam"])
        self_row = target[["horse_id", key, "dam"]].merge(
            individuals[["horse_id", key, "dam", "clock"]],
            on=["horse_id", key], how="left", suffixes=("", "_source"), validate="many_to_one",
        )
        self_outside = self_row[key].notna() & self_row.clock.notna() & self_row.dam.ne(self_row.dam_source)
        remain = group_n - overlap_n - self_outside.to_numpy()
        amount = group_sum - overlap_sum - self_row.clock.where(self_outside, 0).to_numpy()
        assert (remain >= 0).all() and (family_n >= 0).all()
        prior += 0.5 * (amount + total) / (remain + PARENT_PRIOR)
    supported = target.career_starts.le(LOW_CAREER).to_numpy() & (family_n > 0)
    estimate = (family_sum + MOTHER_PRIOR * prior) / (family_n + MOTHER_PRIOR)
    return target[KEYS].assign(**dict(zip(FEATURES, (np.where(supported, estimate, np.nan),
                                                    np.where(supported, family_n, np.nan)), strict=True)))


def read_payouts(held, manifest):
    paid = []
    for stamp, day_rows in held.groupby("race_date", sort=True):
        winners = day_rows.loc[day_rows.won, ["race_id", "horse_number"]].set_index("race_id")
        seen = set()
        for _, _, raw in filed_rows("HJC", stamp, HJC.data_length, manifest):
            rid = race_id_from_key(raw197.text(raw, 1, 8), file_year=int(stamp[:4]))
            if rid not in winners.index:
                continue
            assert rid not in seen
            seen.add(rid)
            slots = [(raw197.text(raw, pos, 2), raw197.text(raw, pos + 2, 7)) for pos in (9, 18, 27)]
            results = [(int(num), int(yen)) for num, yen in slots
                       if num.isdigit() and yen.isdigit() and int(num) > 0 and int(yen) > 0]
            assert len(results) == 1 and results[0][0] == winners.at[rid, "horse_number"], (rid, results)
            assert results[0][1] >= 100 and results[0][1] % 10 == 0
            paid.append((rid, results[0][1]))
    result = pd.DataFrame(paid, columns=["race_id", "win_payoff_yen"])
    assert result.race_id.is_unique
    return result
