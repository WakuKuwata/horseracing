"""Rebuild the 24 non-probability inputs of dirt form_multi_48 from the flat publisher."""

from datetime import timedelta

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as saved

from scripts.jrdb_archive200 import refine_stable_features as fields
from scripts.jrdb_morning184 import common as c

from scripts.turf_podium.features import CARD, INPUTS, KEYS, RATES_SHA, TRAIL


def _pedigree(card, end):
    """Reuse v4's frozen 2016-01-05..2026-11-01 parent-line results and D-7 rule."""
    manifest = saved.surface_release_path(c.ROOT)
    release = c.sealed(c.read(manifest), "release_sha")
    path = manifest.parent / "context-rates.parquet"
    c.require(
        release["files"][path.name] == RATES_SHA == c.file_sha(path),
        "DIRT_PODIUM_RATES",
    )
    rates = pd.read_parquet(
        path,
        columns=[
            "race_date",
            "field_size",
            "distance",
            "track_code",
            "sire_line",
            "damsire_line",
            "win",
            "top3",
        ],
        filters=[("track_code", "=", 2), ("race_date", "<=", end)],
    )
    rates["distance_band"] = fields._band(rates.distance)
    for name, *keys in fields.RATE_SPECS["pedigree_context"]:
        cols = ["race_date", "field_size", *keys]
        # Query labels enter the cumulative table only on day + 7, never at prediction.
        q = card[cols].assign(win=False, top3=False)
        pooled = pd.concat([rates[cols + ["win", "top3"]], q], ignore_index=True)
        value = fields._context_rate(pooled, name, keys)
        yield value.tail(len(card)).reset_index(drop=True)


def build(rows, day, cutoff, form, recent):
    """Project complete dirt fields, keeping exactly the publisher's runner order."""
    end = (day - timedelta(days=fields.ability.LAG)).isoformat()
    card = rows[CARD].reset_index(drop=True)
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(saved.JST).date() == day
        and all(ref["data_date"] <= end for ref in recent)
        and card.race_date.eq(day.isoformat()).all()
        and card.track_code.eq(2).fillna(False).all()
        and card.field_size.ge(8).fillna(False).all()
        and card.field_size.eq(card.groupby("race_id").race_id.transform("size"))
        .fillna(False)
        .all()
        and not card.duplicated(["race_id", "horse_id"]).any()
        and not card.duplicated(["race_id", "horse_number"]).any(),
        "DIRT_PODIUM_CARD",
    )
    columns = KEYS + ["track_code", *INPUTS]
    if card.empty:
        return pd.DataFrame(columns=columns)
    # Restrict the projection to exactly these inputs; never inspect target market quotes.
    by = card.groupby("race_id", sort=False)
    card = card.assign(
        distance_band=fields._band(card.distance),
        relative_idm_gap=card.idm.astype(float) - by.idm.transform("max"),
        workout_relative_index=card.cyb_workout_index.astype(float)
        - by.cyb_workout_index.transform("median"),
    )
    # A runner's historical position and clock gap need every rival in that past race.
    races = form.loc[
        form.race_date.le(end) & form.horse_id.isin(card.horse_id), "race_id"
    ]
    past = form.loc[form.race_id.isin(races)]
    if past.empty:
        trail = card.assign(**dict.fromkeys(TRAIL, np.nan))
    else:
        trail = fields._horse_history(card, past.assign(win=past.finish_order.eq(1)))
    out = pd.concat([trail, *_pedigree(card, end)], axis=1)[columns]
    c.require(
        out[KEYS].equals(card[KEYS])
        and not np.isinf(out[INPUTS].to_numpy(float, na_value=np.nan)).any(),
        "DIRT_PODIUM_PROJECTION",
    )
    return out
