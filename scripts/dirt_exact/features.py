"""Reconstruct the v24 global dirt projections and v30 prior-race summaries."""

from datetime import timedelta
import numpy as np
from horseracing_eval import stable_forecast as routes
from scripts.dirt_rolling import runtime as retention
from scripts.jrdb_archive200 import stable_flat_exposure_specialist_release as parent
from scripts.jrdb_morning184 import common as c
from . import model

KEYS = model.KEYS
INPUTS = model.INPUTS


def build(
    rows, day, cutoff, form, history, *, root, ukc_member, bac_member, form_archive_sha
):
    """The upstream v24 stack has validated the same BAC, UKC and formal history."""
    rows = rows.reset_index(drop=True)
    through = (day - timedelta(days=7)).isoformat()
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(routes.JST).date() == day
        and rows.race_date.eq(str(day)).all()
        and rows.track_code.eq(2).all()
        and rows.field_size.ge(8).all()
        and rows.field_size.eq(rows.groupby("race_id").horse_id.transform("size")).all()
        and not rows.duplicated(["race_id", "horse_number"]).any()
        and not rows.duplicated(["race_id", "horse_id"]).any()
        and form.race_date.le(through).all()
        and bac_member.kind == "BAC"
        and bac_member.day == day
        and form_archive_sha,
        "DIRT_EXACT_DATED_CARD",
    )
    direction = parent.exposure.direction
    july = direction.incumbent.incumbent
    native = parent.parent.v21.native_dirt.native
    sizes = direction.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    cards = native._clock_rows(rows, sizes, form, day)
    # The global learner uses UKC but no BAC turn/exposure specialist columns.
    cards, _, _ = direction.projection.incumbent._native_age(cards, ukc_member, cutoff)
    bundle = routes.flat_connection_history_release_path(root).parent / "dirt"
    ledger, _, _ = july.history_for(
        day, cutoff, bundle=bundle, history_receipts=history
    )
    projected = july.trial.project(
        cards.drop(columns=july.NEW, errors="ignore"), ledger
    )
    inputs = projected.merge(
        july.peer.project(projected), on=KEYS, validate="one_to_one"
    )
    c.require(inputs[KEYS].equals(rows[KEYS]), "DIRT_EXACT_ORDER")
    path = routes.dirt_rolling_path(root, day, "active")
    marker = c.sealed(c.read(path), "active_sha")
    _, past, pending = retention.load(path.parent, marker, day)
    settled, _ = retention.settled(past, pending, form, day)
    prior = settled[settled.track_code.eq(2) & settled.finish_order.ge(1)]
    c.require(
        len(prior) > 0 and prior.race_date.le(through).all(), "DIRT_EXACT_HISTORY"
    )
    features = retention.m.features(inputs, prior).add_prefix("form_")
    card = inputs.join(features)[KEYS + INPUTS]
    c.require(
        not np.isinf(
            card[model.NUMERIC + model.EXTRA].to_numpy(float, na_value=np.nan)
        ).any(),
        "DIRT_EXACT_FINITE",
    )
    return card
