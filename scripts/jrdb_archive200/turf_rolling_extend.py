"""Append settled late-2026 turf fields to the locked all_3 walk-forward inputs.

The forecast at v7 is the deployed July vintage. The rolling caller must replay
the whole target period, including 2026-H2, before using the next training
window. Stage parents and matchup features for new rows start as NaNs so a
missing replay cannot silently train on the stock annual correction.
"""

from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.stable_rollover221 import flat_rows, turf_rows

from . import stable_turf_annual_adopted_runtime as foundation
from . import stable_turf_identity_release as identity
from . import stable_turf_release as turf
from . import turf_layers as layers

a, KEYS = layers.a, layers.KEYS
c, ROOT = a.c, flat_rows.ROOT
START = date(2026, 11, 7)
LAST = date(2026, 12, 24)
ANCHOR = "2026-07-01"


def _collect(through, pins):
    official, calendar_end = flat_rows.official_days(pins)
    c.require(
        START <= through <= min(LAST, calendar_end), "TURF_ROLL_EXTENSION_CALENDAR"
    )
    archive = flat_rows.Archive(pins, start=START, upper=through)
    days = flat_rows.race_days(archive, START, through, official)
    c.require(
        set(days) == {d for d in official if START <= d <= through},
        "TURF_ROLL_EXTENSION_UNEXPECTED_DATE",
    )
    # Check completeness before expensive per-day reconstruction. A day with
    # only the preliminary SED cannot be the last day of a fit.
    for day in days:
        for kind in ("SED", "HJC", "KYI", "BAC", "UKC"):
            member = archive._archived(day, kind, optional=True)
            c.require(
                member is not None
                and (kind != "SED" or flat_rows.morning.has_formal_details(member)),
                f"TURF_ROLL_EXTENSION_REQUIRED_{kind}: {day}",
            )
    db_sha = flat_rows.file_sha(flat_rows.DATABASE)
    blocks, receipts = [], {}
    for day in days:
        rows, receipt = flat_rows.build_day(archive, day, official)
        receipts[day.isoformat()] = receipt
        c.require(
            receipt["status"] in flat_rows.SETTLED,
            f"TURF_ROLL_EXTENSION_PENDING: {day} {receipt['status']}",
        )
        if rows is None:
            continue
        c.require(
            {v[0] for v in receipt["workouts"]} == {"CHA", "CYB"},
            f"TURF_ROLL_EXTENSION_WORKOUTS: {day}",
        )
        blocks.append(rows.loc[rows.track_code.eq(1)])
    pins[str(flat_rows.DATABASE)] = flat_rows._unchanged(db_sha)
    covered = flat_rows.covered_through(receipts, through, calendar_end)
    c.require(
        covered == through.isoformat() and blocks, "TURF_ROLL_EXTENSION_INCOMPLETE"
    )
    rows = a.flat._order(pd.concat(blocks, ignore_index=True))
    c.require(
        not rows.empty
        and not rows.duplicated(KEYS).any()
        and rows.place_training_eligible.fillna(False).all()
        # A pulled-up horse has no finish order but all event labels are known.
        and rows[["win", "top2", "top3", "place"]].notna().all().all(),
        "TURF_ROLL_EXTENSION_LABELS",
    )
    last = date.fromisoformat(rows.race_date.max())
    # Verify each additional history member against its complete SED census.
    raw, _ = turf_rows.raw_ledger(archive, last, official)
    (form, _), _ = archive.official_history(last)
    c.require(raw[KEYS].equals(form[KEYS]), "TURF_ROLL_EXTENSION_FORM_KEYS")
    # The 221 base table omits the upper layers' rolling horse features.
    # As in the deployed projection, keep all opponents for each prior race.
    # _horse_history joins as of each target day with its seven-day lag.
    features = foundation.projection.features
    whole = form.loc[
        form.race_id.isin(form.loc[form.horse_id.isin(rows.horse_id), "race_id"])
    ]
    card = features._horse_history(
        rows.assign(distance_band=features._band(rows.distance)), whole
    )
    augmented = turf_rows.history._fit_input(card, raw)
    proof = dict(
        covered_through=covered,
        first_day=rows.race_date.min(),
        last_day=rows.race_date.max(),
        rows=len(rows),
        races=int(rows.race_id.nunique()),
        days=receipts,
        members_sha=c.digest(archive.traces),
        form_through=form.race_date.max(),
    )
    return augmented, form, proof


def _v7(rows, pins):
    serving = turf.serving
    now = datetime.now(UTC)
    base = serving.refined_release_path(ROOT)
    release = a._frame(base, "release_sha", pins)
    spec_path = a.flat._checked_file(
        base.with_name("model-inputs.json"), release["files"]["model-inputs.json"], pins
    )
    spec = c.read(spec_path)
    directory = serving.flat_annual_release_path(ROOT).parent / "turf"
    signed, paths = foundation.verify_release(directory)
    c.require(
        signed["period"]["anchor"] == ANCHOR
        and rows.race_date.between(
            ANCHOR, signed["period"]["next_anchor"], inclusive="left"
        ).all(),
        "TURF_ROLL_EXTENSION_FOUNDATION_VINTAGE",
    )
    active = serving.turf_activation(ROOT, now=now)
    season = serving.season_activation(ROOT, now=now)
    specialist = serving.turf_identity_activation(ROOT, now=now)
    sizes = a.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())

    def predict(card):
        root = foundation._forecasts(card, sizes, paths)
        mixed = turf.mix(ROOT, active, release, spec, card, sizes, root)
        return identity.mix(ROOT, specialist, season, spec, card, sizes, root, mixed)

    p = predict(rows)
    np.testing.assert_array_equal(p, predict(rows.assign(**layers.PROBE)))
    proof = dict(
        foundation=signed["release_sha"],
        turf=active["release_sha"],
        identity=specialist["release_sha"],
        price_probe_max_gap=0,
    )
    return p, proof


@threadpool_limits.wrap(limits=1)
def extend(ctx, through: date):
    """Extend a fresh turf_layers.load() context in memory, up to the requested cutoff."""
    c.require(
        ctx.days[-1] == "2026-11-01" and ctx.target[-1] == len(ctx.root) - 1,
        "TURF_ROLL_EXTENSION_BASE",
    )
    pins = {}
    rows, form, proof = _collect(through, pins)
    c.require(
        not set(layers.PROBE).intersection(rows), "TURF_ROLL_EXTENSION_PRICE_INPUT"
    )
    p7, sources = _v7(rows, pins)
    panel = layers.prev.panelize(rows, p7)
    # The deployed v10 combined family excludes the pedigree-only route block.
    c.require(a.v10.RECIPE["family"] == "combined", "TURF_ROLL_EXTENSION_CLOCK_RECIPE")
    cards = rows.assign(**dict.fromkeys(a.v10.PEDIGREE_UNUSED, np.nan))[
        ctx.cards.columns
    ].reset_index(drop=True)
    v10 = a.v10
    clock = a._frame(v10.release_path(ROOT), "release_sha", pins)
    _, metadata, history = v10.verify_release(ROOT, clock)
    c.require(
        history["files"]["form.parquet"] == clock["archive_form_sha"],
        "TURF_ROLL_EXTENSION_FORM",
    )
    facts = v10.research._clock_facts(form[[*KEYS, *v10.research.RAW]], metadata)
    x10 = v10.research._design(panel, cards, facts)[0][v10.RECIPE["family"]]
    v16 = a.v16
    x16 = v16.research._features(
        panel, cards, v16.research._facts(form[v16.HISTORY_COLUMNS])
    )[v16.RECIPE["half_life"]][v16.RECIPE["family"]]
    c.require(
        np.isfinite(x10).all() and np.isfinite(x16).all(), "TURF_ROLL_EXTENSION_DESIGN"
    )
    extra = a._with_predictions(rows[[*KEYS, *layers.LABELS]], p7, "v7_control")
    extra["training_anchor"] = ANCHOR
    idx = np.arange(len(ctx.root), len(ctx.root) + len(extra))
    all_cards = pd.concat([ctx.cards, cards], ignore_index=True)
    # Only pair observations are cached. Expectations must be recomputed for
    # each vintage's v10 probabilities in the rolling pass.
    tmp = SimpleNamespace(cards=all_cards, cache={}, history=a.matchup._history(form))
    layers.prev.Context.match(tmp, panel, idx)
    c.require(len(tmp.cache) == len(panel.sizes), "TURF_ROLL_EXTENSION_MATCHUP")
    ctx.cache.update(tmp.cache)
    ctx.root = pd.concat([ctx.root, extra], ignore_index=True)
    ctx.cards = all_cards
    ctx.days = ctx.root.race_date.to_numpy()
    ctx.target = np.r_[ctx.target, idx]
    ctx.p7 = np.vstack([ctx.p7, p7])
    ctx.x10 = np.vstack([ctx.x10, x10])
    ctx.x16 = np.vstack([ctx.x16, x16])
    for key in ctx.prior:
        ctx.prior[key] = np.vstack([ctx.prior[key], np.full_like(p7, np.nan)])
    ctx.x13 = np.vstack([ctx.x13, np.full_like(p7, np.nan)])
    ctx.extension = dict(
        **proof,
        **sources,
        inputs=pins,
        code={
            str(Path(m.__file__).resolve().relative_to(ROOT)): c.file_sha(
                Path(m.__file__)
            )
            for m in (flat_rows, turf_rows, foundation, turf, identity)
        },
    )
    return ctx
