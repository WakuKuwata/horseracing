"""Version-bound dirt specialist. Turf and fields with fewer than eight retain the parent."""

import datetime as dt
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from scripts.jrdb_morning184 import common as c
from . import model as m

BIND = (
    "anchor",
    "valid_until",
    "parent_model",
    "parent_release_sha",
    "base_release_sha",
    "release_sha",
)
K = ["race_date", "race_id", "horse_id", "horse_number"]


def load(folder, active, day):
    start, end = s.turf_rolling_window(day)
    manifest = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    path = folder / "history.parquet"
    pending = c.read(folder / "pending.json")
    c.require(
        active["model_version"] == manifest["model"] == s.DIRT_ROLLING_MODEL
        and all(active[k] == manifest[k] for k in BIND)
        and active["pending_sha"] == c.digest(pending)
        and manifest["runtime_sha"] == c.file_sha(__file__)
        and manifest["model_sha"] == fit["model_sha"] == c.file_sha(m.__file__)
        and manifest["fit_sha"] == fit["fit_sha"]
        and fit["anchor"] == manifest["anchor"] == str(start)
        and fit["valid_until"] == manifest["valid_until"] == str(end)
        and fit["train_from"] == str(start.replace(year=start.year - 3))
        and fit["cutoff"] == str(start - dt.timedelta(days=8))
        and fit["recipe"] == "history_simple"
        and fit["target_market_prices_used"] is False
        and fit["history_sha"] == c.file_sha(path),
        "DIRT_RETENTION_BINDING",
    )
    history = pd.read_parquet(path)
    c.require(
        history.race_date.max() == fit["last_settled"]
        and len(history) == fit["history_rows"]
        and history.track_code.eq(2).all()
        and not history.duplicated(["race_date", "horse_id"]).any()
        and history.loc[history.new_win.notna(), m.EVENTS + m.BASE].notna().all().all(),
        "DIRT_RETENTION_LEDGER",
    )
    c.require(
        set(fit["params"]) == set(m.PARAMS) and len(fit["podium"]["coef"]) == 16,
        "DIRT_RETENTION_HEADS",
    )
    for key in m.PARAMS:
        v = fit["params"][key]
        c.require(
            len(v["features"])
            == len(v["mean"])
            == len(v["scale"])
            == len(v["weights"]) - 1
            and min(v["scale"]) > 0
            and np.isfinite(v["weights"] + v["mean"] + v["scale"]).all(),
            "DIRT_RETENTION_COEFFICIENTS",
        )
    return fit, history, pending


def settled(history, pending, form, day):
    """Join immutable pre-race probabilities only to formal lagged outcomes."""
    end = str(day - dt.timedelta(days=7))
    parts = [history.loc[history.race_date.le(end)]]
    added = []
    for date, records in sorted(pending.items()):
        if date > end or not records:
            continue
        card = pd.DataFrame(records)
        c.require(
            card.race_date.eq(date).all() and date > history.race_date.max(),
            "DIRT_RETENTION_PENDING_DAY",
        )
        results = form.loc[
            form.race_date.eq(date) & form.track_code.eq(2),
            K + ["finish_order", "track_code"],
        ]
        batch = results.merge(card, on=K, validate="one_to_one")
        if batch.empty:
            continue
        batch["field_size"] = (
            results.groupby("race_id").size().reindex(batch.race_id).to_numpy()
        )
        batch["win"] = batch.finish_order.eq(1).fillna(False)
        batch["top2"] = batch.finish_order.le(2).fillna(False)
        batch["place"] = batch.finish_order.le(
            np.where(batch.field_size.ge(8), 3, 2)
        ).fillna(False)
        parts.append(batch)
        added.append(date)
    return pd.concat(parts, ignore_index=True), added


def correct(
    root,
    active,
    parent,
    rows,
    sizes,
    day,
    cutoff,
    form,
    recent,
    raw,
    identity,
    stock,
    chain,
):
    from scripts.jrdb_archive200 import (
        stable_dirt_distance_release as distance,
        stable_dirt_draw_release as draw,
        stable_dirt_pace_release as pace,
        stable_dirt_opponent_release as opponent,
        stable_dirt_opponent_weight_release as weight,
        stable_recent_teacher_flat_release as recent_teacher,
    )

    c.require(
        parent["model_version"] == active["parent_model"]
        and parent["release_sha"] == active["parent_release_sha"],
        "DIRT_RETENTION_PARENT",
    )
    folder = s.dirt_rolling_path(root, day, "manifest").parent
    fit, history, pending = load(folder, active, day)
    history, added = settled(history, pending, form, day)
    proof = {
        k: fit[k]
        for k in (
            "anchor",
            "cutoff",
            "fit_sha",
            "recipe",
            "target_market_prices_used",
            "history_sha",
        )
    }
    proof.update(
        pending_sha=active["pending_sha"],
        settled_days=added,
        applied=[],
        held={},
        unsettled=[],
    )
    dirt = rows.track_code.eq(2).to_numpy(bool)
    take = dirt & rows.field_size.ge(8).to_numpy(bool)
    baseline = stock.copy()
    answer = stock.copy()
    if take.any():
        card = rows.loc[take].reset_index(drop=True)
        z, x = m.enrich(card, history)
        z[m.H] = raw[take]
        new = m.podium(z, x, fit["podium"])
        # Only the global component of the distance and season mixtures changes.
        blend = np.asarray(distance.WEIGHTS)[
            np.searchsorted(distance.LIMITS, card.distance.to_numpy(int))
        ]
        mixed = identity.copy()
        mixed[take] += (1 - blend[:, None]) * (new - raw[take])
        v7, v8, v9, v10, v11, v12, v13 = chain
        held = {}
        p8 = draw.mix(root, v8, v7, rows, sizes, mixed, on_fallback=held.update)
        p9 = pace.mix(root, v9, v8, rows, sizes, p8, on_fallback=held.update)
        # The v10 clock overlay changes turf only.
        p11 = opponent.mix(
            root,
            v11,
            v10,
            rows,
            sizes,
            p9,
            day,
            cutoff,
            form=form,
            on_fallback=held.update,
        )
        p12 = weight.mix(
            root,
            v12,
            v11,
            rows,
            sizes,
            p9,
            p11,
            parent_fallback=dict(held),
            on_fallback=held.update,
        )
        p13 = recent_teacher.mix(
            root,
            v13,
            v12,
            rows,
            sizes,
            p12,
            day,
            cutoff,
            form=form,
            history_receipts=recent,
            parent_fallback=dict(held),
            on_fallback=held.update,
        )
        z[m.BASE] = p13[take]
        z["opp_shift"] = p12[take, 0] - p9[take, 0]
        z["opp_top2_shift"] = p12[take, 1] - p9[take, 1]
        z["conversion_shift"] = p13[take, 0] - stock[take, 0]
        predicted = m.predict(z, fit["params"])
        apply = ~card.race_id.isin(held).to_numpy()
        idx = np.flatnonzero(take)[apply]
        answer[idx] = predicted[apply]
        baseline[idx] = p13[idx]
        proof["applied"] = sorted(card.race_id[apply].unique())
        proof["held"] = {k: v for k, v in held.items() if k in set(card.race_id)}
    tape = rows.loc[dirt, K + ["idm"]].copy()
    tape[m.BASE] = baseline[dirt]
    tape.loc[tape.race_id.map(tape.groupby("race_id").size()).lt(8), "new_place"] = (
        tape.new_top2
    )
    proof["unsettled"] = (
        tape.astype(object).where(tape.notna(), None).to_dict("records")
    )
    c.require(np.array_equal(answer[~take], stock[~take]), "DIRT_RETENTION_SCOPE")
    return answer, proof
