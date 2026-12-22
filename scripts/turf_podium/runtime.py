"""Dated, verified 25% turf correction. Keep the full v30 path for dirt."""

import datetime as dt
import numpy as np
from horseracing_eval import stable_forecast as s
from scripts.jrdb_morning184 import common as c
from . import model, features

BIND = (
    "anchor",
    "valid_until",
    "parent_model",
    "parent_release_sha",
    "base_release_sha",
    "release_sha",
)
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]


def load(folder, active, day):
    start, end = s.turf_rolling_window(day)
    manifest = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    c.require(
        manifest["model"] == active["model_version"] == s.TURF_PODIUM_MODEL
        and all(manifest[k] == active[k] for k in BIND)
        and manifest["runtime_sha"] == c.file_sha(__file__)
        and manifest["features_sha"] == c.file_sha(features.__file__)
        and manifest["fit_sha"] == fit["fit_sha"]
        and fit["model_sha"] == c.file_sha(model.__file__)
        and fit["anchor"] == manifest["anchor"] == str(start)
        and fit["valid_until"] == manifest["valid_until"] == str(end)
        and fit["train_from"] == str(start.replace(year=start.year - 3))
        and fit["cutoff"] == str(start - dt.timedelta(days=8))
        and fit["target_market_prices_used"] is False
        and fit["recipe"] == model.RECIPE
        and fit["weight"] == model.WEIGHT
        and fit["model"]["spec"]["features"] == model.FEATURES,
        "TURF_PODIUM_BINDING",
    )
    return fit


def correct(root, active, parent, rows, day, cutoff, form, recent, stock, turf):
    c.require(
        parent["model_version"] == active["parent_model"] == s.DIRT_ROLLING_MODEL
        and parent["release_sha"] == active["parent_release_sha"]
        and parent["base_release_sha"] == active["base_release_sha"],
        "TURF_PODIUM_PARENT",
    )
    folder = s.turf_podium_path(root, day, "manifest").parent
    fit = load(folder, active, day)
    proof = {
        k: fit[k]
        for k in (
            "anchor",
            "cutoff",
            "fit_sha",
            "recipe",
            "weight",
            "target_market_prices_used",
        )
    }
    mask = rows.track_code.eq(1) & rows.field_size.ge(8)
    take = (mask & rows.race_id.isin(turf["applied"])).to_numpy(bool)
    held = sorted(set(rows.loc[mask & ~take, "race_id"]))
    result = stock.copy()
    proof.update(applied=[], held=held)
    if take.any():
        card = rows.loc[take].reset_index(drop=True)
        z = features.build(card, day, cutoff, form, recent)
        c.require(
            z[KEYS].equals(card[KEYS])
            and z.track_code.eq(1).all()
            and z.race_date.eq(str(day)).all()
            and set(model.INPUTS) <= set(z),
            "TURF_PODIUM_KEYS",
        )
        result[take] = model.correct(z, stock[take], fit)
        proof["applied"] = sorted(card.race_id.unique())
    c.require(np.array_equal(result[~take], stock[~take]), "TURF_PODIUM_SCOPE")
    return result, proof
