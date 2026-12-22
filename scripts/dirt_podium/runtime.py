"""Dated dirt correction over v31, preserving turf and ineligible fields."""

import datetime as dt
import numpy as np
from horseracing_eval import stable_forecast as s
from scripts.jrdb_morning184 import common as c
from scripts.turf_podium import model as shared, features as common_features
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
        manifest["model"] == active["model_version"] == s.DIRT_PODIUM_MODEL
        and all(manifest[k] == active[k] for k in BIND)
        and manifest["runtime_sha"] == c.file_sha(__file__)
        and manifest["features_sha"] == c.file_sha(features.__file__)
        and manifest["fit_sha"] == fit["fit_sha"]
        and fit["turf_model_sha"] == c.file_sha(shared.__file__)
        and manifest["common_features_sha"] == c.file_sha(common_features.__file__)
        and fit["model_sha"] == c.file_sha(model.__file__)
        and fit["anchor"] == manifest["anchor"] == str(start)
        and fit["valid_until"] == manifest["valid_until"] == str(end)
        and fit["train_from"] == str(start.replace(year=start.year - 3))
        and fit["cutoff"] == str(start - dt.timedelta(days=8))
        and fit["target_market_prices_used"] is False
        and fit["recipe"] == model.RECIPE
        and fit["weight"] == model.WEIGHT
        and fit["model"]["spec"]["features"] == model.FEATURES,
        "DIRT_PODIUM_BINDING",
    )
    return fit


def correct(root, active, parent, rows, day, cutoff, form, recent, stock, dirt):
    c.require(
        parent["model_version"] == active["parent_model"] == s.TURF_PODIUM_MODEL
        and parent["release_sha"] == active["parent_release_sha"]
        and parent["base_release_sha"] == active["base_release_sha"],
        "DIRT_PODIUM_PARENT",
    )
    folder = s.dirt_podium_path(root, day, "manifest").parent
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
    mask = rows.track_code.eq(2) & rows.field_size.ge(8)
    take = (mask & rows.race_id.isin(dirt["applied"])).to_numpy(bool)
    held = sorted(set(rows.loc[mask & ~take, "race_id"]))
    result = stock.copy()
    proof.update(applied=[], held=held)
    if take.any():
        card = rows.loc[take].reset_index(drop=True)
        z = features.build(card, day, cutoff, form, recent)
        c.require(
            z[KEYS].equals(card[KEYS])
            and z.track_code.eq(2).all()
            and z.race_date.eq(str(day)).all()
            and set(model.INPUTS) <= set(z),
            "DIRT_PODIUM_KEYS",
        )
        result[take] = model.correct(z, stock[take], fit)
        proof["applied"] = sorted(card.race_id.unique())
    c.require(np.array_equal(result[~take], stock[~take]), "DIRT_PODIUM_SCOPE")
    return result, proof
