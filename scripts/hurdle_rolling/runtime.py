"""Version-bound v8 child. The output columns remain P(1), P(1..2), P(1..3)."""

import datetime as dt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from horseracing_eval import stable_forecast as s
from horseracing_training import field_anchor as a
from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
from scripts.jrdb_morning184 import common as c
from . import history, model

BIND = (
    "release_sha",
    "base_release_sha",
    "parent_model",
    "parent_release_sha",
    "track_code",
    "anchor",
    "valid_until",
)


def load(folder, record, day):
    start, end = s.turf_rolling_window(day)
    manifest = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    path = folder / "history.parquet"
    c.require(
        manifest["model"] == s.OBSTACLE_FIELD_MODEL
        and all(manifest[k] == record[k] for k in BIND)
        and manifest["runtime_sha"] == c.file_sha(__file__)
        and manifest["fit_sha"] == fit["fit_sha"]
        and fit["anchor"] == manifest["anchor"] == str(start)
        and fit["valid_until"] == manifest["valid_until"] == str(end)
        and fit["train_from"] == str(start.replace(year=start.year - 3))
        and fit["cutoff"] == str(start - dt.timedelta(days=8))
        and fit["recipe"] == model.RECIPE
        and fit["weight"] == model.WEIGHT
        and fit["target_market_prices_used"] is False
        and fit["model_sha"] == c.file_sha(model.__file__)
        and fit["anchor_sha"] == c.file_sha(a.__file__)
        and fit["history_code_sha"] == c.file_sha(history.__file__)
        and fit["history_sha"] == c.file_sha(path),
        "HURDLE_FIELD_BINDING",
    )
    h = pd.read_parquet(path)
    c.require(
        len(h) == fit["history_rows"]
        and h.race_date.max() == fit["last_settled"]
        and h.track_code.eq(3).all(),
        "HURDLE_FIELD_LEDGER",
    )
    return fit, h


@threadpool_limits.wrap(limits=1)
def predict(root, release, rows, day, cutoff):
    folder = s.obstacle_field_path(root, day, "manifest").parent
    fit, h = load(folder, release, day)
    parent = c.sealed(c.read(s.obstacle_halfyear_release_path(root)), "release_sha")
    c.require(
        parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"],
        "HURDLE_FIELD_PARENT",
    )
    base, proof = v8.predict(root, parent, rows, day, cutoff)
    settled = history.extend(h, day, cutoff, proof)
    ledger = a.prepare(settled)
    out = base.copy()
    joint, counts, held = [], {}, []
    for rid, field in rows.reset_index(drop=True).groupby("race_id", sort=False):
        idx = field.index
        if (
            len(field) < 4
            or field.idm.isna().any()
            or not field.joken_code.isin(["A3", "OP"]).all()
            or not field.field_size.eq(len(field)).all()
        ):
            held.append(rid)
            continue
        q = field.assign(op=field.joken_code.eq("OP").astype(float))
        frame = a.features(q, ledger)
        counts[rid] = int(frame.two.sum())
        if not counts[rid]:
            continue
        anchor = a.anchor(frame, base[idx], fit["params"])
        adjusted = model.predict(frame, anchor, fit["models"])
        c.require(
            np.isfinite(adjusted).all()
            and model.mass(adjusted).min() >= 0
            and np.allclose(adjusted.sum(0), [1, 2, 3], rtol=0, atol=1e-9),
            "HURDLE_FIELD_PROBABILITY",
        )
        out[idx] = adjusted
        if not frame.op.iloc[0]:
            joint.append(rid)
    return out, {
        **proof,
        "field_fit_sha": fit["fit_sha"],
        "field_recipe": model.RECIPE,
        "field_history_last": settled.race_date.max(),
        "field_history_rows": len(settled),
        "field_joint": joint,
        "field_two": counts,
        "field_held": held,
    }
