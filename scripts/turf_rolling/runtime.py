"""Frozen three-year turf correction on the selected flat foundation."""

import datetime as dt

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c

SHAPES = {"10": (48, 4), "13": (3, 4), "15": (6, 4), "16": (2, 4)}
BIND = (
    "anchor",
    "valid_until",
    "parent_model",
    "parent_release_sha",
    "base_release_sha",
    "release_sha",
)


def load(folder, active, day):
    start, until = s.turf_rolling_window(day)
    manifest = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    fit = c.sealed(c.read(folder / "fit.json"), "fit_sha")
    path = folder / "ledger.parquet"
    c.require(
        active["model_version"] == manifest["model"] == s.TURF_ROLLING_MODEL
        and all(active[k] == manifest[k] for k in BIND)
        and manifest["runtime_sha"] == c.file_sha(__file__)
        and manifest["fit_sha"] == fit["fit_sha"]
        and fit["anchor"] == manifest["anchor"] == start.isoformat()
        and fit["valid_until"] == manifest["valid_until"] == until.isoformat()
        and fit["train_from"] == start.replace(year=start.year - 3).isoformat()
        and fit["cutoff"] == (start - dt.timedelta(days=8)).isoformat()
        and fit["recipe"] == "all_3"
        and fit["target_market_prices_used"] is False
        and fit["ledger_sha"] == c.file_sha(path),
        "TURF_ROLLING_BINDING",
    )
    ledger = pd.read_parquet(path)
    stats = fit["folds"][fit["anchor"]]
    c.require(
        len(ledger) == stats["rows"]
        and ledger.race_id.nunique() == stats["races"]
        and not ledger.duplicated(["race_id", "horse_number"]).any()
        and ledger.track_code.eq(1).all()
        and ledger.race_date.between(fit["train_from"], fit["cutoff"]).all()
        and ledger.race_date.min() == stats["first"]
        and ledger.race_date.max() == stats["last"],
        "TURF_ROLLING_LEDGER",
    )
    b = {k: np.asarray(v, float) for k, v in fit["coefficients"].items()}
    c.require(
        b.keys() == SHAPES.keys()
        and all(b[k].shape == v and np.isfinite(b[k]).all() for k, v in SHAPES.items()),
        "TURF_ROLLING_COEFFICIENTS",
    )
    return fit, b, ledger


def correct(
    root, active, annual, rows, sizes, day, cutoff, form, recent_formal, pace_out, stock
):
    from scripts.jrdb_archive200 import (
        stable_turf_clock_release as v10,
        stable_recent_teacher_flat_release as v13,
        stable_turf_matchup_amplified_release as v14,
        stable_turf_connection_release as v15,
        stable_turf_clock_profile_release as v16,
    )

    c.require(
        annual["model"] == active["parent_model"]
        and annual["release_sha"] == active["parent_release_sha"],
        "TURF_ROLLING_WRONG_PARENT",
    )
    folder = s.turf_rolling_path(root, day, "manifest").parent
    fit, b, ledger = load(folder, active, day)
    proof = {
        k: fit[k]
        for k in ("anchor", "fit_sha", "cutoff", "recipe", "target_market_prices_used")
    }
    turf = rows.track_code.eq(1).fillna(False)
    if not turf.any():
        return stock, {**proof, "applied": [], "held": {}}
    _, meta, history = v10.verify_release(
        root, c.sealed(c.read(v10.release_path(root)), "release_sha")
    )
    p10, held, _ = v10.apply(
        rows,
        sizes,
        pace_out,
        b["10"],
        day,
        cutoff,
        form=form,
        metadata=meta,
        history=history,
    )
    p13, skipped, _ = v13.apply(
        rows,
        sizes,
        p10,
        day,
        cutoff,
        form=form,
        archive=None,
        members=[],
        coefficients={"turf": b["13"]},
        parent_fallback=held,
    )
    held = {**skipped, **held}
    p14, skipped, _ = v14.apply(rows, sizes, p13, p10, parent_fallback=held)
    # The locked recipe keeps v13 on an unsafe doubling and continues with v15.
    limited = sorted(
        k for k, v in skipped.items() if v == "TURF_AMPLIFIED_INVALID_PROBABILITIES"
    )
    held = {**{k: v for k, v in skipped.items() if k not in limited}, **held}
    p15, skipped, _ = v15.apply(rows, sizes, p14, ledger, b["15"], parent_fallback=held)
    held = {**skipped, **held}
    sha = c.sealed(c.read(v16.release_path(root)), "release_sha")["history_release_sha"]
    try:
        facts, receipts = v16._history(root, day, cutoff, sha, form, recent_formal)
    except (ValueError, OSError, KeyError, TypeError):
        facts, receipts = None, []
    p16, skipped, _ = v16.apply(rows, sizes, p15, facts, b["16"], parent_fallback=held)
    held = {**skipped, **held}
    use = turf & ~rows.race_id.isin(held)
    revised = stock.copy()
    mask = use.to_numpy(bool)
    revised[mask] = p16[mask]
    c.require(
        v13.previous.draw._valid(revised, np.r_[0, np.cumsum(sizes)[:-1]]),
        "TURF_ROLLING_INVALID_FIELD",
    )
    return revised, {
        **proof,
        "applied": sorted(set(rows.race_id[use])),
        "held": held,
        "limited": limited,
        "formal_sed": receipts,
    }
