"""Raw probability quality and paired, day-block research comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass

from .records import ContractError

KEYS = ["race_id", "horse_id"]


def _started(rows):
    df = rows.copy()
    if "entry_status" in df:
        df = df[~df.entry_status.isin(["cancelled", "excluded"])].copy()
    if df.duplicated(KEYS).any():
        raise ContractError("duplicate full horse key")
    if "horse_number" in df and df.duplicated(["race_id", "horse_number"]).any():
        raise ContractError("duplicate horse number")
    return df


def _complete(rows, probability="p_raw"):
    df = _started(rows)
    if df.empty:
        return df, {"input_races": 0, "incomplete_races": 0}
    p = pd.to_numeric(df[probability], errors="coerce")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ContractError("probabilities must be finite in [0,1]")
    df["p_raw"] = p
    if "won" not in df:
        df["won"] = np.where(
            df["finish_order"].notna(), (df["finish_order"] == 1).astype(float), np.nan
        )
        if "result_status" in df:
            df.loc[df.result_status.isin(["stopped", "disqualified"]), "won"] = 0.0
    label = pd.to_numeric(df.won, errors="coerce")
    known = label.isin([0, 1])
    if "complete_results" in df:
        known &= df.complete_results.fillna(False).astype(bool)
    if "label_known" in df:
        known &= df.label_known.fillna(False).astype(bool)
    good = known.groupby(df.race_id).transform("all")
    funnel = {
        "input_races": int(df.race_id.nunique()),
        "incomplete_races": int(df.loc[~good, "race_id"].nunique()),
    }
    df = df[good].copy()
    df["won"] = label.loc[df.index].astype(float)
    sums = df.groupby("race_id").p_raw.transform("sum")
    if (sums <= 0).any():
        raise ContractError("zero race probability sum")
    df["p_normalized"] = df.p_raw / sums
    return df, funnel


def ensemble_predictions(rows, seeds):
    if rows.empty or sorted(rows.seed.unique()) != sorted(seeds):
        raise ContractError("full registered seed set required")
    frames = [
        _started(rows.loc[rows.seed == seed].sort_values(KEYS).reset_index(drop=True))
        for seed in seeds
    ]
    first = frames[0]
    for frame in frames[1:]:
        shared = [c for c in first if c not in {"p_raw", "p_normalized", "seed"}]
        if not frame[shared].equals(first[shared]):
            raise ContractError("seed predictions have different fields or labels")
    result = first.drop(columns=["seed", "p_normalized"], errors="ignore").copy()
    result["p_raw"] = np.mean(np.vstack([f.p_raw.to_numpy(float) for f in frames]), axis=0)
    return result


def _race_losses(df):
    wins = df.groupby("race_id").won.sum()
    eligible = wins[wins == 1].index
    winners = df[(df.won == 1) & df.race_id.isin(eligible)].copy()
    if "_single_winner" in winners:
        winners = winners.loc[winners._single_winner].copy()
    winners["nll"] = -np.log(np.clip(winners.p_normalized, 1e-15, 1 - 1e-15))
    return winners[["race_id", "race_date", "nll"]]


def _summary(df, funnel=None, *, full_field=True):
    empty = {
        "winner_nll": None,
        "logloss": None,
        "brier": None,
        "ece": None,
        "mean_sum_p": None,
        "n_races": 0,
        "n_horses": 0,
        "n_nll_races": 0,
        "funnel": funnel,
    }
    if df.empty:
        return empty
    losses = _race_losses(df)
    p = np.clip(df.p_raw.to_numpy(float), 1e-15, 1 - 1e-15)
    y = df.won.to_numpy(float)
    return {
        "winner_nll": float(losses.nll.mean()) if len(losses) else None,
        "logloss": float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))),
        "brier": float(np.mean((df.p_raw.to_numpy(float) - y) ** 2)),
        "ece": float(ece_equal_mass(df.p_raw, y, bins=10)["ece"]),
        "mean_sum_p": float(df.groupby("race_id").p_raw.sum().mean()) if full_field else None,
        "n_races": int(df.race_id.nunique()),
        "n_horses": len(df),
        "n_nll_races": len(losses),
        "funnel": funnel,
    }


def _diagnostics(df):
    """Keep full-field normalization before selecting diagnostic horse subsets."""
    diagnostic = {
        "by_year": {},
        "subgroups": {},
        "market": {
            "probability": None,
            "popularity": None,
            "probability_missing_reason": "NO_VALID_ODDS",
            "popularity_missing_reason": "NO_VALID_POPULARITY",
        },
    }
    if df.empty:
        diagnostic["missing_reason"] = "NO_COMPLETE_RACES"
        return diagnostic
    source = df.copy()
    source["_single_winner"] = source.groupby("race_id").won.transform("sum").eq(1)
    for year, part in source.groupby(pd.to_datetime(source.race_date).dt.year):
        diagnostic["by_year"][str(year)] = _summary(part)
    if "is_debut" in source:
        values = pd.to_numeric(source.is_debut, errors="coerce")
        diagnostic["subgroups"]["experience"] = {
            name: _summary(source.loc[mask], full_field=False)
            for name, mask in {
                "debut": values.eq(1),
                "experienced": values.eq(0),
                "unknown": ~values.isin([0, 1]),
            }.items()
        }
    else:
        diagnostic["subgroups"]["experience"] = None
    if "days_since_last" in source:
        values = pd.to_numeric(source.days_since_last, errors="coerce")
        valid = np.isfinite(values) & values.ge(0)
        diagnostic["subgroups"]["rest"] = {
            name: _summary(source.loc[mask], full_field=False)
            for name, mask in {
                "under56": valid & values.lt(56),
                "at_least56": valid & values.ge(56),
                "unknown": ~valid,
            }.items()
        }
    else:
        diagnostic["subgroups"]["rest"] = None
    if "track_type" in source:
        values = source.track_type.astype(str).str.lower()
        turf, dirt = values.isin(["芝", "turf"]), values.isin(["ダ", "ダート", "dirt"])
        diagnostic["subgroups"]["surface"] = {
            name: _summary(source.loc[mask], full_field=False)
            for name, mask in {"turf": turf, "dirt": dirt, "unknown": ~(turf | dirt)}.items()
        }
    else:
        diagnostic["subgroups"]["surface"] = None
    diagnostic["subgroups"]["missing_reason"] = {
        name: "MISSING_METADATA"
        for name in ("experience", "rest", "surface")
        if diagnostic["subgroups"][name] is None
    }
    if "odds" in source:
        odds = pd.to_numeric(source.odds, errors="coerce")
        valid = (np.isfinite(odds) & odds.ge(1)).groupby(source.race_id).transform("all")
        market = source.loc[valid].copy()
        if not market.empty:
            market["p_raw"] = 1 / odds.loc[market.index]
            market["p_raw"] /= market.groupby("race_id").p_raw.transform("sum")
            market["p_normalized"] = market.p_raw
            diagnostic["market"]["probability"] = {
                **_summary(market),
                "definition": "normalized_inverse_odds",
                "n_missing_races": int(source.loc[~valid, "race_id"].nunique()),
            }
            diagnostic["market"]["probability_missing_reason"] = None
    rank = next((name for name in ("popularity", "odds_rank") if name in source), None)
    if rank:
        values = pd.to_numeric(source[rank], errors="coerce")
        valid = (
            (np.isfinite(values) & values.ge(1) & values.eq(np.floor(values)))
            .groupby(source.race_id)
            .transform("all")
        )
        favorites = source.loc[valid & values.eq(1)]
        counts = favorites.groupby("race_id").size()
        favorites = favorites.loc[favorites.race_id.isin(counts[counts.eq(1)].index)]
        if not favorites.empty:
            diagnostic["market"]["popularity"] = {
                "definition": rank + "_equal_1",
                "favorite_hit_rate": float(favorites.won.mean()),
                "n_races": int(favorites.race_id.nunique()),
            }
            diagnostic["market"]["popularity_missing_reason"] = None
    return diagnostic


def evaluate_predictions(rows, probability="p_raw"):
    df, funnel = _complete(rows, probability)
    return {**_summary(df, funnel), "diagnostics": _diagnostics(df)}


def paired_metrics(candidate, control, *, b=20000, seed=20261110, bootstrap=True):
    ca, co = [_started(x).sort_values(KEYS).reset_index(drop=True) for x in (candidate, control)]
    required = KEYS + [c for c in ("horse_number", "won", "race_date") if c in ca and c in co]
    if not ca[required].equals(co[required]):
        raise ContractError("paired fields/labels differ")
    a, c = evaluate_predictions(ca), evaluate_predictions(co)
    out = {
        "candidate": a,
        "control": c,
        "family_size": 5,
        "confidence": 0.99,
        "b": b,
        "bootstrap_seed": seed,
        "ci_low": None,
        "ci_high": None,
    }
    for name, key in (
        ("nll", "winner_nll"),
        ("logloss", "logloss"),
        ("brier", "brier"),
        ("ece", "ece"),
        ("mean_sum_p", "mean_sum_p"),
    ):
        out["delta_" + name] = None if a[key] is None or c[key] is None else a[key] - c[key]
    ac, _ = _complete(ca)
    cc, _ = _complete(co)
    al, cl = _race_losses(ac), _race_losses(cc)
    paired = al.merge(cl, on=["race_id", "race_date"], suffixes=("_a", "_c"), validate="one_to_one")
    if len(paired) != len(al) or len(paired) != len(cl):
        raise ContractError("paired metric eligibility differs")
    if bootstrap and paired.race_date.nunique() >= 2:
        paired["difference"] = paired.nll_a - paired.nll_c
        by_day = paired.groupby("race_date").difference.agg(["sum", "size"])
        keys = sorted(str(k)[:10] for k in by_day.index)
        by_day.index = by_day.index.astype(str).str[:10]
        ci = race_block_ratio_bootstrap_ci_v1(
            by_day.loc[keys, "sum"].to_numpy(),
            by_day.loc[keys, "size"].to_numpy(),
            keys,
            b=b,
            seed=seed,
            alpha=0.01,
        )
        one = ci.row(0)
        out["ci_low"], out["ci_high"] = one.ci_low, one.ci_high
    out["support"] = (
        out["ci_high"] is not None
        and out["ci_high"] < 0
        and out["delta_logloss"] <= 0
        and out["delta_ece"] <= 0.001
        and abs(out["delta_mean_sum_p"]) <= 0.01
    )
    return out
