"""Fixed, whole-field BT screen accounting and diagnostic probability metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval/src"))
from horseracing_eval.baselines import harville_topk  # noqa: E402
from horseracing_eval.metrics import ece_equal_mass  # noqa: E402

ARMS = ("control", "candidate")
POLICIES = ("budget1000", "flat100")
BOOT_SEED = 20261104


def normalize(p, race_ids):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 1
        or len(p) != len(race_ids)
        or not np.isfinite(p).all()
        or (p <= 0).any()
    ):
        raise ValueError("Invalid complete-field raw probabilities")
    _, codes = np.unique(np.asarray(race_ids), return_inverse=True)
    return p / np.bincount(codes, weights=p)[codes]


def validate(frame):
    if frame.empty or frame.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("Empty or duplicate complete-field identity")
    for race, g in frame.groupby("race_id", sort=False):
        if g.race_date.nunique() != 1 or g.horse_number.duplicated().any():
            raise ValueError(f"Invalid race metadata: {race}")
        if not np.isclose(g.y_win.sum(), 1.0) or not g.y_win.isin([0, 1]).all():
            raise ValueError("One official unique winner per score race required")
        for arm in ARMS:
            p = g[f"{arm}_p"].to_numpy(float)
            if (
                not np.isfinite(p).all()
                or (p <= 0).any()
                or (p >= 1).any()
                or not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0)
            ):
                raise ValueError("Invalid normalized whole-field probabilities")
    if not np.isfinite(frame.odds.to_numpy(float)).all() or frame.odds.le(0).any():
        raise ValueError("Invalid price")
    if (
        not np.isfinite(frame.payout_yen.to_numpy(float)).all()
        or frame.payout_yen.lt(0).any()
    ):
        raise ValueError("Invalid official/proxy payout")


def select_stakes(frame, p, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown fixed policy")
    p = np.asarray(p, float)
    result = np.zeros(len(frame), dtype=np.int64)
    for positions in frame.groupby("race_id", sort=False).indices.values():
        sub = frame.iloc[positions].copy()
        sub["_ev"] = p[positions] * sub.odds.to_numpy(float)
        selected = sub.loc[sub._ev.gt(1.2)]
        if policy == "budget1000":
            selected = selected.sort_values(
                ["_ev", "horse_number", "horse_id"],
                ascending=[False, True, True],
                kind="stable",
            ).head(10)
        if len(selected):
            local = {idx: pos for idx, pos in zip(sub.index, positions, strict=True)}
            result[[local[i] for i in selected.index]] = (
                100 if policy == "flat100" else 100 * (10 // len(selected))
            )
    return result


def quality(frame, probabilities):
    p, y = np.asarray(probabilities, float), frame.y_win.to_numpy(int)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    result = {
        "winner_nll": float(-np.log(p[y == 1]).mean()),
        "win_ece": float(ece_equal_mass(p, y, bins=10)["ece"]),
        "win_binary_logloss": float(
            -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean()
        ),
        "win_brier": float(np.mean((p - y) ** 2)),
        "n_races": int(frame.race_id.nunique()),
        "n_rows": len(frame),
        "topk_interpretation": "Harville lambda1 implied heads; no top2/3 model trained",
    }
    complete = frame.complete_results.fillna(False).to_numpy(bool)
    for _, positions in frame.groupby("race_id", sort=False).indices.items():
        if len(set(complete[positions])) != 1:
            raise ValueError("Result completeness differs within a race")
    heads = np.full((len(frame), 2), np.nan)
    for positions in frame.groupby("race_id", sort=False).indices.values():
        if complete[positions].all():
            heads[positions] = np.column_stack(
                harville_topk(p[positions].tolist(), lambda2=1.0, lambda3=1.0)
            )
    result["complete_result_races"] = int(frame.loc[complete, "race_id"].nunique())
    result["complete_result_rows"] = int(complete.sum())
    for j, name in enumerate(("top2", "top3")):
        labels = frame.loc[complete, f"y_{name}"].to_numpy(float)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Complete-result labels are missing/invalid")
        pred = np.clip(heads[complete, j], 1e-15, 1 - 1e-15)
        result[f"implied_{name}_logloss"] = (
            float(-(labels * np.log(pred) + (1 - labels) * np.log1p(-pred)).mean())
            if len(pred)
            else None
        )
    return result


def accuracy_pair(frame, b):
    points = {a: quality(frame, frame[f"{a}_p"]) for a in ARMS}
    values = frame[["race_id", "race_date", "y_win"]].copy()
    for arm in ARMS:
        values[arm] = np.where(values.y_win.eq(1), -np.log(frame[f"{arm}_p"]), 0.0)
    race = (
        values.groupby(["race_date", "race_id"], sort=True)[list(ARMS)]
        .sum()
        .reset_index()
    )
    days = race.groupby("race_date", sort=True)[list(ARMS)].sum()
    nr = race.groupby("race_date").size().reindex(days.index).to_numpy()
    interval95 = interval975 = None
    if len(days) > 1:
        count = np.random.default_rng(BOOT_SEED).multinomial(
            len(days), np.full(len(days), 1 / len(days)), size=b
        )
        delta = (count @ (days.candidate - days.control).to_numpy()) / (count @ nr)
        interval95 = np.percentile(delta, [2.5, 97.5]).tolist()
        interval975 = np.percentile(delta, [1.25, 98.75]).tolist()
    differences = {
        k: (
            points["candidate"][k] - points["control"][k]
            if points["candidate"][k] is not None and points["control"][k] is not None
            else None
        )
        for k in (
            "winner_nll",
            "win_ece",
            "win_binary_logloss",
            "win_brier",
            "implied_top2_logloss",
            "implied_top3_logloss",
        )
    }
    return {
        "arms": points,
        "differences": differences,
        "nll_difference_ci95": interval95,
        "nll_difference_ci975": interval975,
        "accuracy_ci_note": "diagnostic intervals; ROI policy family is separate",
    }


def account(frame, p, policy):
    stake = select_stakes(frame, p, policy)
    returned = stake / 100 * frame.payout_yen.to_numpy(float)
    ledger = frame.copy()
    ledger["p"], ledger["ev"] = p, p * frame.odds.to_numpy(float)
    ledger["stake_yen"], ledger["return_yen"] = stake, returned
    ledger["profit_yen"] = returned - stake
    order = (
        ["race_date", "post_time", "race_id"]
        if "post_time" in frame
        else ["race_date", "race_id"]
    )
    races = (
        ledger.groupby(order, sort=True, dropna=False)[
            ["stake_yen", "return_yen", "profit_yen"]
        ]
        .sum()
        .reset_index()
    )
    days = races.groupby("race_date", sort=True)[
        ["stake_yen", "return_yen", "profit_yen"]
    ].sum()
    cumulative = np.r_[0.0, races.profit_yen.cumsum().to_numpy()]
    cost, pay = float(stake.sum()), float(returned.sum())
    point = {
        "n_races": int(frame.race_id.nunique()),
        "n_days": int(frame.race_date.nunique()),
        "n_bets": int((stake > 0).sum()),
        "n_hits": int(((stake > 0) & frame.y_win.eq(1)).sum()),
        "stake_yen": cost,
        "return_yen": pay,
        "profit_yen": pay - cost,
        "roi": pay / cost if cost else None,
        "max_drawdown_yen": float(
            np.max(np.maximum.accumulate(cumulative) - cumulative)
        ),
        "profit_top5_returns_zero_yen": pay
        - cost
        - float(np.sort(returned)[-5:].sum()),
    }
    return point, ledger, races, days


def paired_policy(frame, policy, b):
    records = {a: account(frame, frame[f"{a}_p"].to_numpy(float), policy) for a in ARMS}
    days = records["control"][3].index
    if not days.equals(records["candidate"][3].index):
        raise ValueError("Policy calendar differs")
    points = {a: records[a][0] for a in ARMS}
    nr = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
    roi95 = roi975 = profit95 = profit975 = per95 = per975 = None
    undefined = 0
    if len(days) > 1:
        count = np.random.default_rng(BOOT_SEED).multinomial(
            len(days), np.full(len(days), 1 / len(days)), size=b
        )
        costs, returns = {}, {}
        for a in ARMS:
            costs[a] = count @ records[a][3].stake_yen.to_numpy()
            returns[a] = count @ records[a][3].return_yen.to_numpy()
        valid = (costs["control"] > 0) & (costs["candidate"] > 0)
        undefined = int((~valid).sum())
        dp = (returns["candidate"] - costs["candidate"]) - (
            returns["control"] - costs["control"]
        )
        dr = dp / (count @ nr)
        profit95, profit975 = (
            np.percentile(dp, [2.5, 97.5]).tolist(),
            np.percentile(dp, [1.25, 98.75]).tolist(),
        )
        per95, per975 = (
            np.percentile(dr, [2.5, 97.5]).tolist(),
            np.percentile(dr, [1.25, 98.75]).tolist(),
        )
        if not undefined:
            delta = (
                returns["candidate"] / costs["candidate"]
                - returns["control"] / costs["control"]
            )
            roi95, roi975 = (
                np.percentile(delta, [2.5, 97.5]).tolist(),
                np.percentile(delta, [1.25, 98.75]).tolist(),
            )
    bought = {a: records[a][1].stake_yen.to_numpy() > 0 for a in ARMS}
    turnover = {}
    for name, mask in (
        ("added", bought["candidate"] & ~bought["control"]),
        ("removed", bought["control"] & ~bought["candidate"]),
        ("common", bought["control"] & bought["candidate"]),
    ):
        turnover[name] = {
            "n_bets": int(mask.sum()),
            "n_hits": int(frame.loc[mask, "y_win"].sum()),
        }
    comparison = {
        "roi_difference": points["candidate"]["roi"] - points["control"]["roi"]
        if all(points[a]["roi"] is not None for a in ARMS)
        else None,
        "roi_difference_ci95": roi95,
        "roi_difference_family95_ci": roi975,
        "undefined_roi_replicates": undefined,
        "profit_difference_yen": points["candidate"]["profit_yen"]
        - points["control"]["profit_yen"],
        "profit_difference_ci95_yen": profit95,
        "profit_difference_family95_ci_yen": profit975,
        "profit_difference_per_race_ci95": per95,
        "profit_difference_per_race_family95_ci": per975,
    }
    yearly = {
        str(y): {
            a: account(g.reset_index(drop=True), g[f"{a}_p"].to_numpy(float), policy)[0]
            for a in ARMS
        }
        for y, g in frame.groupby(pd.to_datetime(frame.race_date).dt.year, sort=True)
    }
    return {
        "arms": points,
        "comparison": comparison,
        "by_year": yearly,
        "turnover": turnover,
    }, records
