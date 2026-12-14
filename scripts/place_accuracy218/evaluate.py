"""Paired evaluation of place-head arms (top2 / top3) against the registered recipe.

Primary metric: all-horse raw BCE = sum of per-horse losses / starters, no within-race normalisation.
A k-seed model is compared bundle against bundle (independent seed sets), never by ``sd / sqrt(k)``.
Research only: reads the fits of ``fit.py``; the rule is ``protocol.json``, whose hash is checked
before anything is scored.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass

from . import fit as F

HERE = Path(__file__).resolve().parent


def protocol():
    raw = (HERE / "protocol.json").read_bytes()
    F.require(
        hashlib.sha256(raw).hexdigest()
        == (HERE / "protocol.hash.txt").read_text().strip(),
        "PROTOCOL_CHANGED",
    )
    return json.loads(raw)


def amendment(name):
    """A dated change to one part of the rule; bound to the protocol and to the verdicts it follows."""
    raw = (HERE / f"amendment-{name}.json").read_bytes()
    F.require(
        hashlib.sha256(raw).hexdigest()
        == (HERE / f"amendment-{name}.hash.txt").read_text().strip(),
        "AMENDMENT_CHANGED",
    )
    value = json.loads(raw)
    F.require(
        value["amends_protocol_sha"]
        == (HERE / "protocol.hash.txt").read_text().strip(),
        "AMENDMENT_PROTOCOL_DIFFERS",
    )
    for file, sha in {
        **value["prior_verdicts"],
        **value.get("read_before", {}),
    }.items():
        F.require(
            hashlib.sha256((F.ART / "evaluation" / file).read_bytes()).hexdigest()
            == sha,
            "PRIOR_VERDICT_CHANGED",
        )
    return value


PROTOCOL = protocol()
BUNDLES = tuple(tuple(b) for b in PROTOCOL["bundles"])
WINDOWS = {name: tuple(span) for name, span in PROTOCOL["windows"].items()}
MARGIN = PROTOCOL["guards"]["margin"]
KEYS = ["race_id", "horse_id", "horse_number"]
BOOTSTRAP = {"b": 20000, "seed": 20261214}
EPS = 1e-15


def bce(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def bundle(arm, head, years, seeds):
    """Rows of ``years`` with ``p`` = mean over ``seeds`` and ``y`` = the head's label."""
    parts = []
    for year in years:
        frames = [pd.read_parquet(F.out_path(arm, head, year, seed)) for seed in seeds]
        first = frames[0]
        for other in frames[1:]:
            F.require(other[KEYS].equals(first[KEYS]), "SEED_ROWS_DIFFER")
        out = first[F.KEEP].copy()
        out["p"] = np.mean([f.p_raw.to_numpy(float) for f in frames], axis=0)
        parts.append(out)
    frame = pd.concat(parts, ignore_index=True)
    frame["y"] = F.labels_of(frame, head)
    frame["day"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    return frame


def years_of(window):
    first, last = WINDOWS[window]
    return list(range(first, last + 1))


def by_day(frame, values):
    """(sorted day keys, per-day sum of ``values``, per-day starters)."""
    table = (
        pd.DataFrame({"day": frame.day.to_numpy(), "v": values, "n": 1.0})
        .groupby("day", sort=True)
        .sum()
    )
    return list(table.index), table.v.to_numpy(float), table.n.to_numpy(float)


def paired(candidate, baseline, mask=None, alpha=0.05):
    """Per-bundle paired BCE difference (candidate - baseline) on identical rows.

    One day axis and one set of block draws serve every bundle; the shared sampling part is
    therefore not divided by the number of bundles.
    """
    F.require(len(candidate) == len(baseline) and len(candidate) >= 2, "BUNDLE_COUNT")
    nums, days, den, points = [], None, None, []
    for c, b in zip(candidate, baseline, strict=True):
        F.require(
            c[KEYS].equals(b[KEYS]) and np.array_equal(c.y, b.y), "PAIRED_ROWS_DIFFER"
        )
        keep = np.ones(len(c), bool) if mask is None else mask(c)
        if not keep.any():
            return None  # a stratum with no rows in this window: nothing to score
        diff = (bce(c.p, c.y) - bce(b.p, b.y))[keep]
        days, num, den = by_day(c.loc[keep], diff)
        nums.append(num)
        points.append(num.sum() / den.sum())
    mean_num = np.mean(nums, axis=0)
    boot = race_block_ratio_bootstrap_ci_v1(
        mean_num, den, days, alpha=alpha, **BOOTSTRAP
    ).row(0)
    return {
        "alpha": alpha,
        "point": float(np.mean(points)),
        "by_bundle": [float(x) for x in points],
        "bundle_sd": float(np.std(points, ddof=1)),
        "sampling_se": float(np.std(boot.replicates, ddof=1)),
        "sampling_low": boot.ci_low,
        "sampling_high": boot.ci_high,
        "days": len(days),
        "races": int(candidate[0].loc[keep].race_id.nunique()),
        "horses": int(keep.sum()),
    }


def total_interval(result):
    """Add the retraining component: bundle SD / sqrt(bundles), Student-t on its few degrees of freedom."""
    k, alpha = len(result["by_bundle"]), result["alpha"]
    t = _t_quantile(1 - alpha / 2, k - 1)
    pad = t * result["bundle_sd"] / k**0.5
    low = result["point"] - float(
        np.hypot(result["point"] - result["sampling_low"], pad)
    )
    high = result["point"] + float(
        np.hypot(result["sampling_high"] - result["point"], pad)
    )
    z = statistics.NormalDist().inv_cdf(1 - alpha / 2)
    se = float(np.hypot(result["sampling_se"], pad / z))
    return {"low": low, "high": high, "se_total": se, "seed_pad": pad}


def _t_quantile(q, dof):
    from scipy import stats

    return float(stats.t.ppf(q, dof))


def null_noise(head, window, arm="BASE"):
    """Retraining and sampling spread of 'registered recipe vs itself with other seeds' (true effect 0)."""
    frames = [bundle(arm, head, years_of(window), seeds) for seeds in BUNDLES]
    days, _, den = by_day(frames[0], np.zeros(len(frames[0])))
    losses = [by_day(f, bce(f.p, f.y))[1] for f in frames]
    level = [float(x.sum() / den.sum()) for x in losses]
    pairs = [(i, j) for i in range(len(frames)) for j in range(i + 1, len(frames))]
    nums = np.array([losses[i] - losses[j] for i, j in pairs])
    boot = race_block_ratio_bootstrap_ci_v1(
        nums, np.tile(den, (len(pairs), 1)), days, **BOOTSTRAP
    )
    sampling = np.nanstd(boot.replicates, axis=1, ddof=1)
    bundle_sd = float(np.std(level, ddof=1))
    return {
        "head": head,
        "window": window,
        "bce_by_bundle": level,
        "bce_mean": float(np.mean(level)),
        "bundle_sd": bundle_sd,
        "pair_retraining_sd": float(2**0.5 * bundle_sd),
        "pair_sampling_se": float(np.sqrt(np.mean(sampling**2))),
        "days": len(days),
        "races": int(frames[0].race_id.nunique()),
        "horses": len(frames[0]),
    }


def ece(frame):
    return float(
        ece_equal_mass(frame.p.to_numpy(float), frame.y.to_numpy(float), bins=10)["ece"]
    )


def three_way(result):
    """Harm guard on a 95% total interval: PASS / FAIL / INCONCLUSIVE against the fixed margin."""
    if result is None:
        return {"state": "NO_ROWS"}
    F.require(result["alpha"] == 0.05, "GUARD_ALPHA")
    total = total_interval(result)
    state = (
        "PASS"
        if total["high"] < MARGIN
        else "FAIL"
        if total["low"] > MARGIN
        else "INCONCLUSIVE"
    )
    return {
        "state": state,
        "point": result["point"],
        "low": total["low"],
        "high": total["high"],
    }


SIZES = {"<=4": (0, 4), "5-7": (5, 7), "8+": (8, 99)}


def size_mask(name):
    low, high = SIZES[name]
    return lambda frame: frame.field_size.between(low, high).to_numpy()


def year_mask(year):
    return lambda frame: frame.day.str[:4].eq(str(year)).to_numpy()


def _order_table(top2, top3, win):
    """One row per horse with the three probabilities, joined by key (never by position).

    Refuses anything that could hide a violation: missing, surplus, duplicated or null keys,
    a horse number that differs between the frames, a probability that is not a finite 0..1.
    """
    keys = ["race_id", "horse_id"]
    for part, column in ((top2, "p"), (top3, "p"), (win, "p_raw")):
        F.require(
            not part[keys].isna().any().any() and not part.duplicated(keys).any(),
            "ORDER_KEYS_INVALID",
        )
        values = part[column].to_numpy(float)
        F.require(
            bool(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()),
            "ORDER_PROBABILITY_INVALID",
        )
    F.require(len(top2) == len(top3) == len(win), "ORDER_ROWS_DIFFER")
    table = top2[keys + ["horse_number", "p"]].merge(
        top3[keys + ["horse_number", "p"]],
        on=keys,
        suffixes=("2", "3"),
        validate="one_to_one",
    )
    numbered = "horse_number" in win
    table = table.merge(
        win[keys + ["p_raw"] + (["horse_number"] if numbered else [])],
        on=keys,
        validate="one_to_one",
    )
    F.require(len(table) == len(top2), "ORDER_ROWS_DIFFER")
    same = table.horse_number2.astype(float).eq(table.horse_number3.astype(float))
    if numbered:
        same &= table.horse_number.astype(float).eq(table.horse_number2.astype(float))
    F.require(bool(same.all()), "ORDER_HORSE_NUMBER_DIFFERS")
    return table


def order_rate(top2, top3, win):
    """Share of races in which win <= top2 <= top3 holds for every horse.

    It is the share of races where both place heads could be shown together consistently.
    """
    table = _order_table(top2, top3, win)
    bad = (table.p_raw > table.p2) | (table.p2 > table.p3)
    return float(1 - bad.groupby(table.race_id).any().mean())


def order_breakdown(top2, top3, win):
    """Report only: which inequality breaks, in how many races, by year and by how much."""
    table = _order_table(top2, top3, win)
    first, second = table.p_raw > table.p2, table.p2 > table.p3
    race = pd.DataFrame(
        {
            "first": first.groupby(table.race_id).any(),
            "second": second.groupby(table.race_id).any(),
        }
    )
    both = race["first"] | race["second"]
    gap = (table.p_raw - table.p2)[first]
    return {
        "races": len(race),
        "races_win_above_top2": int(race["first"].sum()),
        "races_top2_above_top3": int(race["second"].sum()),
        "races_any": int(both.sum()),
        "share_any": float(both.mean()),
        "share_any_by_year": {
            year: float(part.mean()) for year, part in both.groupby(race.index.str[:4])
        },
        "median_gap_win_minus_top2": float(gap.median()) if len(gap) else None,
        "max_gap_win_minus_top2": float(gap.max()) if len(gap) else None,
    }


def normalise(frame, total):
    """N2: scale a race so its probabilities sum to ``total``, capped at 1 (water-filling)."""
    out = frame.copy()
    p = out.p.to_numpy(float).copy()
    for index in out.groupby("race_id", sort=False).indices.values():
        q, free, left = p[index].copy(), np.ones(len(index), bool), float(total)
        for _ in range(len(index)):
            mass = q[free].sum()
            if mass <= 0 or left <= 0:
                break
            scaled = q[free] * left / mass
            over = scaled > 1
            if not over.any():
                q[free] = scaled
                break
            fixed = np.flatnonzero(free)[over]
            q[fixed], free[fixed] = 1.0, False
            left = total - (~free).sum()
        p[index] = q
    out["p"] = p
    return out
