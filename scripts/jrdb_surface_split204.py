"""Separate first-surface group calibration from sire-based ranking within the group."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from scripts import jrdb_surface_switch_clock204 as S

C, E, F = S.C, S.E, S.F
ART = C.ROOT / "artifacts"
OUT = ART / "sk-10am-first-surface-split204-20261125"
REG = OUT / "registration.json"
OOF = ART / "sk-10am-blend209/blend-model.json"
COMPOSITE = ART / "sk-10am-composite-objective-20261123/protocol.json"
ARMS = ("current204", "first_surface_group", "first_surface_sire")
L2 = 16.0


def register():
    upstream = S.registration()
    prepared = S.prepared(upstream)
    oof, comp = C.read(OOF), C.read(COMPOSITE)
    previous = C.sealed(C.read(S.OUT / "report.json"), "report_sha")
    assert previous["fixed_current204_replayed_exactly"]
    assert E.verified(previous["registration"]) == S.REG
    assert comp["fixed"]["SK_share"] == upstream["fixed"]["conditional_weight"]
    assert comp["fixed"]["calibration_exponent"] == upstream["fixed"]["calibration"]
    for year in (2021, 2022, 2023):
        bound = comp["parent_OOF_cutoffs"][str(year)]
        assert bound["old112_through"] < f"{year}-01-01"
        assert bound["market_training_before"] == f"{year}-01-01"
    C.write(REG, C.seal({
        "registered_at": dt.datetime.now(dt.UTC).isoformat(),
        "implementation": E.as_ref(Path(__file__).resolve()),
        "surface_registration": E.as_ref(S.REG), "surface_preparation": E.as_ref(S.OUT / "preparation.json"),
        "features": prepared["features"], "historical_base": previous["predictions"],
        "oof_registration": E.as_ref(OOF), "composite_protocol": E.as_ref(COMPOSITE),
        "oof": oof["oof"], "oof_parts": comp["oof_components"],
        "evaluation_input": upstream["pins"]["source"]["evaluation"], "payouts": upstream["payouts"],
        "fixed": upstream["fixed"], "training_years": [2021, 2022, 2023], "arms": list(ARMS),
        "group_model": "One logit intercept on total first-surface win share, race-level binary logloss",
        "sire_model": "One logit slope on past sire clock, when group can rank two or more horses. Conditional race NLL.",
        "strength": {"penalty_each": L2, "sire_scale_min": 0.05, "sire_clip": 3.0},
        "application": "Final calibrated win values; preserve full-field raw mass, and for sire arm preserve group mass and non-group values",
        "history": "Evaluation races were used in earlier experiments. JRDB 10am quotes; archived UKC timestamps unproven.",
        "bet_policy": upstream["bet_policy"], "automatic_adoption": False,
    }, "registration_sha"), immutable=True)


def registration():
    r = C.sealed(C.read(REG), "registration_sha")
    source = E.as_ref(Path(__file__).resolve())
    if source != r["implementation"]:
        change = C.sealed(C.read(OUT / "verification-amendment.json"), "amendment_sha")
        assert change["registration_sha"] == r["registration_sha"]
        assert change["updated_runner"] == source
        assert change["original_runner"]["sha256"] == r["implementation"]["sha256"]
        E.verified(change["original_runner"])
    assert E.verified(r["surface_registration"]) == S.REG
    assert E.verified(r["oof_registration"]) == OOF and E.verified(r["composite_protocol"]) == COMPOSITE
    return r


class Field:
    def __init__(self, rows, score_scale=1.0):
        self.base = rows.current204.to_numpy(float)
        self.switch = rows[F.SWITCH].to_numpy(bool)
        self.won = rows.won.to_numpy(bool)
        self.sizes = S.O.sizes_from_ids(rows.race_id.to_numpy())
        self.race = np.repeat(np.arange(len(self.sizes)), self.sizes)
        assert (np.isfinite(self.base) & (self.base > 0) & (self.base <= 1)).all()
        assert (self.sum(self.won) == 1).all()
        self.total = self.sum(self.base)
        self.group = self.sum(self.base * self.switch)
        self.other = self.sum(self.base * ~self.switch)
        self.group_won = self.sum(self.switch & self.won).astype(bool)
        self.mixed = (self.group > 0) & (self.other > 0)
        self.x = (rows[F.SCORE].fillna(0).to_numpy(float) / score_scale).clip(-3, 3)

    def sum(self, x):
        return np.bincount(self.race, weights=x, minlength=len(self.sizes))

    def adjusted(self, alpha, beta):
        g = self.switch
        m = self.mixed[self.race]
        a = self.base.copy()
        if alpha:
            odds = np.log(self.group[self.mixed]) - np.log(self.other[self.mixed])
            target = self.total[self.mixed] * expit(odds + alpha)
            group_multiplier, other_multiplier = np.ones_like(self.group), np.ones_like(self.other)
            group_multiplier[self.mixed] = target / self.group[self.mixed]
            other_multiplier[self.mixed] = (self.total[self.mixed] - target) / self.other[self.mixed]
            a[g & m] *= group_multiplier[self.race[g & m]]
            a[~g & m] *= other_multiplier[self.race[~g & m]]
        fallback_a = self.sum(a > 1) > 0
        a = np.where(fallback_a[self.race], self.base, a)
        b = a.copy()
        varied = g & (self.sum(g)[self.race] > 1)
        if beta and varied.any():
            tilted = a[varied] * np.exp(beta * self.x[varied])
            denominator = np.bincount(self.race[varied], weights=tilted, minlength=len(self.sizes))
            group_mass = self.sum(a * g)
            b[varied] = tilted * group_mass[self.race[varied]] / denominator[self.race[varied]]
        fallback_b = self.sum(b > 1) > 0
        b = np.where(fallback_b[self.race], a, b)
        np.testing.assert_allclose(self.sum(a), self.total, atol=1e-12, rtol=0)
        np.testing.assert_allclose(self.sum(b * g), self.sum(a * g), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(b[~g], a[~g])
        np.testing.assert_array_equal(a[~m], self.base[~m])
        assert ((0 < a) & (a <= 1) & (0 < b) & (b <= 1)).all()
        return a, b, int(fallback_a.sum()), int(fallback_b.sum())


def add_features(rows, features):
    field = rows.merge(features[F.KEYS + [F.SWITCH, F.SCORE]], on=F.KEYS,
                       how="left", validate="one_to_one", sort=False)
    assert field[F.KEYS].equals(rows[F.KEYS]) and field[F.SWITCH].notna().all()
    return field


def fit(reg, features):
    oof = pd.read_parquet(E.verified(reg["oof"]))
    parts = pd.read_parquet(E.verified(reg["oof_parts"]))
    assert oof[E.FIELDS + ["q"]].equals(parts[E.FIELDS + ["q"]])
    np.testing.assert_array_equal(oof.year, parts.year)
    assert set(oof.year.unique()) == set(reg["training_years"]) and oof.race_date.max() < "2024-01-01"
    assert oof.race_id.nunique() == 6747
    weight = reg["fixed"]["conditional_weight"]
    np.testing.assert_allclose(parts.c112, (1-weight)*oof.p112, atol=1e-12, rtol=0)
    probability, _ = S.BASE["calibrate"](oof, parts.c112.to_numpy(float) + weight * oof.p204.to_numpy(float))
    rows = add_features(oof.assign(current204=probability), features)
    scale = max(float(rows[F.SCORE].dropna().std(ddof=0)), reg["strength"]["sire_scale_min"])
    data = Field(rows, scale)
    odds = np.log(data.group[data.mixed]) - np.log(data.other[data.mixed])
    wins = data.group_won[data.mixed]
    alpha = float(brentq(lambda a: (expit(odds+a)-wins).sum() + L2*a, -10, 10))

    ranks = data.group_won & (data.sum(data.switch) > 1)
    ranking_rows = data.switch & ranks[data.race]
    ids = data.race[ranking_rows]
    vals = data.x[ranking_rows]
    parent = data.base[ranking_rows]
    observed = vals[data.won[ranking_rows]].sum()
    n = len(data.sizes)

    def sire_gradient(beta):
        tilted = parent * np.exp(beta * vals)
        denominator = np.bincount(ids, weights=tilted, minlength=n)[ranks]
        numerator = np.bincount(ids, weights=tilted*vals, minlength=n)[ranks]
        return (numerator/denominator).sum() - observed + L2*beta

    assert wins.any() and not wins.all() and ranks.any()
    beta = float(brentq(sire_gradient, -5, 5))
    return {
        "group_intercept": alpha, "sire_slope": beta, "score_scale": scale,
        "training_races": len(data.sizes), "group_training_races": int(data.mixed.sum()),
        "group_training_wins": int(wins.sum()), "ranking_training_races": int(ranks.sum()),
        "training_start": rows.race_date.min(), "training_end": rows.race_date.max(),
    }


def group_quality(rows, arm):
    field = Field(rows.assign(current204=rows[arm]))
    eligible = field.mixed
    p = (field.group[eligible] / field.total[eligible]).clip(1e-15, 1-1e-15)
    y = field.group_won[eligible]
    return {
        "logloss": float(np.where(y, -np.log(p), -np.log1p(-p)).mean()),
        "brier": float(np.mean((p-y)**2)),
        "ece": float(S.ece_equal_mass(p, y, bins=10)["ece"]),
        "average": float(p.mean()), "observed": float(y.mean()),
        "race_count": len(p), "wins": int(y.sum()),
    }


def within_quality(rows, arm):
    field = Field(rows.assign(current204=rows[arm]))
    use = field.won & field.switch & (field.sum(field.switch)[field.race] >= 2)
    return {"nll": float(-np.log(field.base[use]/field.group[field.race[use]]).mean()), "race_count": int(use.sum())}


def tickets(rows):
    budgets = (rows.current204 * rows.odds > S.THRESHOLD).groupby(rows.race_id).sum()
    scores = {}
    for arm in ARMS:
        score = rows[arm] * rows.odds
        equal = S.ROI["choose"](rows, score, budgets).sort_values()
        threshold = rows.index[score.gt(S.THRESHOLD)]
        assert len(equal) == budgets.sum()
        scores[arm] = {
            "equal_points_per_race": S.ROI["result"](rows, equal, rows.gross, S.STAKE)[0],
            "existing_threshold": S.ROI["result"](rows, threshold, rows.gross, S.STAKE)[0],
        }
    assert scores[ARMS[0]]["equal_points_per_race"] == scores[ARMS[0]]["existing_threshold"]
    return scores


def evaluate(reg, feature, model):
    # Only read the evaluation results after persisting learned parameters.
    base = pd.read_parquet(E.verified(reg["historical_base"])).drop(columns=["sire_surface204"])
    original = pd.read_parquet(E.verified(reg["evaluation_input"]), columns=E.FIELDS)
    assert base[E.FIELDS].equals(original) and base.race_id.nunique() == 6249
    anchor = pd.read_parquet(E.verified(S.registration()["pins"]["fixed204"]))
    assert anchor[E.FIELDS].equals(original) and anchor.current204.equals(base.current204)
    rows = add_features(base.drop(columns=[F.SWITCH]), feature)
    assert rows[F.SWITCH].equals(base[F.SWITCH])
    payouts = pd.read_parquet(E.verified(reg["payouts"]))
    assert rows[["race_id", "win_payoff_yen"]].merge(payouts, on="race_id", validate="many_to_one").eval(
        "win_payoff_yen_x == win_payoff_yen_y").all()
    field = Field(rows, model["score_scale"])
    a, b, fa, fb = field.adjusted(model["group_intercept"], model["sire_slope"])
    rows = rows.assign(**{ARMS[1]: a, ARMS[2]: b})
    periods = {"pooled": rows, **{str(y): rows.loc[rows.year.eq(y)] for y in (2024, 2025, 2026)}}
    outcome = {}
    for key, part in periods.items():
        view = {arm: part[E.FIELDS].assign(p_raw=part[arm]) for arm in ARMS}
        mask = part[F.SWITCH]
        outcome[key] = {
            "all": {f"{test}_vs_{control}": E.compare_pair(view[test], view[control])
                    for test, control in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]))},
            "group_binary": {arm: group_quality(part, arm) for arm in ARMS},
            "conditional_ranking": {arm: within_quality(part, arm) for arm in ARMS},
            "switch_starters": {arm: S.switch_quality(part, arm, mask) for arm in ARMS},
            "all_tickets": tickets(part),
            "switch_tickets": tickets(part.loc[mask]),
        }
    dst = OUT / "paired-predictions.parquet"
    assert not dst.exists()
    rows.to_parquet(dst, index=False)
    C.write(OUT / "report.json", C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "frozen": E.as_ref(OUT / "frozen.json"),
        "predictions": E.as_ref(dst), "fallback_races": {ARMS[1]: fa, ARMS[2]: fb},
        "results": outcome, "production_changes": 0,
    }, "report_sha"), immutable=True)


def run():
    reg = registration()
    feat = pd.read_parquet(E.verified(reg["features"]))
    path = OUT / "frozen.json"
    if path.is_file():
        model = C.sealed(C.read(path), "model_sha")
        assert model["registration_sha"] == reg["registration_sha"]
    else:
        model = C.seal({**fit(reg, feat), "registration_sha": reg["registration_sha"]}, "model_sha")
        C.write(path, model, immutable=True)
    evaluate(reg, feat, model)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    {"register": register, "run": run}[cli.parse_args().action]()
