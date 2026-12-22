"""Fit distinct hurdle experience and IDM corrections for win, top two and paid place."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import hurdle_variants as hv

h, early, c = hv.h, hv.early, hv.c
OUT = h.OUT.parents[1] / "rolling-diagnosis-v1" / "hurdle"
OBJECTIVES = {
    "independent": ("winner", "brier", "brier"),
    "binary": ("binary", "binary", "binary"),
}
PENALTIES = (early.C7["penalty"], early.v2.IDM_PENALTY)
EVENTS = ("win", "top2", "place")


def designs(rows, base):
    starts = rows.jump_starts.to_numpy(float)
    idm = rows.idm.to_numpy(float)
    sizes = rows.groupby("race_id", sort=False).size().to_numpy()
    np.testing.assert_array_equal(np.repeat(sizes, sizes), rows.field_size.to_numpy())
    boundaries = np.r_[0, sizes.cumsum()]
    experience, index = [], []
    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        experience.append(early.v2._experience_matrix(starts[lo:hi], base[lo:hi]))
        index.append(early.v2._idm_matrix(idm[lo:hi], starts[lo:hi]))
    return sizes, [np.concatenate(x) for x in (experience, index)]


class Head:
    """One race intercept per field enforces its expected count, even during fitting."""

    def __init__(self, p, sizes, count, objective):
        self.offset = np.log(p) if objective == "winner" else logit(p)
        self.count, self.objective = count, objective
        self.first = np.r_[0, sizes.cumsum()[:-1]]
        self.group = np.repeat(np.arange(len(sizes)), sizes)
        assert np.isfinite(self.offset).all()

    def total(self, x):
        return np.add.reduceat(x, self.first)

    def predict(self, adjustment):
        scores = self.offset + adjustment
        if self.objective == "winner":
            raw = np.exp(scores - np.maximum.reduceat(scores, self.first)[self.group])
            return raw / self.total(raw)[self.group]
        # The unadjusted probabilities already sum to count. Bracket the
        # intercept by the greatest negative and positive shift in each field.
        lo = -np.maximum.reduceat(adjustment, self.first) - 1
        hi = -np.minimum.reduceat(adjustment, self.first) + 1
        for _ in range(48):
            mid = (lo + hi) * 0.5
            left = self.total(expit(scores + mid[self.group])) < self.count
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        p = expit(scores + mid[self.group])
        assert np.max(np.abs(self.total(p) - self.count)) < 1e-10
        return p

    def fit(self, x, y, penalty):
        np.testing.assert_array_equal(self.total(y), self.count)

        def loss(beta):
            p = self.predict(x @ beta)
            error = p - y
            if self.objective == "brier":
                # Implicit derivative of sum(sigmoid(z + intercept)) = count.
                jac = p * (1 - p)
                center = self.total(error * jac) / self.total(jac)
                gradient = 2 * jac * (error - center[self.group]) / len(p)
                value = np.mean(error**2)
            elif self.objective == "binary":
                gradient = error / len(p)
                value = -np.mean(np.log(np.where(y, p, 1 - p)))
            else:
                gradient = error / len(self.first)
                value = -np.log(p[y == 1]).mean()
            return value + 0.5 * penalty * (
                beta @ beta
            ), x.T @ gradient + penalty * beta

        # Directional derivative check, including the constrained intercept.
        probe = np.linspace(-0.03, 0.03, x.shape[1])
        direction = np.linspace(0.13, 0.61, x.shape[1])
        diff = (
            loss(probe + direction * 1e-5)[0] - loss(probe - direction * 1e-5)[0]
        ) / 2e-5
        assert abs(diff - loss(probe)[1] @ direction) < 1e-7
        fit = minimize(
            loss,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options=dict(gtol=1e-9, ftol=1e-14),
        )
        c.require(fit.success and np.isfinite(fit.x).all(), "HURDLE_HEAD_FIT")
        return fit.x


def train(fold, names):
    rows, raw = fold.rows, fold.probabilities
    sizes, matrices = designs(rows, raw)
    coef = [np.empty((m.shape[1], 3)) for m in matrices]
    for i, (target, objective) in enumerate(zip(EVENTS, names, strict=True)):
        fields = sizes >= (8 if target == "place" else 5)
        mask = np.repeat(fields, sizes)
        head = Head(raw[mask, i], sizes[fields], i + 1, objective)
        y = rows[target].to_numpy(float)[mask]
        for j, mat in enumerate(matrices):
            coef[j][:, i] = head.fit(mat[mask], y, PENALTIES[j])
    return coef


def coherent(p):
    """Euclidean projection by Dykstra onto field totals and row order with bounds."""
    if early.v2._valid_forecast(p):
        return p
    a = np.zeros_like(p)
    b = np.zeros_like(p)
    for _ in range(500):
        u = p + a
        projected = u + (np.arange(1, 4) - u.sum(axis=0)) / len(p)
        a = u - projected
        v = projected + b
        x, y, z = v.T
        xy, yz, xyz = (x + y) / 2, (y + z) / 2, (x + y + z) / 3
        # Three-entry isotonic regression, max of minima of contiguous averages.
        ordered = np.column_stack(
            [
                np.minimum.reduce([x, xy, xyz]),
                np.maximum(np.minimum(xy, xyz), np.minimum(y, yz)),
                np.maximum.reduce([xyz, yz, z]),
            ]
        ).clip(0, 1)
        b = v - ordered
        if np.max(np.abs(ordered - p)) < 1e-13 and early.v2._valid_forecast(ordered):
            return ordered
        p = ordered
    raise ValueError("HURDLE_HEAD_PROJECTION_FAILED")


def overlay(rows, raw, names, coefficients):
    # Same complete fields as the existing v2 prerequisite.
    assert early._supported(rows, "v2").all()
    sizes, matrices = designs(rows, raw)
    p = raw.copy()
    audit = {}
    for k, mat, beta, share in zip(
        ("experience", "idm"),
        matrices,
        coefficients,
        (early.v2.C7_SHARE, 1.0),
        strict=True,
    ):
        changed = np.column_stack(
            [
                Head(p[:, i], sizes, i + 1, obj).predict(mat @ beta[:, i])
                for i, obj in enumerate(names)
            ]
        )
        crossings = (np.diff(changed, axis=1) < 0).any(axis=1)
        pieces = np.split(changed, sizes.cumsum()[:-1])
        repaired = np.concatenate([coherent(x) for x in pieces])
        audit[k] = dict(
            runners_crossed=int(crossings.sum()),
            races_crossed=int(
                np.logical_or.reduceat(crossings, np.r_[0, sizes.cumsum()[:-1]]).sum()
            ),
            max_projection=float(np.abs(repaired - changed).max()),
        )
        p = (1 - share) * p + share * repaired
    return p, audit


def sample(rows, data, anchor):
    lower = anchor.replace(year=anchor.year - 3).isoformat()
    cutoff = (anchor - dt.timedelta(days=8)).isoformat()
    mask = rows.race_date.between(lower, cutoff).to_numpy()
    train = rows.loc[mask].reset_index(drop=True)
    prev = early.EarlyResult(
        train,
        {"v1": data["raw"][mask]},
        {"v1": {}},
        None,
        data["clock"][mask],
        (None, None),
    )
    fold, proof = early._training_panel({lower: prev}, cutoff, "v2", "v1")
    assert fold.rows.race_date.map(h.study.prior._anchor).nunique() == 6
    assert fold.rows.place_training_eligible.all()
    return fold, dict(
        **proof,
        lower=lower,
        cutoff=cutoff,
        place_races=int(fold.rows.loc[fold.rows.field_size.ge(8), "race_id"].nunique()),
    )


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, data, receipt = hv.load(h.OUT)
    assert not set(h.PROBE) & set(rows)
    project = h.Projection(rows, data, receipt["bridge"])
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    prior = h.prior._read(hv.OUT / "report.json", "report_sha", pins)
    exp3 = h.prior._table(hv.OUT / "exp3.parquet", prior["files"]["exp3"], pins)
    assert receipt["input_sha"] == prior["roots"][-1]
    assert exp3.race_id.nunique() == 331
    stamps = rows.race_date.map(h.study.prior._anchor)
    audit, outputs = {}, {}
    keys = [*h.KEYS, *EVENTS]
    with patch.object(early.research, "_form", project.form):
        for anchor in hv.TEST:
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            raw = data["raw"][mask]
            ref = exp3.loc[exp3.race_id.isin(card.race_id)].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                card[keys], ref[keys], check_dtype=False, check_exact=True
            )
            fold, proof = sample(rows, data, anchor)
            info = audit[str(anchor)] = dict(
                fit=proof, races=int(card.race_id.nunique()), runners=len(card)
            )
            control, _ = h.checked(card, raw, frozen, project)
            old = early.older._fit_earlier_base(fold, early.C7)
            previous, _ = h.checked(card, raw, (*old, *frozen[2:]), project)
            for name, model in [("base", control), ("new", previous)]:
                np.testing.assert_array_equal(
                    hv.paid(card, model["v7"]),
                    ref[[name + "_" + k for k in EVENTS]].to_numpy(),
                )

            def store(name, model, stage):
                frame = card[keys].copy()
                frame[["base_" + k for k in EVENTS]] = hv.paid(card, control[stage])
                frame[["new_" + k for k in EVENTS]] = hv.paid(card, model[stage])
                outputs.setdefault(name, []).append(frame)

            store("exp3_v2", previous, "v2")
            for name, objectives in OBJECTIVES.items():
                coef = train(fold, objectives)
                probes = []

                def apply(block, base, idm, experience_coef, idm_coef):
                    pred, audit_field = overlay(
                        block, base, objectives, (experience_coef, idm_coef)
                    )
                    probes.append(audit_field)
                    return pred, {}

                with patch.object(early.v2, "apply", apply):
                    model, held = h.checked(card, raw, (*coef, *frozen[2:]), project)
                assert len(probes) == 2 and probes[0] == probes[1]
                info[name] = dict(
                    projection=probes[0],
                    fallback={k: len(v) for k, v in held.items()},
                    experience=coef[0].tolist(),
                    idm=coef[1].tolist(),
                )
                store(name, model, "v7")
                store(name + "_v2", model, "v2")
            print(anchor, proof["eligible_races"], flush=True)
    files = {}
    for name, blocks in outputs.items():
        df = pd.concat(blocks, ignore_index=True)
        pd.testing.assert_frame_equal(
            df[keys], exp3[keys], check_dtype=False, check_exact=True
        )
        path = OUT / (name + ".parquet")
        df.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=audit,
                files=files,
                script_sha=c.file_sha(__file__),
                inputs=receipt["input_sha"],
                sources=pins,
                recipe=dict(
                    objectives=OBJECTIVES,
                    penalties=PENALTIES,
                    experience_share=early.v2.C7_SHARE,
                    design="Same experience and IDM as v2. Fit separately against the same chronological raw predictions, apply experience then IDM. v3 to v7 frozen.",
                    normalization="Win NLL per race, other losses per runner. Softmax for winner, logistic offsets with one intercept per field for other heads. Project crossings onto bounded ordered triples with sums 1,2,3.",
                    place="Fit third column using paid place labels on 8+ fields. Smaller fields use top2 for paid output.",
                ),
                current_and_exp3_exact=True,
                odds_invariant=True,
                prices_used=False,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
