"""Test isolated hurdle updates against frozen release on identical half-year OOF roots."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle as h
from . import hurdle_variants_inputs as extension

OUT, c, early = extension.OUT, h.c, h.early
DATES = extension.ANCHORS + h.ANCHORS
TEST = [a for a in DATES if a.year >= 2024]


def load(folder):
    receipt = c.sealed(c.read(folder / "inputs.json"), "input_sha")
    c.require(
        receipt["root_price_invariance"]
        and all(c.file_sha(folder / k) == v for k, v in receipt["files"].items()),
        "HURDLE_INPUT_CHANGED",
    )
    return (
        pd.read_parquet(folder / "cards.parquet"),
        dict(np.load(folder / "projection.npz")),
        receipt,
    )


class Tape:
    """Train on dated parent outputs, including the same variant's own prior clock layer."""

    def __init__(self, old, current):
        self.rows = pd.concat([old[0], current[0]], ignore_index=True)
        self.stamps = self.rows.race_date.map(h.study.prior._anchor)
        self.keys = pd.MultiIndex.from_frame(self.rows[h.KEYS])
        c.require(
            self.keys.is_unique
            and set(self.stamps) == set(DATES)
            and not set(h.PROBE) & set(self.rows),
            "HURDLE_STAMPS",
        )
        self.raw, self.clock, self.form = (
            np.concatenate([old[1][name], current[1][name]])
            for name in ("raw", "clock", "form")
        )

    def fit(self, stage, parent, anchor, years, forecasts, excluded):
        lower = anchor.replace(year=anchor.year - years).isoformat()
        cutoff = (anchor - dt.timedelta(days=8)).isoformat()
        mask = self.rows.race_date.between(lower, cutoff).to_numpy()
        train = self.rows.loc[mask].reset_index(drop=True)
        c.require(
            train.race_date.min() >= lower
            and train.race_date.max() <= cutoff
            and train.race_date.map(h.study.prior._anchor).nunique() == 2 * years
            and np.isfinite(forecasts[mask]).all(),
            "HURDLE_WINDOW_OOF",
        )
        previous = early.EarlyResult(
            train,
            {parent: forecasts[mask]},
            {parent: excluded},
            None,
            self.clock[mask],
            (None, None),
        )
        fold, proof = early._training_panel({lower: previous}, cutoff, stage, parent)
        c.require(
            fold is not None
            and fold.rows.race_date.map(h.study.prior._anchor).nunique() == 2 * years,
            "HURDLE_ELIGIBLE_FOLDS",
        )
        if stage == "v2":
            params = early.v2._validate_coefficients(
                *early.older._fit_earlier_base(fold, early.C7)
            )
        elif stage == "v3":
            params = early.v3._coefficients(early.research._fit_clock(fold))
        elif stage == "v4":
            key = tuple(early.v4.RECIPE[k] for k in ("family", "weight", "penalty"))
            loc = self.keys.get_indexer(pd.MultiIndex.from_frame(fold.rows[h.KEYS]))
            c.require((loc >= 0).all(), "HURDLE_FORM_INDEX")
            params = early.v4._coefficients(
                early.research._fit(fold, self.form[loc], (key,))[key]
            )
        else:
            raise ValueError(stage)
        return params, dict(
            **proof,
            years=years,
            lower=lower,
            cutoff=cutoff,
            stage=stage,
            coefficient_sha=c.digest([x.tolist() for x in params]),
        )


def parents(tape, frozen, pins):
    """Use annual earlier-only vintages for the pre-deployment part of the tape."""
    p2, p3 = (np.full_like(tape.raw, np.nan) for _ in range(2))
    f2, f3, audit = {}, {}, {}
    for year in range(2010, 2027):
        anchor = dt.date(year, 1, 1)
        mask = tape.rows.race_date.str[:4].eq(str(year)).to_numpy()
        rows = tape.rows.loc[mask].reset_index(drop=True)
        entry = audit[str(year)] = {}
        if year < 2019:
            v2, entry["experience_idm"] = tape.fit(
                "v2", "v1", anchor, year - 2009, tape.raw, {}
            )
            if year >= 2011:
                v3, entry["clock"] = tape.fit("v3", "v2", anchor, year - 2010, p2, f2)
        else:
            theta = h.vintage(year, pins) if year < 2024 else frozen
            v2, v3 = theta[:2], theta[2]
            entry["source"] = min(year, 2022) if year < 2024 else "deployed"
        p2[mask], held = early.v2.apply(rows, tape.raw[mask], rows.idm, *v2)
        f2.update(held)
        if year >= 2011 and year < 2020:
            p3[mask], held3 = early.v3.apply(
                rows, p2[mask], tape.clock[mask], v3, parent_fallback=held
            )
            f3.update(held3)
    return p2, f2, p3, f3, audit


def clock_history(tape, years, initial):
    p2, f2, prior, held = initial[:4]
    p3 = prior.copy()
    f3 = dict(held)
    audit, params = {}, {}
    for anchor in DATES:
        if anchor.year < 2010 + years:
            continue
        mask = tape.stamps.eq(anchor).to_numpy()
        rows = tape.rows.loc[mask].reset_index(drop=True)
        theta, audit[str(anchor)] = tape.fit("v3", "v2", anchor, years, p2, f2)
        params[anchor] = theta
        # Replace the warm-up fallbacks along with their probabilities.
        for key in rows.race_id.unique():
            f3.pop(key, None)
        parent_fallback = {key: f2[key] for key in rows.race_id.unique() if key in f2}
        p3[mask], missing = early.v3.apply(
            rows, p2[mask], tape.clock[mask], theta, parent_fallback=parent_fallback
        )
        f3.update(missing)
    return p3, f3, params, audit


def paid(rows, probs):
    field = rows.groupby("race_id")
    two_paid = field.horse_number.transform("size").lt(8)
    c.require(
        field.place.transform("sum").eq(np.where(two_paid, 2, 3)).all()
        and rows.place_training_eligible.all(),
        "HURDLE_PLACE",
    )
    return np.column_stack((probs[:, :2], np.where(two_paid, probs[:, 1], probs[:, 2])))


@threadpool_limits.wrap(limits=1)
def run():
    if not (OUT / "inputs.json").exists():
        extension.prepare()
    old, new = load(OUT), load(h.OUT)
    c.require(
        old[2]["script_sha"] == c.file_sha(extension.__file__), "HURDLE_INPUT_CODE"
    )
    tape = Tape(old, new)
    project = h.Projection(new[0], new[1], new[2]["bridge"])
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    prior = h.prior._read(h.OUT / "report.json", "report_sha", pins)
    base = h.prior._table(
        h.OUT / "predictions.parquet", prior["files"]["predictions"], pins
    )
    main = tape.rows.race_date.ge("2024-01-01")
    cols = [*h.KEYS, "win", "top2", "place"]
    pd.testing.assert_frame_equal(
        tape.rows.loc[main, cols].reset_index(drop=True),
        base[cols],
        check_exact=True,
        check_dtype=False,
    )
    c.require(
        base.race_id.nunique() == 331 and prior["inputs_sha"] == new[2]["input_sha"],
        "HURDLE_HOLDOUT",
    )
    comparison = base[["base_win", "base_top2", "base_place"]].to_numpy()
    initial = parents(tape, frozen, pins)
    print("warmup ready", flush=True)
    audit, files = {}, {}
    stamps = base.race_date.map(h.study.prior._anchor)
    with patch.object(early.research, "_form", project.form):
        for name, years in (("exp3", 3), ("clock5", 5), ("clock7", 7), ("clock10", 10)):
            folds = {}
            entry = audit[name] = dict(years=years, folds=folds)
            if name != "exp3":
                p3, f3, clock, entry["clock_history"] = clock_history(
                    tape, years, initial
                )
            out = base.copy()
            for anchor in TEST:
                sel = stamps.eq(anchor).to_numpy()
                mask = tape.stamps.eq(anchor).to_numpy()
                rows = tape.rows.loc[mask].reset_index(drop=True)
                if name == "exp3":
                    control, skipped = h.checked(rows, tape.raw[mask], frozen, project)
                    np.testing.assert_array_equal(
                        paid(rows, control["v7"]), comparison[sel]
                    )
                    v2, fit = tape.fit("v2", "v1", anchor, years, tape.raw, {})
                    theta = (*v2, *frozen[2:])
                else:
                    v4, fit = tape.fit("v4", "v3", anchor, years, p3, f3)
                    theta = (*frozen[:2], clock[anchor], v4, *frozen[4:])
                probs, held = h.checked(rows, tape.raw[mask], theta, project)
                if name != "exp3":
                    np.testing.assert_array_equal(probs["v3"], p3[mask])
                out.loc[sel, ["new_win", "new_top2", "new_place"]] = paid(
                    rows, probs["v7"]
                )
                folds[str(anchor)] = dict(
                    fit=fit,
                    parameters=h.save(theta),
                    races=int(rows.race_id.nunique()),
                    rows=len(rows),
                    fallback={k: len(v) for k, v in held.items()},
                )
                print(name, anchor, flush=True)
            out.to_parquet(OUT / f"{name}.parquet", index=False)
            files[name] = c.file_sha(OUT / f"{name}.parquet")
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                roots=[x[2]["input_sha"] for x in (old, new)],
                sources=pins,
                files=files,
                script_sha=c.file_sha(__file__),
                warmup=initial[-1],
                candidates=audit,
                recipe=dict(
                    experience=early.C7,
                    idm_penalty=early.v2.IDM_PENALTY,
                    clock=early.v3.RECIPE,
                    form=early.v4.RECIPE,
                ),
                timeline="2009+ semiannual OOF roots. 2010+ annual v2, 2011+ annual v3. 2019-2023 signed historical coefficients (2023 uses 2022), 2024+ deployed frozen except designated refits. Variant clock replaces annual v3 as soon as a full window exists. Form uses these chronological v3 forecasts.",
                comparison="2024-01-01 to 2026-11-01, reconstructed JRDB inputs, D-7 history and D-8 label cutoff",
                odds_invariant=True,
                baseline_exact=True,
                deployment_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
