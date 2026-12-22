"""Re-estimate all seven hurdle correction matrices using rolling three-year OOF windows."""

import datetime as dt
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import step23_market_obstacle as s
from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8

c, prior, study, r = s.c, s.prior, s.study, s.replay
early, middle = r.early, r.middle
KEYS = s.KEYS
OUT = study.OUT.with_name("rolling-surfaces-v1") / "hurdle"
NAMES = ["v2_experience", "v2_idm", "v3", "v4", "v5", "v6", "v7"]
PROBE = {**v8.ODDS_PROBE, "jra_place_odds": 79.2, "odds10_place": 21.2}
ANCHORS = [dt.date(y, m, 1) for y in range(2019, 2027) for m in (1, 7)]


def inputs(pins):
    actual = prior._read(v8.release_path(v8.ROOT), "release_sha", pins)
    deployment, _, theta, _ = s.graph._frozen(pins)
    c.require(
        deployment["release_sha"] == actual["parent_release_sha"], "HURDLE_V8_PARENT"
    )
    with patch.object(s, "YEARS", tuple(range(2021, 2027))):
        all_rows, _, _, history, clock = s._correction_inputs(pins)
    rows = s.source._sort(all_rows.loc[all_rows.race_date.ge("2019-01-01")])
    signed = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    archive = prior._table(
        study.OUT / "archive-training.parquet",
        signed["files"]["archive-training.parquet"],
        pins,
    )
    certified = prior._read(
        study.OUT / "official-obstacle-projections.json", "report_sha", pins
    )
    projected = prior._table(
        study.OUT / "official-obstacle-projections.parquet",
        certified["projection_sha"],
        pins,
    )
    old = prior._read(s.fixed.OUT / "report.json", "report_sha", pins)
    reference = prior._table(
        s.fixed.OUT / "archived-raw-predictions.parquet",
        old["prediction_file_sha"],
        pins,
    )
    recent = prior._read(study.OUT / "report-100.json", "report_sha", pins)
    current = prior._table(
        study.OUT / "original-predictions.parquet",
        recent["baseline_predictions_sha"],
        pins,
    )
    c.require(
        not any("odds" in k or k in s.LABELS for k in signed["numeric"])
        and not set(PROBE) & set(rows),
        "HURDLE_PRICE_COLUMNS",
    )
    print(
        "Inputs",
        rows.shape,
        rows.groupby(rows.race_date.str[:4]).race_id.nunique().to_dict(),
        flush=True,
    )
    raw = np.full((len(rows), 3), np.nan)
    stamps = rows.race_date.map(study.prior._anchor)
    receipt = {}
    for anchor in ANCHORS:
        mask = stamps.eq(anchor)
        target = rows.loc[mask]
        data = projected if anchor.year >= 2024 else archive
        subset = s.source._sort(data.loc[data.race_id.isin(target.race_id)])
        s.source._keys(target, subset, labels=True)
        fold = study.window._fold(archive, anchor, None)
        c.require(
            fold["calibration_last"] <= (anchor - dt.timedelta(days=8)).isoformat(),
            "HURDLE_ROOT_TIMING",
        )
        if anchor.year == 2023:
            train, tune = (
                archive.loc[
                    archive.race_date.between(fold[f"{k}_first"], fold[f"{k}_last"])
                ]
                for k in ("fit", "calibration")
            )
            model, spec = study.training._model(
                train, tune, signed["original_recipe"], signed["numeric"]
            )
            model.save_model(str(OUT / f"{anchor}.txt"))
            c.write(OUT / f"{anchor}.json", spec)
        else:
            if anchor.year < 2023:
                source = s.fixed.OUT
                entry = old["models"]["full_canonical"][str(anchor)]
                truth, prefix = reference, s.source.CANDIDATE
            else:
                source = study.OUT
                entry = recent["baseline_actual_refits"][str(anchor)]
                truth, prefix = current, prior.CONTROL
            c.require(entry["fold"] == fold, "HURDLE_ROOT_WINDOW")
            files = {}
            for file, sha in entry["files"].items():
                path = source / file
                c.require(c.file_sha(path) == sha, "HURDLE_ROOT_HASH")
                pins[str(path)] = sha
                files[path.suffix] = path
            model = lgb.Booster(model_file=str(files[".txt"]))
            spec = c.read(files[".json"])
        c.require(spec["numeric"] == signed["numeric"], "HURDLE_REGISTERED_INPUTS")
        raw[mask] = study._predict(model, subset, spec)
        np.testing.assert_array_equal(
            raw[mask], study._predict(model, subset.assign(**PROBE), spec)
        )
        if anchor.year != 2023:
            check = s.source._sort(truth.loc[truth.race_id.isin(target.race_id)])
            s.source._keys(target, check, labels=True)
            np.testing.assert_allclose(
                raw[mask], prior.replay.old._array(check, prefix), rtol=0, atol=1e-12
            )
        receipt[str(anchor)] = {**fold, "races": int(target.race_id.nunique())}
        print("Raw", anchor, flush=True)
    return rows, raw, theta, history, clock, receipt


@threadpool_limits.wrap(limits=1)
def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    pins = {}
    rows, raw, _, history, clock, receipt = inputs(pins)
    print("clock", flush=True)
    clocks = early.v3.clock.project(rows, clock)
    ratings = early.research._opponent_strength(
        history[early.research.HISTORY_COLUMNS], pd.Index(rows.horse_id.unique())
    )
    form = early.research._form(ratings, rows, clock)
    print("support", flush=True)
    proj = middle.project(rows, history)
    print("collateral", flush=True)
    book = r.v7.study.CollateralBook(history)
    collateral = book.project(r.ref._panel(rows, raw))
    rows.to_parquet(OUT / "cards.parquet", index=False)
    np.savez(
        OUT / "projection.npz",
        raw=raw,
        clock=clocks,
        form=form,
        support=proj.form,
        collateral=collateral,
    )
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                pins=pins,
                root_folds=receipt,
                bridge={k: bool(v) for k, v in proj.bridged.items()},
                files={
                    n: c.file_sha(OUT / n)
                    for n in [
                        "cards.parquet",
                        "projection.npz",
                        "2023-01-01.json",
                        "2023-07-01.json",
                        "2023-01-01.txt",
                        "2023-07-01.txt",
                    ]
                },
                root_price_invariance=True,
            ),
            "input_sha",
        ),
    )


class Projection:
    """Cache only D-7 history signals; recompute probability-dependent designs per arm."""

    def __init__(self, rows, data, bridge):
        self.rows = rows
        self.keys = pd.MultiIndex.from_frame(rows[KEYS])
        self.lookup = {
            k: i
            for i, k in enumerate(zip(rows.race_id, rows.horse_number, strict=True))
        }
        self.data = data
        self.middle = middle.Projection(self.keys, data["support"], bridge)

    def select(self, rows, name):
        index = [
            self.lookup[p] for p in zip(rows.race_id, rows.horse_number, strict=True)
        ]
        return self.data[name][index]

    def form(self, history, rows, clocks):
        return self.select(rows, "form")

    def project(self, panel):
        return self.select(panel.rows, "collateral")


def replay(rows, raw, theta, project):
    result = early.EarlyResult(
        rows,
        {"v1": raw},
        {},
        early.Coefficients(*theta[:4]),
        project.select(rows, "clock"),
        (None, None),
    )
    probs, held, unsupported = r._alternate(
        result, raw, project.middle, *theta[4:], project
    )
    return probs, held, unsupported


def window(frame, probs, held, project, anchor):
    lower = anchor.replace(year=anchor.year - 3).isoformat()
    cutoff = (anchor - dt.timedelta(days=8)).isoformat()
    mask = frame.race_date.between(lower, cutoff).to_numpy()
    rows = frame.loc[mask].reset_index(drop=True)
    c.require(
        rows.race_date.max() <= cutoff
        and rows.race_date.min() >= lower
        and rows.race_date.str[:7].nunique() >= 34,
        "HURDLE_WINDOW_COVERAGE",
    )
    p = {k: v[mask] for k, v in probs.items()}
    c.require(all(np.isfinite(v).all() for v in p.values()), "HURDLE_MISSING_OOF")
    previous = early.EarlyResult(
        rows, p, held, None, project.select(rows, "clock"), (None, None)
    )
    first, proof = early._fit_early({lower: previous}, cutoff, (None, None))
    c.require(all(x is not None for x in first), "HURDLE_NO_COEFFICIENT")

    def pick(k):
        sel = ~rows.race_id.isin(held[k]).to_numpy()
        sub = rows.loc[sel].reset_index(drop=True)
        proof["v" + str(int(k[1]) + 1)] = {
            "eligible_races": int(sub.race_id.nunique()),
            "first": sub.race_date.min(),
            "last": sub.race_date.max(),
        }
        return sub, sel

    f4, m4 = pick("v4")
    support = middle.fit_v5(f4, p["v4"][m4], project.middle)
    f5, m5 = pick("v5")
    shift = middle.fit_v6(f5, p["v4"][m5], p["v5"][m5])
    f6, m6 = pick("v6")
    panel, design = r._collateral_design(f6, p["v6"][m6], project)
    recipe = r.v7.RECIPE
    collateral = r.v7.study.scoring._fit(
        panel, design, recipe["objective"], recipe["penalty"]
    )
    return (*first, support, shift, collateral), dict(
        lower=lower,
        cutoff=cutoff,
        first=rows.race_date.min(),
        last=rows.race_date.max(),
        rows=len(rows),
        races=int(rows.race_id.nunique()),
        eligible=proof,
    )


def vintage(year, pins):
    # The installed v7 was selected on 2023H2. Before 2024 only use signed vintages
    # known before the target year. For 2023 retain 2022's dated analogue.
    year = min(2022, year)
    path, key = (r.OUT, "chronology") if year <= 2020 else (s.OUT, "corrections")
    report = prior._read(path / "report.json", "report_sha", pins)
    file = path / f"coefficients-{year}.json"
    sha = report[key][str(year)]["coefficient_sha"]
    c.require(c.file_sha(file) == sha, "HURDLE_WARMUP_HASH")
    pins[str(file)] = sha
    data = c.read(file)
    params = [np.asarray(data[k], float) for k in NAMES]
    params[4] = (params[4], data["v5_support"])
    return tuple(params)


def save(theta):
    return dict(
        **{
            k: (v[0] if k == "v5" else v).tolist()
            for k, v in zip(NAMES, theta, strict=True)
        },
        v5_support=theta[4][1],
    )


def checked(rows, raw, theta, project):
    probs, held, notes = replay(rows, raw, theta, project)
    dirty, other, notes2 = replay(rows.assign(**PROBE), raw, theta, project)
    c.require(held == other and notes == notes2, "HURDLE_ODDS_FALLBACK")
    for stage in r.STAGES:
        np.testing.assert_array_equal(probs[stage], dirty[stage])
        v = probs[stage]
        c.require(
            np.isfinite(v).all()
            and np.min(v) >= 0
            and np.max(v) <= 1
            and (np.diff(v, axis=1) >= -1e-12).all(),
            "HURDLE_HEADS",
        )
    return probs, held


@threadpool_limits.wrap(limits=1)
def run():
    report = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    c.require(
        all(c.file_sha(OUT / n) == sha for n, sha in report["files"].items()),
        "HURDLE_INPUT_CHANGED",
    )
    pins = {}
    _, _, frozen, _ = s.graph._frozen(pins)
    data = dict(np.load(OUT / "projection.npz"))
    rows = pd.read_parquet(OUT / "cards.parquet")
    project = Projection(rows, data, report["bridge"])
    raw = data["raw"]
    stamps = rows.race_date.map(study.prior._anchor)
    probs = {k: np.full_like(raw, np.nan) for k in r.STAGES}
    skipped = {k: {} for k in r.STAGES}
    baseline = np.full_like(raw, np.nan)
    folds = {}
    with patch.object(early.research, "_form", project.form):
        for anchor in ANCHORS:
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            coef = vintage(anchor.year, pins) if anchor.year < 2024 else frozen
            control, held = checked(card, raw[mask], coef, project)
            baseline[mask] = control["v7"]
            if anchor.year < 2022:
                prediction, missing = control, held
            else:
                theta, receipt = window(rows, probs, skipped, project, anchor)
                prediction, missing = checked(card, raw[mask], theta, project)
                folds[str(anchor)] = dict(
                    fit=receipt,
                    parameters=save(theta),
                    base_fallback={k: len(v) for k, v in held.items()},
                    new_fallback={k: len(v) for k, v in missing.items()},
                    races=int(card.race_id.nunique()),
                    rows=len(card),
                )
            for stage in r.STAGES:
                probs[stage][mask] = prediction[stage]
                skipped[stage].update(missing[stage])
            print(anchor, "complete", flush=True)
    folder = study.OUT.with_name("stable-goal-hurdle-v7-algebra-20261205-v2")
    parity = prior._read(folder / "report.json", "report_sha", pins)
    ref = prior._table(
        folder / "fixed-algebra-predictions.parquet", parity["tape_sha"], pins
    )
    main = rows.race_date.ge("2024-01-01").to_numpy()
    s.source._keys(rows.loc[main], ref, labels=True)
    delta = np.abs(baseline[main] - prior.replay.old._array(ref, "canonical_v7"))
    print("parity", delta.max(), flush=True)
    c.require(delta.max() <= 1e-12, "HURDLE_BASELINE_DRIFT")
    out = rows[[*KEYS, "win", "top2", "place"]].copy()
    depth = rows.groupby("race_id").place.transform("sum")
    c.require(
        rows.place_training_eligible.all() and depth.isin((2, 3)).all(),
        "HURDLE_PAID_LABELS",
    )
    for arm, values in [("base", baseline), ("new", probs["v7"])]:
        out[f"{arm}_win"] = values[:, 0]
        out[f"{arm}_top2"] = values[:, 1]
        out[f"{arm}_place"] = np.where(depth.eq(2), values[:, 1], values[:, 2])
    files = {}
    for name, idx in [
        ("predictions", main),
        ("supplement", rows.race_date.between("2022-01-01", "2023-12-31").to_numpy()),
    ]:
        path = OUT / f"{name}.parquet"
        out.loc[idx].to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=folds,
                script_sha=c.file_sha(__file__),
                inputs_sha=report["input_sha"],
                sources=pins,
                files=files,
                price_probe_all_stages=True,
                baseline_max_abs=float(delta.max()),
                primary="2024-01-01..2026-11-01 fixed deployed v2–7 on OOF v8-equivalent roots",
                supplemental="2022-2023 signed 2022 coefficients only; not a primary comparison with actual release",
                warmup="2019-21 signed annual earlier-only correction coefficients applied to canonical halfyear OOF raw",
                forecast_history="Revised JRDB inputs; per-field D-7 for features, anchor minus 8 days for training, actual morning timing not authenticated",
                deployment_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    if not (OUT / "inputs.json").exists():
        prepare()
    run()
