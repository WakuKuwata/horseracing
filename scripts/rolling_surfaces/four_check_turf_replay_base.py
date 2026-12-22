"""Rebuild 2024–25 turf foundation from the original half-year PL and category fits."""

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .dirt_direct_predict import marginal
from .four_check_inputs import DATES, OUT as ROOT
from .gap_fit_turf import K, PROBE, a, c, e, fit, replay

OUT = ROOT / "turf"


def models(stamp, cutoff, pins):
    root = e.long.OUT
    receipt = a._frame(root / "folds" / stamp / "receipt.json", "fold_sha", pins)
    assert (
        receipt["fold_sha"]
        == a._frame(root / "raw-report.json", "report_sha", pins)["folio"][stamp]
    )
    assert receipt["training_last"] < receipt["calibration_last"] <= cutoff < stamp
    files = {
        (s, k): replay.checked(root / v["path"], v["sha256"], pins)
        for s, b in receipt["files"].items()
        for k, v in b.items()
    }
    trees = {
        s: (
            lgb.Booster(model_file=str(files[s, "model.txt"])),
            c.read(files[s, "model-inputs.json"]),
        )
        for s in e.long.v2.STREAMS
    }
    assert all(
        not set(model.feature_name()) & set(PROBE) for model, _ in trees.values()
    )
    signed = a._frame(e.branch.OUT / "raw-report.json", "report_sha", pins)["fits"][
        stamp
    ]
    assert signed["training_through"] < signed["calibration_through"] <= cutoff
    cat = c.read(
        replay.checked(e.branch.OUT / f"fits/{stamp}.json", signed["model_sha"], pins)
    )["rival_and_categories"]
    return (
        trees,
        cat,
        dict(
            pl_through=receipt["calibration_last"],
            category_through=signed["calibration_through"],
        ),
    )


def graph(rows, trees, v3, v4, fields, cat, scores=None):
    if scores is None:
        trunk = e.long._graph(rows, trees, v3, v4)["v4"]
    else:
        members = []
        for name in e.long.v2.STREAMS:
            model, spec = trees[name]
            original = e.flat._predict(model, rows, spec)[e.long.HEADS].to_numpy(float)
            changed = marginal(scores[name], original)
            np.testing.assert_array_equal(changed[:, 0], original[:, 0])
            members.append(changed)
        joint = e.long.v2._compose(*members)
        weighted = e.long.v3._apply(rows, joint, v3)
        trunk = e.long.v4._apply(rows, weighted, v4)
        e.long.native.Field(rows, trunk).check(trunk)
    sizes = e.flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    design = e.branch._design(rows, fields, cat["encoding"])
    weights = [np.asarray(w) for w in cat["weights"]]
    logits = e.branch.model._embedding(design, sizes, weights, True)[3]
    rival = e.flat.refinement._marginals(
        logits + e.flat.refinement._offset(rows), sizes, cat["temperatures"]
    )
    assert e.frozen.WEIGHT == 0.25
    return 0.75 * trunk + 0.25 * rival


def sources(pins):
    receipt = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)

    def source(name):
        return replay.checked(e.long.OUT / name, receipt["files"][name], pins)

    vintage = c.read(source("registered-vintages.json"))
    filters = [
        ("track_code", "=", 1),
        ("race_date", ">=", DATES[0]),
        ("race_date", "<", "2026-01-01"),
    ]
    train = pd.read_parquet(source("long-rival-training.parquet"), filters=filters)
    rows = e.flat._order(train)
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(rows))
    proof = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        replay.checked(path, proof["sources"][str(path)], pins),
        columns=K + missing,
        filters=filters,
    )
    rows = e.flat._join(rows, extra, missing).drop(columns="finish_order")
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    assert not set(rows) & set(PROBE)
    ref = c.read(fit.OUT / "source.json")["pins"]
    files = [fit.prev.OUT / f"{year}.parquet" for year in (2024, 2025)]
    control = pd.concat(
        [pd.read_parquet(replay.checked(p, ref[str(p)], pins)) for p in files],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(rows[K], control[K], check_dtype=False)
    return control, rows, vintage, fields


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    pins = {}
    control, rows, vintage, fields = sources(pins)
    raw = a._forecast(control, "raw_control")
    folds = {}
    for stamp in DATES:
        day = pd.Timestamp(stamp)
        cutoff = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        v3, v4 = vintage["v3"][stamp], vintage["v4"][stamp]
        assert (
            max(*[v["trained_through"] for v in v3], *[v["fit"]["through"] for v in v4])
            <= cutoff
        )
        trees, cat, trace = models(stamp, cutoff, pins)
        ix = rows.race_date.between(stamp, end, inclusive="left").to_numpy(bool)
        frame = rows[ix].reset_index(drop=True)
        p = graph(frame, trees, v3, v4, fields, cat)
        np.testing.assert_array_equal(
            p, graph(frame.assign(**PROBE), trees, v3, v4, fields, cat)
        )
        np.testing.assert_allclose(p, raw[ix], atol=1e-10, rtol=0)
        folds[stamp] = dict(
            **trace,
            races=frame.race_id.nunique(),
            max_abs=float(abs(p - raw[ix]).max()),
            cutoff=cutoff,
        )
        print(stamp, folds[stamp], flush=True)
    path = OUT / "foundation.parquet"
    control.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                folds=folds,
                sha=c.file_sha(path),
                pins=pins,
                odds_invariant=True,
            ),
            "root_sha",
        ),
    )


if __name__ == "__main__":
    main()
