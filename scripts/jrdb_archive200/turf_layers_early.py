"""Retrospective 2022 stress test of the five year-consistent policies."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import stable_goal_annual_turf_early as early
from . import turf_layers as fit
from . import turf_layers_score as score
from .turf_layers import a, OUT, KEYS, LABELS, save
import json

LOCK = ["all_2", "all_3", "heads_2", "heads_3", "heads_expanding"]


@threadpool_limits.wrap(limits=1)
def main():
    data = json.loads((OUT / "evaluation.json").read_text())
    all_years = [data["separate"], *data["recent"]["years"].values()]
    assert [
        name
        for name in score.NAMES
        if all(max(y["arms"][name]["delta"]) < 0 for y in all_years)
    ] == LOCK
    proof = {
        "selected": LOCK,
        "previous": a.c.file_sha(OUT / "evaluation.json"),
        "script": a.c.file_sha(Path(__file__)),
    }
    save("2022-plan.json", proof)
    pins = {}
    receipt = a._frame(early.OUT / "report.json", "report_sha", pins)
    name = "2022-v16-analogue-predictions.parquet"
    archive = a._table(early.OUT / name, receipt["files"][name], pins)
    assert receipt["same_day_price_mutation_bitwise_at_both_foundations"]
    ctx = fit.load()
    target = np.flatnonzero(np.char.startswith(ctx.days.astype(str), "2022"))
    frame = ctx.root.iloc[target][[*KEYS, *LABELS, "training_anchor"]].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(
        frame[[*KEYS, *LABELS]], archive[[*KEYS, *LABELS]], check_dtype=False
    )
    ctx.p7 = ctx.p7.copy()
    ctx.p7[target] = a._forecast(archive, "v7_" + early.CANDIDATE)
    reference = a._forecast(archive, "corrected_" + early.CANDIDATE)
    predictions = [reference]
    traces = {}
    for tag in LOCK:
        arm, years = tag.split("_")
        assert set(fit.PLAN_DATA["variants"][arm]) == set(fit.RECIPES)
        prior = {k: v.copy() for k, v in ctx.prior.items()}
        prior[10] = ctx.p7
        x13 = ctx.x13.copy()
        pred = []
        traces[tag] = {}
        for stamp, rows in ctx.root.iloc[target].groupby("training_anchor"):
            now = pd.Timestamp(stamp)
            start = (
                "2019-01-01"
                if years == "expanding"
                else (now - pd.DateOffset(years=int(years))).date().isoformat()
            )
            end = (now - pd.Timedelta(days=8)).date().isoformat()
            train = np.flatnonzero((ctx.days >= start) & (ctx.days <= end))
            idx = rows.index.to_numpy()
            assert ctx.days[train][-1] < stamp <= ctx.days[idx][0]
            theta, ledger = fit.train(
                ctx, prior, x13, train, fit.RECIPES, arm == "heads"
            )
            p, parents, x = fit.predict(ctx, idx, {}, theta, ledger)
            np.testing.assert_array_equal(
                p, fit.predict(ctx, idx, {}, theta, ledger, True)[0]
            )
            for s in (13, 15, 16):
                prior[s][idx] = parents[s]
            x13[idx] = x
            pred.append(p)
            traces[tag][stamp] = dict(
                first=ctx.days[train][0],
                last=ctx.days[train][-1],
                fit={k: v.tolist() for k, v in theta.items()},
            )
        predictions.append(np.vstack(pred))
        print(tag, flush=True)
    tape = frame.copy()
    for name, p in zip(["control", *LOCK], predictions, strict=True):
        tape = a._with_predictions(tape, p, name)
    path = OUT / "2022.parquet"
    tape.to_parquet(path, index=False)
    with TemporaryDirectory() as temp:
        market, source = score.SCORER["market_panel"](
            frame.assign(control_corrected_win=reference[:, 0]),
            {"surface": "turf", "from": "2022-01-01", "until_exclusive": "2023-01-01"},
            Path(temp) / "control.parquet",
            "corrected",
        )
    groups = (
        frame[KEYS]
        .merge(
            market[[*KEYS, "market_group"]], on=KEYS, how="left", validate="one_to_one"
        )
        .market_group.fillna("missing")
        .to_numpy()
    )
    values = np.stack(predictions, axis=1)
    two = frame.groupby(KEYS[:2]).place.transform("sum").eq(2).to_numpy()
    values[two, :, 2] = values[two, :, 1]
    score.NAMES = ["control", *LOCK]
    result = score.analysis(frame, values, groups, True)
    result["halves"] = {
        k: score.analysis(v, values[v.index], groups[v.index], False)
        for k, v in frame.groupby("training_anchor")
    }
    save(
        "2022.json",
        dict(
            **result,
            source=source,
            pins=pins,
            proof=proof,
            sha=a.c.file_sha(path),
            traces=traces,
        ),
    )
    print(result["info"], result["arms"])


if __name__ == "__main__":
    main()
