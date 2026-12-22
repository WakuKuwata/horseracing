"""Score all predeclared arms together using paired date blocks and fixed market groups."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
from . import turf_layers as study
from .turf_layers import PLAN_DATA, OUT, KEYS, LABELS, a, prev, save
from .turf_transfer_chain_score import SCORER, summary

NAMES = ["control_1"] + [
    f"{k}_{n}" for k in PLAN_DATA["variants"] for n in (1, 2, 3, "expanding")
]
METRICS = ["win", "top2", "place", "market"]


def read():
    base = None
    outputs = []
    receipts = {}
    for name in NAMES:
        path = OUT / (name + ".parquet")
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert receipt["sha"] == a.c.file_sha(path) and receipt[
            "source"
        ] == a.c.file_sha(OUT / "source.json")
        assert receipt["protocol"] == a.c.file_sha(study.PLAN) and receipt[
            "script"
        ] == a.c.file_sha(Path(study.__file__))
        receipts[name] = receipt["sha"]
        frame = pd.read_parquet(path)
        if base is None:
            base = frame[[*KEYS, *LABELS, "training_anchor"]]
            outputs.append(a._forecast(frame, "control_corrected"))
            assert not base.duplicated(KEYS).any()
            gr = base.groupby(KEYS[:2], sort=False)
            assert gr.win.sum().eq(1).all()
            depth = gr.place.transform("sum").to_numpy()
            assert np.isin(depth, [2, 3]).all()
            starts = np.r_[0, gr.size().cumsum().to_numpy()[:-1]]
        pd.testing.assert_frame_equal(base, frame[base.columns])
        np.testing.assert_array_equal(
            a._forecast(frame, "control_corrected"), outputs[0]
        )
        pred = a._forecast(frame, "candidate_corrected")
        assert np.all(np.diff(pred, axis=1) >= -1e-12) and np.all(
            (pred >= 0) & (pred <= 1)
        )
        np.testing.assert_allclose(
            np.add.reduceat(pred, starts, axis=0),
            [[1, 2, 3]] * len(starts),
            rtol=0,
            atol=1e-9,
        )
        if name == "control_1":
            np.testing.assert_allclose(pred, outputs[0], rtol=0, atol=1e-9)
        else:
            outputs.append(pred)
    preds = np.stack(outputs, axis=1)
    preds[depth == 2, :, 2] = preds[depth == 2, :, 1]
    return base.reset_index(drop=True), preds, receipts


def analysis(frame, pred, groups, bootstrap):
    y = frame[METRICS[:3]].to_numpy(float)
    won = y[:, 0] == 1
    days, labels = pd.factorize(frame.race_date, sort=True)
    d = len(labels)
    markets = groups != "missing"
    info = dict(
        races=int(won.sum()),
        days=d,
        rows=len(frame),
        market_rows=int(markets.sum()),
        market_races=int(frame.loc[markets].race_id.nunique()),
    )
    loss = (pred - y[:, None, :]) ** 2
    loss[:, :, 0] = -np.log(pred[:, :, 0].clip(1e-15)) * won[:, None]

    def block(values):
        v = np.zeros((d, *values.shape[1:]))
        np.add.at(v, days, values)
        return v

    blocks = block(loss)
    count = block(np.column_stack([won, np.ones((len(won), 2))]))
    mean = blocks.sum(axis=0) / count.sum(axis=0)
    if bootstrap:
        draws = np.random.default_rng(45821).integers(d, size=(4000, d))
        weights = np.array(
            [np.bincount(row, minlength=d) for row in draws], dtype=float
        )

        def sample(vals):
            return (weights @ vals.reshape(d, -1)).reshape(4000, *vals.shape[1:])

        boot = sample(blocks) / sample(count)[:, None, :]
    market = []
    resampled = []
    cells = {}
    for group in ("model_higher", "model_lower"):
        use = groups == group
        n = block(use)
        gap = block((pred - y[:, None, :]) * use[:, None, None])
        signed = gap.sum(axis=0) / n.sum()
        cells[group] = dict(
            rows=int(n.sum()),
            actual=y[use].mean(axis=0).tolist(),
            signed_bias=signed.tolist(),
        )
        market.append(abs(signed))
        if bootstrap:
            resampled.append(abs(sample(gap) / sample(n)[:, None, None]))
    scores = np.column_stack((mean, np.mean(market, axis=(0, 2))))
    diff = scores - scores[0]
    if bootstrap:
        tout = np.concatenate(
            [boot, np.mean(resampled, axis=(0, 3))[:, :, None]], axis=2
        )
        ci = np.quantile(tout - tout[:, :1, :], [0.025, 0.975], axis=0)
    data = {}
    for i, name in enumerate(NAMES):
        entry = dict(score=scores[i].tolist(), delta=diff[i].tolist())
        if bootstrap:
            entry.update(low=ci[0, i].tolist(), high=ci[1, i].tolist())
        data[name] = entry
    return dict(info=info, arms=data, cells=cells)


def verify(window, frame, preds, labels):
    # Cross-check one fixed candidate using the unchanged prior-study evaluator.
    k = NAMES.index("clock_1")
    x = frame.copy()
    for label, i in [("control", 0), ("candidate", k)]:
        for j, h in enumerate(METRICS[:3]):
            x[label + "_corrected_" + h] = preds[:, i, j]
    x["market_group"] = labels
    s = summary(x, x[x.market_group != "missing"], ["corrected"])
    for j, h in enumerate(METRICS):
        if h == "market":
            item = s["market"]["corrected"]
            val = item["absolute_error_macro_delta"]
            bounds = item["absolute_error_macro_paired_day_95"]
        else:
            item = s["proper"]["corrected"][h]
            val = item["candidate_minus_control"]
            bounds = item["paired_day_95"]
        assert abs(window["arms"]["clock_1"]["delta"][j] - val) < 1e-12
        # The previous market scorer resamples only market-covered dates.
        if (
            h != "market"
            or x[x.market_group != "missing"].race_date.nunique()
            == window["info"]["days"]
        ):
            np.testing.assert_allclose(
                [window["arms"]["clock_1"][f][j] for f in ("low", "high")],
                bounds,
                atol=1e-12,
                rtol=0,
            )


def main():
    frame, preds, receipts = read()
    results = dict(
        metrics=METRICS,
        order=NAMES,
        sha=receipts,
        scorer=a.c.file_sha(Path(__file__)),
        previous_scorer=a.c.file_sha(prev.t.archive.SCORER),
    )
    estimates = {}
    for label, (start, end, n) in PLAN_DATA["windows"].items():
        selection = frame.race_date.between(start, end, inclusive="left")
        rows = frame.loc[selection].reset_index(drop=True)
        values = preds[selection]
        assert rows.race_id.nunique() == n
        with TemporaryDirectory() as temp:
            market, receipt = SCORER["market_panel"](
                rows.assign(control_corrected_win=values[:, 0, 0]),
                {"surface": "turf", "from": start, "until_exclusive": end},
                Path(temp) / "fixed.parquet",
                "corrected",
            )
        marked = rows[KEYS].merge(
            market[[*KEYS, "market_group"]], on=KEYS, how="left", validate="one_to_one"
        )
        groups = marked.market_group.fillna("missing").to_numpy()
        marked.to_parquet(OUT / f"{label}_groups.parquet", index=False)
        result = analysis(rows, values, groups, True)
        verify(result, rows, values, groups)
        result["receipt"] = receipt
        result["halves"] = {
            k: analysis(v, values[v.index], groups[v.index], False)
            for k, v in rows.groupby("training_anchor")
        }
        result["years"] = {
            k: analysis(v, values[v.index], groups[v.index], False)
            for k, v in rows.groupby(rows.race_date.str[:4])
        }
        if label == "recent":
            prior = pd.read_parquet(prev.OUT / "production_recipe.parquet")
            assert (
                a.c.file_sha(prev.OUT / "production_recipe.parquet")
                == json.loads((prev.OUT / "production_recipe.json").read_text())["sha"]
            )
            pd.testing.assert_frame_equal(rows[KEYS], prior[KEYS], check_dtype=False)
            old = a._forecast(prior, "corrected_cadence").copy()
            two = rows.groupby(KEYS[:2]).place.transform("sum").eq(2).to_numpy()
            old[two, 2] = old[two, 1]
            paired = values.copy()
            paired[:, 0] = old
            estimates["vs_prior_cadence"] = analysis(rows, paired, groups, True)
        estimates[label] = result
        print(label, result["info"], flush=True)
    results.update(estimates)
    save("evaluation.json", results)
    record = []
    for key in ["separate", "recent", "vs_prior_cadence"]:
        for label, block in [
            (key, results[key]),
            *results[key].get("years", {}).items(),
            *results[key].get("halves", {}).items(),
        ]:
            for name, item in block["arms"].items():
                if key == "vs_prior_cadence" and name == "control_1":
                    continue
                record.append(
                    dict(
                        period=label,
                        arm=name,
                        **block["info"],
                        **{
                            f"{h}_{metric}": v
                            for metric, values in item.items()
                            for h, v in zip(METRICS, values, strict=True)
                        },
                    )
                )
    pd.DataFrame(record).to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
