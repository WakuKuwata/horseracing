"""Re-run frozen last-1F and 10% turf win variant on the 2023 and 2022 vintages."""

from argparse import ArgumentParser
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import refit5_turf_fit as train
from .refit5_turf_fit import OUT, ROOT, PREVIOUS
from .gap_five_one_replay import source
from .four_check_turf_replay import with_lock, check, win, update
from .four_check_turf_replay_base import graph
from .gap_fit_turf import K, EVENTS, a, c, e, fit, replay, study, PROBE
from .gap_fit_turf_correct import paid, podium


def prior_models(stamp, pins):
    if stamp.startswith("2023"):
        trees, weights, encoding, temperatures = replay.models(stamp, pins)
        v3, v4 = replay.layers(pins)[stamp]
        cat = dict(weights=weights, encoding=encoding, temperatures=temperatures)
    else:
        early = a._frame(e.OUT / "report.json", "report_sha", pins)
        name = "dated-v3-v4-layers.json"
        layers = c.read(replay.checked(e.OUT / name, early["files"][name], pins))[stamp]
        v3, v4 = [layers["trunk_v3"]], layers["v4"]
        receipt = a._frame(e.OUT / "fits" / stamp / "receipt.json", "fit_sha", pins)
        assert receipt["fit_sha"] == early["train_reports"][stamp]
        assert (
            max(receipt["calibration_max_dates"])
            <= receipt["window"]["results_through"]
            < stamp
        )

        def checked(name):
            filename = f"fits/{stamp}/{name}"
            return replay.checked(
                e.OUT / filename, receipt["fit_files"][filename], pins
            )

        trees = {
            s: (
                lgb.Booster(model_file=str(checked(s + "/model.txt"))),
                c.read(checked(s + "/model-inputs.json")),
            )
            for s in e.long.v2.STREAMS
        }
        cat = c.read(checked("category-model.json"))
        cat["temperatures"] = cat["temperature"]
    for model, _ in trees.values():
        assert not set(model.feature_name()) & set(PROBE)
    return trees, v3, v4, cat


def test_rows(year, pins):
    reg = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)
    path = "long-rival-training.parquet"
    filters = [
        ("track_code", "=", 1),
        ("race_date", ">=", year + "-01-01"),
        ("race_date", "<", str(int(year) + 1) + "-01-01"),
    ]
    rows = e.flat._order(
        pd.read_parquet(
            replay.checked(e.long.OUT / path, reg["files"][path], pins), filters=filters
        )
    )
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(rows))
    proof = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        replay.checked(path, proof["sources"][str(path)], pins),
        columns=K + missing,
        filters=filters,
    )
    rows = e.flat._join(rows, extra, missing).drop(columns="finish_order")
    assert not set(rows) & set(PROBE)
    return rows


def logits(stamp, frame, cutoff):
    scores, signatures = {}, {}
    for name in ["win", *e.long.v2.STREAMS]:
        path = ROOT / stamp / (name + ".parquet")
        receipt = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert receipt["odds_invariant"] and receipt["last_cal"] <= cutoff < stamp
        assert receipt["sha"] == c.file_sha(path)
        assert receipt["code"] == c.file_sha(train.__file__)
        assert receipt["model"] == c.file_sha(path.with_suffix(".txt"))
        assert receipt["info"] == c.file_sha(path.with_suffix(".meta.json"))
        if stamp.startswith("2023") and name != "win":
            previous = c.sealed(
                c.read(study.AR / "gap-fit-v1/turf/last.json"), "root_sha"
            )
            # The earlier experiment used these trees for all three stages.
            prior = previous["folds"][stamp]["streams"][name]
            assert receipt["model"] == prior["sha"]
            assert receipt["info"] == prior["input_sha"]
        extra = PREVIOUS / "inputs.parquet"
        assert receipt["inputs"][str(extra)] == c.file_sha(extra)
        assert receipt["test"] == frame.race_date.min() and receipt["n"] == len(frame)
        signatures[name] = receipt["fit_sha"]
        columns = ["logit1"] if name == "win" else ["logit2", "logit3"]
        src = pd.read_parquet(path, columns=K + columns)
        data = frame[K + ["field_size"]].merge(src, on=K, validate="1:1")
        assert (
            len(src) == len(frame) and np.isfinite(data[columns].to_numpy(float)).all()
        )
        pd.testing.assert_frame_equal(frame[K], data[K], check_dtype=False)
        scores[name] = data
    return scores, signatures


def roots(stamp, rows, incumbent, cutoff, pins):
    trees, v3, v4, cat = prior_models(stamp, pins)
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    scores, hashes = logits(stamp, rows, cutoff)
    args = trees, v3, v4, fields, cat
    old = graph(rows, *args)
    np.testing.assert_allclose(old, incumbent, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(old, graph(rows.assign(**PROBE), *args))
    for name in scores:
        current = "both_rival_sources" if name == "win" else name
        spec = c.read(ROOT / stamp / (name + ".meta.json"))
        assert spec["numeric"] == trees[current][1]["numeric"] + ["cha_last_index"]
        assert spec["categorical"] == trees[current][1]["categorical"]

    def predict(frame, feed):
        changed = graph(frame, *args, feed)
        direct, reduced = with_lock(frame, changed, incumbent)
        stage = feed["win"]
        joint, bound = update(stage, direct, win(stage), 10)
        np.testing.assert_array_equal(joint[:, 1:], direct[:, 1:])
        return dict(control=incumbent, direct=direct, joint=joint), dict(
            direct=reduced, joint=bound
        )

    raw, limits = predict(rows, scores)
    probe, _ = predict(
        rows.assign(**PROBE), {k: v.assign(**PROBE) for k, v in scores.items()}
    )
    for name in raw:
        np.testing.assert_array_equal(raw[name], probe[name])
    return raw, dict(
        hashes=hashes, limits=limits, control_error=float(np.abs(old - incumbent).max())
    )


def forecast(ctx, history, year):
    base, rec, frame, coeff, v7, root = source(year)
    pins = {}
    data = test_rows(year, pins)
    pd.testing.assert_frame_equal(data[K], frame[K], check_dtype=False)
    chosen = np.flatnonzero(
        (ctx.days >= year + "-01-01") & (ctx.days < str(int(year) + 1) + "-01-01")
    )
    pd.testing.assert_frame_equal(
        ctx.root.iloc[chosen][K].reset_index(drop=True), frame[K], check_dtype=False
    )
    ctx.p7 = ctx.p7.copy()
    prior15 = ctx.prior[15].copy()
    output = []
    trace = {}
    for stamp, fold in rec["folds"].items():
        assert fold["v29_last"] <= fold["through"] < stamp
        assert fold["through"] == str(
            (pd.Timestamp(stamp) - pd.Timedelta(days=8)).date()
        )
        learn = np.flatnonzero(
            (ctx.days >= fold["since"]) & (ctx.days <= fold["through"])
        )
        past = fit.prev.panelize(ctx.root.iloc[learn], prior15[learn])
        card = a.flat._join(
            past.rows, ctx.cards.iloc[learn], ["track_code", *a.v15.CONNECTIONS]
        )
        ledger = a._history_ledger(card)
        theta = {int(k): np.array(v) for k, v in coeff[stamp]["fit"].items()}
        assert set(theta) == set(fit.RECIPES)
        now = np.flatnonzero(frame.training_anchor.eq(stamp))
        idx = chosen[now]
        rows = data.iloc[now].reset_index(drop=True)
        view = base.iloc[now].reset_index(drop=True)
        small = rows.field_size.lt(8).to_numpy(bool)
        cards = view[K].merge(
            history[K + ["track_code"] + podium.INPUTS], on=K, validate="1:1"
        )
        pd.testing.assert_frame_equal(cards[K], view[K], check_dtype=False)
        bundle = fold["v31"]
        if bundle is not None:
            assert fold["v31_last"] <= fold["through"] and bundle["weight"] == 0.25
        else:
            assert stamp == "2022-01-01"
        tape = view[K + EVENTS].copy()
        raw, trace[stamp] = roots(stamp, rows, root[now], fold["through"], pins)
        trace[stamp].update(v31=bundle is not None, through=fold["through"])
        assert a.specialist.WEIGHT == 0.4
        for arm, p in raw.items():
            ctx.p7[idx] = v7[now] + 0.60 * (p - root[now])
            pred, parents, _ = fit.predict(ctx, idx, {}, theta, ledger)
            np.testing.assert_array_equal(
                pred, fit.predict(ctx, idx, {}, theta, ledger, True)[0]
            )
            if arm == "control":
                prior15[idx] = parents[15]
            parent = paid(pred, small)
            final = (
                parent.copy()
                if bundle is None
                else podium.correct(cards, parent, bundle)
            )
            if bundle is not None:
                np.testing.assert_array_equal(
                    final, podium.correct(cards.assign(**PROBE), parent, bundle)
                )
            if arm == "direct":
                fixed = view[["control_final_" + h for h in EVENTS]].to_numpy(float)
                final, trace[stamp]["limits"]["direct_final"] = with_lock(
                    rows, final, fixed
                )
            for stage, prob in [("raw", paid(p, small)), ("final", final)]:
                ref = view[["control_" + stage + "_" + k for k in EVENTS]].to_numpy(
                    float
                )
                check(prob, view, small, ref)
                if arm == "control":
                    np.testing.assert_array_equal(prob, ref)
                if arm == "direct":
                    np.testing.assert_array_equal(prob[:, 0], ref[:, 0])
                tape[[f"{arm}_{stage}_{k}" for k in EVENTS]] = prob
        ctx.p7[idx] = v7[now]
        output.append(tape)
        print(stamp, trace[stamp], flush=True)
    result = pd.concat(output, ignore_index=True)
    assert result[K].equals(base[K])
    path = OUT / (year + ".parquet")
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                source=rec["report_sha"],
                pins=pins,
                folds=trace,
                year=year,
                n=len(result),
                races=result.race_id.nunique(),
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
                dependencies={
                    path: c.file_sha(Path(__file__).with_name(path + ".py"))
                    for path in (
                        "four_check_turf_replay",
                        "four_check_turf_replay_base",
                        "gap_five_one_replay",
                    )
                },
            ),
            "pred_sha",
        ),
    )


@threadpool_limits.wrap(limits=1)
def main(years):
    ctx = fit.load()
    plan = c.sealed(c.read(study.OUT / "plan.json"), "plan_sha")
    assert c.file_sha(study.F) == plan["sources"][str(study.F)]
    history = study.panel("turf")
    for year in years:
        forecast(ctx, history[history.race_date.str.startswith(year)], year)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", nargs="+", choices=["2023", "2022"])
    main(parser.parse_args().years)
