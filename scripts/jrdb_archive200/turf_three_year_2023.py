"""2023 calendar replay for the previously locked turf all_3 candidate."""

import json
from pathlib import Path
from unittest.mock import patch
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .turf_three_year_2023_fit import a, e, fit, lock, OUT, PLAN

KEYS, LABELS = a.KEYS, a.LABELS
JULY = "2023-07-01"


def checked(path, digest, pins):
    return e.flat._checked_file(path, digest, pins)


def layers(pins):
    ref = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)
    name = "registered-vintages.json"
    saved = e.c.read(checked(e.long.OUT / name, ref["files"][name], pins))
    earlier = a._frame(e.prior.ROUND03 / "report.json", "report_sha", pins)
    chain = a._frame(e.rules.OUT / "locked-chain.json", "lock_sha", pins)
    base = saved["v3"][JULY][0]
    assert base["model_report_sha"] == earlier["report_sha"]
    shifts = saved["v4"][JULY]
    assert [s["round"] for s in shifts] == chain["promoted_rounds"]
    params = []
    for item in shifts:
        n = item["round"]
        folder = e.rules.OUT / f"round-{n:03}"
        report = a._frame(folder / "report.json", "report_sha", pins)
        assert report["report_sha"] == chain["rounds"][n - 1]["report_sha"]
        params.append(
            e.c.read(checked(folder / "models.json", report["model_sha"], pins))[
                "parameters"
            ]
        )
    result = {}
    for stamp in ("2023-01-01", JULY):
        record = earlier["anchor_fits"][stamp]
        v3 = [dict(base, weights=record["1-0.01"], trained_through=record["through"])]
        v4 = [
            dict(layer, fit=param[stamp])
            for layer, param in zip(shifts, params, strict=True)
        ]
        if stamp == JULY:
            assert v3 == saved["v3"][stamp] and v4 == saved["v4"][stamp]
        end = str((pd.Timestamp(stamp) - pd.Timedelta(days=8)).date())
        assert max(record["through"], *[s["fit"]["through"] for s in v4]) <= end
        result[stamp] = (v3, v4)
    return result


def models(stamp, pins):
    if stamp == JULY:
        root = e.long.OUT
        receipt = a._frame(root / "folds" / stamp / "receipt.json", "fold_sha", pins)
        assert (
            receipt["fold_sha"]
            == a._frame(root / "raw-report.json", "report_sha", pins)["folio"][stamp]
        )
        assert receipt["calibration_last"] <= "2023-06-23"
        files = {
            f"{s}/{k}": checked(root / v["path"], v["sha256"], pins)
            for s, b in receipt["files"].items()
            for k, v in b.items()
        }
        signed = a._frame(e.branch.OUT / "raw-report.json", "report_sha", pins)["fits"][
            stamp
        ]
        assert signed["calibration_through"] <= "2023-06-23"
        cat = e.c.read(
            checked(e.branch.OUT / f"fits/{stamp}.json", signed["model_sha"], pins)
        )["rival_and_categories"]
        temperature = cat["temperatures"]
    else:
        receipt = a._frame(OUT / "fit.json", "fit_sha", pins)
        assert (
            receipt["window"]["anchor"] == stamp
            and max(receipt["calibration_last"]) <= "2022-12-24"
        )
        files = {
            k: checked(OUT / k, digest, pins) for k, digest in receipt["files"].items()
        }
        cat = e.c.read(files["category.json"])
        temperature = cat["temperature"]
    trees = {
        s: (
            lgb.Booster(model_file=str(files[f"{s}/model.txt"])),
            e.c.read(files[f"{s}/model-inputs.json"]),
        )
        for s in e.long.v2.STREAMS
    }
    return trees, [np.asarray(w) for w in cat["weights"]], cat["encoding"], temperature


def foundation(frame, pins):
    src = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)
    name = "long-rival-training.parquet"
    filt = [
        ("track_code", "=", 1),
        ("race_date", ">=", "2023-01-01"),
        ("race_date", "<", "2024-01-01"),
    ]
    data = pd.read_parquet(
        checked(e.long.OUT / name, src["files"][name], pins), filters=filt
    )
    data = e.flat._order(data)
    pd.testing.assert_frame_equal(
        data[[*KEYS, "finish_order"]], frame[[*KEYS, "finish_order"]], check_dtype=False
    )
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(data.columns))
    source = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        checked(path, source["sources"][str(path)], pins),
        columns=KEYS + missing,
        filters=filt,
    )
    data = e.flat._join(data, extra, missing)
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    blocks = []
    assert e.frozen.WEIGHT == 0.25
    for stamp, (v3, v4) in layers(pins).items():
        rows = data.loc[
            data.race_date.lt(JULY) if stamp < JULY else data.race_date.ge(JULY)
        ].reset_index(drop=True)
        trees, weights, vocab, temp = models(stamp, pins)

        def forecast(card):
            long = e.long._graph(card, trees, v3, v4)["v4"]
            sizes = e.flat.refinement.odds.sizes_from_ids(card.race_id.to_numpy())
            design = e.branch._design(card, fields, vocab)
            score = e.branch.model._embedding(design, sizes, weights, True)[3]
            cat = e.flat.refinement._marginals(
                score + e.flat.refinement._offset(card), sizes, temp
            )
            return 0.75 * long + 0.25 * cat

        p = forecast(rows)
        np.testing.assert_array_equal(p, forecast(rows.assign(**e.QUOTE_PROBE)))
        blocks.append(p)
        print(stamp, "foundation", len(rows), flush=True)
    result = np.vstack(blocks)
    signed = a._frame(e.frozen.OUT / "report.json", "report_sha", pins)
    name = "strict-archive-raw.parquet"
    known = a._year(a._table(e.frozen.OUT / name, signed["files"][name], pins), "2023")
    both = known.merge(
        frame[KEYS].assign(pos=np.arange(len(frame))), on=KEYS, validate="one_to_one"
    )
    assert len(both) > 1000
    gap = a._assert_vectors(result[both.pos], a._forecast(both, e.frozen.BOTH))
    return result, dict(races=both.race_id.nunique(), rows=len(both), gap=gap)


@threadpool_limits.wrap(limits=1)
def main():
    doc = lock()
    assert PLAN.read_bytes() == (OUT / "plan.json").read_bytes()
    start, stop, n, h = doc["window"]
    pins = {
        str(p.resolve()): e.c.file_sha(p)
        for p in [PLAN, Path(__file__), Path(a.__file__), Path(fit.__file__)]
    }
    ctx = fit.load()
    target = np.flatnonzero((ctx.days >= start) & (ctx.days < stop))
    frame = ctx.root.iloc[target][[*KEYS, *LABELS, "training_anchor"]].reset_index(
        drop=True
    )
    assert (
        frame.race_id.nunique() == n
        and len(frame) == h
        and frame.race_date.str[:7].nunique() == 12
    )
    root, witness = foundation(frame, pins)
    print("foundation overlap", witness, flush=True)
    with patch.multiple(a, YEARS=("2023",), SUPPORT=("2022", "2023")):
        manifest, anc, _, record = a._ancestry(pins)
        dated, history, form, cards = a._annual_reference(manifest, anc, record, pins)
    pc = dated["2023"]
    canonical = a._public_roots(pins)["2023"]
    pd.testing.assert_frame_equal(pc["v7"].rows[KEYS], frame[KEYS], check_dtype=False)
    np.testing.assert_array_equal(pc["v7"].p, ctx.p7[target])
    ref, checks, stages = a._inject(frame, pc, history, form, cards, canonical, root)
    assert not any(v["held_by_race"] for v in checks.values())
    ctx.p7 = ctx.p7.copy()
    ctx.p7[target] = stages["v7"]
    prior = {k: v.copy() for k, v in ctx.prior.items()}
    prior[10] = ctx.p7
    x13 = ctx.x13.copy()
    result = []
    traces = {}
    for stamp, rows in ctx.root.iloc[target].groupby("training_anchor"):
        now = pd.Timestamp(stamp)
        first = (now - pd.DateOffset(years=3)).date().isoformat()
        last = (now - pd.Timedelta(days=8)).date().isoformat()
        train = np.flatnonzero((ctx.days >= first) & (ctx.days <= last))
        idx = rows.index.to_numpy()
        assert ctx.days[train][-1] <= last < stamp <= ctx.days[idx][0]
        theta, ledger = fit.train(ctx, prior, x13, train, fit.RECIPES, False)
        p, parents, x = fit.predict(ctx, idx, {}, theta, ledger)
        test, others, _ = fit.predict(ctx, idx, {}, theta, ledger, True)
        np.testing.assert_array_equal(p, test)
        # Verify the fast vectorized implementation against the existing stack.
        pos = np.searchsorted(target, idx)
        updated = dict(
            pc, v15_ledger=ledger, **{f"v{k}_fit": v for k, v in theta.items()}
        )
        check, held, _ = a._inject(
            frame.iloc[pos].reset_index(drop=True),
            updated,
            history,
            form,
            cards,
            canonical,
            root[pos],
        )
        assert not any(x["held_by_race"] for x in held.values())
        alt = {s: pc[f"v{s}_fit"] for s in theta}
        same = fit.predict(ctx, idx, {}, alt, pc["v15_ledger"])[0]
        np.testing.assert_array_equal(
            same, fit.predict(ctx, idx, {}, alt, pc["v15_ledger"], True)[0]
        )
        parity = dict(
            control=a._assert_vectors(ref[pos], same),
            candidate=a._assert_vectors(check, p),
        )
        for s in (13, 15, 16):
            np.testing.assert_array_equal(parents[s], others[s])
            prior[s][idx] = parents[s]
        x13[idx] = x
        result.append(p)
        traces[stamp] = dict(
            parity=parity,
            first=ctx.days[train][0],
            last=ctx.days[train][-1],
            train_races=ctx.root.iloc[train].race_id.nunique(),
            train_rows=len(train),
            test_races=rows.race_id.nunique(),
            fit={k: v.tolist() for k, v in theta.items()},
        )
        print(stamp, "candidate", traces[stamp]["last"], flush=True)
    pred = np.vstack(result)
    for p in (ref, pred):
        fit.prev.panelize(frame, p)
    tape = a._with_predictions(frame, root, "foundation")
    tape = a._with_predictions(tape, stages["v7"], "v7")
    tape = a._with_predictions(tape, ref, "control_corrected")
    tape = a._with_predictions(tape, pred, "candidate_corrected")
    path = OUT / "predictions.parquet"
    tape.to_parquet(path, index=False)
    proof = dict(
        pins=pins,
        sha=e.c.file_sha(path),
        annual={k: v for k, v in pc.items() if k.endswith(("gap", "through"))},
        checks=checks,
        overlap=witness,
        folds=traces,
        price_probe_max_gap=0,
    )
    (OUT / "replay.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
