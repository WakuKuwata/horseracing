"""2023 half-year turf replay. Only the two long-history PL tree streams change."""

from datetime import date
from time import monotonic
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import turf_three_year_2023 as replay
from . import flat_podium as study

c, a, e, fit = study.c, replay.a, replay.e, replay.fit
K, EVENTS = study.K, study.EVENTS
OUT = study.AR / "gap-fit-v1/turf"
INPUT = OUT.parent / "inputs.parquet"
STAMPS = ["2023-01-01", "2023-07-01"]
PAIR = ["cha_won", "cha_even", "cha_behind"]
EXTRA = dict(
    control=[], both=PAIR + ["cha_last_index"], pair=PAIR, last=["cha_last_index"]
)
PROBE = {**e.QUOTE_PROBE, "odds10_place": 4.5}


def read_train(pins):
    config = a._frame(e.long.OUT / "registration.json", "registration_sha", pins)
    receipt = a._frame(e.long.OUT / "inputs.json", "input_sha", pins)
    assert config["registration_sha"] == receipt["registration_sha"]
    name = "long-rival-training.parquet"
    path = replay.checked(e.long.OUT / name, receipt["files"][name], pins)
    df = pd.read_parquet(path, filters=[("race_date", "<", "2024-01-01")])
    assert not set(df) & set(PROBE)
    assert df.track_code.isin([1, 2]).all()
    return df, config["architecture"]


def add_features(df, pins):
    pins[str(INPUT)] = c.file_sha(INPUT)
    src = pd.read_parquet(INPUT, columns=K + ["cha_paired_result", "cha_last_index"])
    assert src.cha_paired_result.dropna().isin([1, 2, 3]).all()
    df = e.flat._join(df, src, ["cha_paired_result", "cha_last_index"])
    paired = df.pop("cha_paired_result")
    for i, key in enumerate(PAIR, 1):
        df[key] = paired.eq(i).fillna(False).astype("float32")
    assert df[PAIR].sum(1).eq(paired.notna()).all()
    return df


def data_for_test(training, pins):
    data = e.flat._order(
        training[training.track_code.eq(1) & training.race_date.str.startswith("2023")]
    )
    missing = sorted(set(e.rules.CARD).union(e.prior.CARD) - set(data))
    proof = a._frame(e.flat.SOURCE / "registration.json", "registration_sha", pins)
    path = e.flat.SOURCE / "features.parquet"
    extra = pd.read_parquet(
        replay.checked(path, proof["sources"][str(path)], pins),
        columns=K + missing,
        filters=[
            ("track_code", "=", 1),
            ("race_date", ">=", STAMPS[0]),
            ("race_date", "<", "2024-01-01"),
        ],
    )
    return e.flat._join(data, extra, missing).drop(columns="finish_order")


def train(rows, architecture, arm, stamp):
    cfg = e.train.policy()
    day = date.fromisoformat(stamp)
    window = e.train.period(day, cfg)
    cfg = {**cfg, "history_from": {**cfg["history_from"], "flat": "2007-01-01"}}
    learn, tune = e.train._split(rows, "flat", window, cfg, rows.race_date.max())
    assert (
        learn.race_date.max()
        < tune.race_date.min()
        <= tune.race_date.max()
        <= window["results_through"]
        < stamp
    )
    details = dict(
        window=window,
        learn=len(learn),
        tune=len(tune),
        start=learn.race_date.min(),
        fit_last=learn.race_date.max(),
        calibration_last=tune.race_date.max(),
        streams={},
    )
    fitted = {}
    for s, r in architecture.items():
        t = monotonic()
        spec = dict(r, numeric=r["numeric"] + EXTRA[arm])
        assert not set(spec["numeric"] + spec["categorical"]) & set(PROBE)
        model, meta = e.train._fit_flat(learn, tune, spec, day)
        assert model.feature_name() == spec["numeric"] + spec["categorical"]
        path = OUT / arm / stamp / (s + ".txt")
        path.parent.mkdir(exist_ok=True, parents=True)
        model.save_model(str(path))
        c.write(path.with_suffix(".json"), meta)
        counts = dict(
            zip(model.feature_name(), model.feature_importance().tolist(), strict=True)
        )
        details["streams"][s] = dict(
            sha=c.file_sha(path),
            input_sha=c.file_sha(path.with_suffix(".json")),
            splits={k: counts[k] for k in EXTRA[arm]},
        )
        fitted[s] = (model, meta)
        print(
            arm,
            stamp,
            s,
            round(monotonic() - t, 1),
            details["streams"][s]["splits"],
            flush=True,
        )
    return fitted, details


def roots(arms):
    OUT.mkdir(exist_ok=True, parents=True)
    pins = {}
    rows, architecture = read_train(pins)
    if any(arm != "control" for arm in arms):
        rows = add_features(rows, pins)
    cards = data_for_test(rows, pins)
    assert not set(cards) & set(PROBE)
    fields = a._frame(e.branch.OUT / "registration.json", "registration_sha", pins)[
        "added_rival_features"
    ]
    layers = replay.layers(pins)
    assert list(layers) == STAMPS
    for arm in arms:
        out = []
        report = {}
        for stamp, (v3, v4) in layers.items():
            part = cards[
                cards.race_date.lt(STAMPS[1])
                if stamp == STAMPS[0]
                else cards.race_date.ge(STAMPS[1])
            ].reset_index(drop=True)
            trees, w, vocab, temp = replay.models(stamp, pins)
            report[stamp] = dict(saved=True)
            if arm != "control":
                trees, report[stamp] = train(rows, architecture, arm, stamp)

            def graph(data):
                trunk = e.long._graph(data, trees, v3, v4)["v4"]
                sizes = e.flat.refinement.odds.sizes_from_ids(data.race_id.to_numpy())
                x = e.branch._design(data, fields, vocab)
                logits = e.branch.model._embedding(x, sizes, w, True)[3]
                cat = e.flat.refinement._marginals(
                    logits + e.flat.refinement._offset(data), sizes, temp
                )
                return 0.75 * trunk + 0.25 * cat

            p = graph(part)
            np.testing.assert_array_equal(p, graph(part.assign(**PROBE)))
            out.append(a._with_predictions(part[K], p, "foundation"))
        path = OUT / f"{arm}.parquet"
        merged = pd.concat(out, ignore_index=True)
        assert len(merged) == 21314 and merged.race_id.nunique() == 1590
        merged.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            c.seal(
                dict(
                    arm=arm,
                    extra=EXTRA[arm],
                    sha=c.file_sha(path),
                    source=pins,
                    folds=report,
                    price_invariant=True,
                    code=c.file_sha(__file__),
                ),
                "root_sha",
            ),
        )
        print(arm, "roots complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=list(EXTRA))
    with threadpool_limits(limits=1):
        roots(parser.parse_args().arms)
