"""Augment the three v24 root learners with strictly dated mature dirt profiles."""

import datetime as dt
import sys
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_root import f, a, c, flat, keys, labels, heads, out
from .age_root_inputs import OUT
from . import dirt as d

FEATURES = [
    "age4_" + key
    for key in (
        "starts",
        "peak_idm_drop",
        "days_since_peak",
        "idm_trend",
        "finish_trend",
        "recent_finish",
        "last_vs_prior_finish",
        "win_rate",
        "win_if_top2",
        "win_if_top3",
        "starts_since_win",
        "days_since_win",
    )
]
RAW = ["race_date", "horse_id", "track_code", "field_size", "finish_order", "idm"]
LAG = 7


def divide(x, y):
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def project(cards, history):
    active = cards.track_code.eq(2) & cards.age.ge(4)
    q = cards.loc[active].copy()
    ref = (
        history.loc[history.track_code.eq(2) & history.finish_order.ge(1), RAW]
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    assert not ref.duplicated(["horse_id", "race_date"]).any()
    hkey = pd.Index(ref.horse_id.unique())

    def day(z):
        return pd.to_datetime(z.race_date).to_numpy("datetime64[D]").astype(np.int64)

    def serial(z):
        return hkey.get_indexer(z.horse_id) * 100000 + day(z)

    sorted_key = serial(ref)
    assert (np.diff(sorted_key) > 0).all()
    index = np.searchsorted(sorted_key, serial(q) - LAG, side="right")[
        :, None
    ] - np.arange(1, 11)
    found = (index >= 0) & (
        hkey.get_indexer(ref.horse_id)[index] == hkey.get_indexer(q.horse_id)[:, None]
    )
    gap = day(q)[:, None] - day(ref)[index]
    assert gap[found].min() >= LAG
    n = found.sum(1)
    idm = ref.idm.to_numpy(float)[index]
    finish = ref.finish_order.to_numpy(float)[index]
    merit = 1 - (finish - 1) / (ref.field_size.to_numpy(float)[index] - 1)

    def mean(x, start, end):
        mask = found[:, start:end]
        return divide(np.where(mask, x[:, start:end], 0.0).sum(1), mask.sum(1))

    best = np.argmax(np.where(found, idm, -np.inf), axis=1)
    idx = np.arange(len(q))
    won = found & (finish == 1)
    wins = won.sum(1)
    last = np.argmax(won, axis=1)
    values = np.column_stack(
        [
            n,
            np.where(n, idm[idx, best] - q.idm.to_numpy(float), np.nan),
            np.where(n, gap[idx, best], np.nan),
            mean(idm, 0, 3) - mean(idm, 3, 10),
            mean(merit, 0, 3) - mean(merit, 3, 10),
            mean(merit, 0, 3),
            mean(merit, 0, 1) - mean(merit, 1, 4),
            divide(wins, n),
            divide(wins, (found & (finish <= 2)).sum(1)),
            divide(wins, (found & (finish <= 3)).sum(1)),
            np.where(wins, last, n),
            np.where(wins, gap[idx, last], np.nan),
        ]
    )
    return cards.join(pd.DataFrame(values, columns=FEATURES, index=q.index))


def source(pins):
    original = c.read(out / "projection.json")
    assert original["sha"] == c.file_sha(out / "projected.parquet")
    pins.update(original["inputs"])
    raw = f.fitting.OUT / "training_full.parquet"
    assert c.file_sha(raw) == pins[str(raw)]
    hist = pd.read_parquet(raw, columns=RAW)
    z = pd.read_parquet(out / "projected.parquet")
    g = d.g
    path = g.p.forecast.dirt.t.HISTORY
    reg = flat.production._doc(g.p.INPUT / "report.json", "report_sha", pins)
    truth = g.sources._archive(
        path,
        reg["sources"][str(path)],
        pins,
        columns=[*keys, *labels],
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2024-01-01"),
            ("race_date", "<", "2026-01-01"),
        ],
    )
    z = project(z, hist)
    held = z.loc[z.track_code.eq(2) & z.race_date.ge("2024-01-01")].merge(
        truth, on=keys, validate="one_to_one", suffixes=("", "_actual")
    )
    assert len(held) == len(truth)
    pd.testing.assert_series_equal(
        held.finish_order,
        held.finish_order_actual,
        check_dtype=False,
        check_names=False,
    )
    return hist, z, held


def modern(pins, hist):
    proof = c.sealed(c.read(OUT / "source.json"), "source_sha")
    pins[str(OUT / "source.json")] = c.file_sha(OUT / "source.json")

    def read(k):
        p = OUT / (k + ".parquet")
        assert c.file_sha(p) == proof["files"][k]
        return project(pd.read_parquet(p), hist)

    return read("train"), read("test")


def contracts(pins, config):
    base = f.parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    cols = [*base["numeric"], *f.peer.FEATURES, *f.v20.FEATURES.values(), *f.ukc.AGE]
    assert not set(cols) & set(f.parent.ODDS_PROBES)
    spec = {
        **base,
        "numeric": cols,
        "categorical": [k for k in base["categorical"] if k not in f.v20.ROLES],
    }
    return [
        ("root", None, spec),
        ("turn", f._gate, {**spec, "numeric": [*cols, *f.turn.FEATURES]}),
        ("exposure", a.gate.novice_fields, spec),
    ]


def reference(anchor, rules, pins):
    if anchor.year < 2026:
        p = out / (str(anchor) + "-v24.parquet")
        assert c.file_sha(p) == c.read(p.with_suffix(".json"))["sha"]
        pins[str(p)] = c.file_sha(p)
        z = pd.read_parquet(p)
        arm = a.CANDIDATE
    else:
        r = flat.production._doc(a.gate.OUT / "report.json", "report_sha", pins)
        z = flat.production._table(
            a.gate.OUT / "raw.parquet", r["files"]["raw.parquet"], pins
        )
        arm = a.latest_check.CANDIDATE
    return f.fitting._rows_for_fold(z, rules)[
        keys + labels + [arm + "_" + k for k in heads]
    ].rename(columns={arm + "_" + k: "base_" + k for k in heads})


def run_one(anchor, base, held, hist, pins):
    config = f.parent.train.policy()
    bounds = f.parent.train.period(anchor, config)
    through = (
        c.sealed(c.read(OUT / "source.json"), "source_sha")["through"]
        if anchor.year == 2026
        else base.race_date.max()
    )
    left, right = f.parent.train._split(base, "flat", bounds, config, through)
    cards = f.fitting._rows_for_fold(held, bounds)
    result = reference(anchor, bounds, pins)
    pd.testing.assert_frame_equal(
        cards[keys + labels], result[keys + labels], check_dtype=False, check_exact=True
    )
    for day in [cards.race_date.min(), cards.race_date.max()]:
        block = cards.loc[cards.race_date.eq(day)]
        cutoff = (dt.date.fromisoformat(day) - dt.timedelta(days=LAG)).isoformat()
        guard = project(
            block.drop(columns=FEATURES).assign(**f.parent.ODDS_PROBES),
            hist.loc[hist.race_date.le(cutoff)],
        )
        pd.testing.assert_frame_equal(
            guard[FEATURES], block[FEATURES], check_exact=True
        )
    print(anchor, len(left), len(right), len(cards), flush=True)
    report = dict(
        bounds=bounds,
        latest=right.race_date.max(),
        forecast=cards.race_date.min(),
        races=cards.race_id.nunique(),
        rows=len(cards),
        features=FEATURES,
        lag=LAG,
        odds_probe=True,
        cutoff_probe=True,
        code=c.file_sha(__file__),
        fits={},
    )
    assert report["latest"] <= bounds["results_through"] < report["forecast"]
    report["comparison"] = "signed predictions"
    for model in (
        ["baseline", "age"] if anchor.month == 1 and anchor.year >= 2025 else ["age"]
    ):
        components = []
        for kind, gate, contract in contracts(pins, config):
            fit, calib = (
                flat._order(z.loc[gate(z)]) if gate else z for z in [left, right]
            )
            if model == "age":
                contract = {**contract, "numeric": [*contract["numeric"], *FEATURES]}
            folder = OUT / str(anchor) / model / kind
            receipt_path = OUT / (str(anchor) + ".json")
            reuse = (
                anchor == dt.date(2025, 1, 1)
                and receipt_path.exists()
                and c.read(receipt_path)["code"] != c.file_sha(__file__)
            )
            if reuse:
                old = c.sealed(c.read(receipt_path), "fit_sha")
                assert (
                    old["code"] == c.file_sha(OUT / "age_root_initial.py")
                    and old["bounds"] == bounds
                )
                report["original_training_sha"] = old["code"]
                pair = {}
                for role, files in old["fits"][model + "_" + kind]["files"].items():
                    p = folder / (role + ".txt")
                    assert (
                        c.file_sha(p) == files["sha"]
                        and c.file_sha(p.with_suffix(".json")) == files["contract_sha"]
                    )
                    pair[role] = (
                        lgb.Booster(model_file=str(p)),
                        c.read(p.with_suffix(".json")),
                    )
            else:
                pair = f.peer._fit_components(fit, calib, contract, anchor, pins)
            components.append(pair)
            record = dict(
                training=len(fit),
                calibration=len(calib),
                active=int((fit.age.ge(4) & fit.track_code.eq(2)).sum()),
                files={},
            )
            folder = OUT / str(anchor) / model / kind
            folder.mkdir(exist_ok=True, parents=True)
            for role, (booster, spec) in pair.items():
                path = folder / f"{role}.txt"
                if not reuse:
                    booster.save_model(str(path))
                    c.write(path.with_suffix(".json"), spec)
                splits = dict(
                    zip(
                        booster.feature_name(),
                        booster.feature_importance().tolist(),
                        strict=True,
                    )
                )
                record["files"][role] = dict(
                    sha=c.file_sha(path),
                    contract_sha=c.file_sha(path.with_suffix(".json")),
                    feature_splits={k: splits[k] for k in FEATURES if k in splits},
                )
            report["fits"][model + "_" + kind] = record
            print(anchor, model, kind, flush=True)
        forecast = a._mix(cards, *components)
        pd.testing.assert_frame_equal(
            forecast,
            a._mix(cards.assign(**f.parent.ODDS_PROBES), *components),
            check_exact=True,
        )
        values = forecast[[a.CANDIDATE + "_" + k for k in heads]].to_numpy(float)
        if model == "baseline":
            expected = result[["base_" + k for k in heads]].to_numpy(float)
            report["comparison"] = "retrained and verified"
            report["parity"] = float(np.abs(values - expected).max())
            print(anchor, "parity", report["parity"], flush=True)
            np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
        else:
            result[heads] = values
    p = OUT / (str(anchor) + ".parquet")
    result.to_parquet(p, index=False)
    report.update(sha=c.file_sha(p), inputs=pins.copy())
    c.write(p.with_suffix(".json"), c.seal(report, "fit_sha"))


@threadpool_limits.wrap(limits=1)
def run(years):
    pins = {}
    hist, train, target = source(pins)
    for year in years:
        base, held = modern(pins, hist) if year == 2026 else (train, target)
        for month in [1, 7]:
            run_one(dt.date(year, month, 1), base, held, hist, pins)


if __name__ == "__main__":
    run([int(y) for y in sys.argv[1:]] or [2025, 2026, 2024])
