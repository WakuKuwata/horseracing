"""Six-month refits for probability-slope stabilization and dirt form diagnostics."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_second as f

c, up, cols, K, EVENTS = f.c, f.up, f.cols, f.K, f.EVENTS
OUT = f.OUT.parent / "rolling-dirt-stability-v1"
LOCK = "third30"
V = f.old.V32
TREND = ["idm_change", "idm_recent", "clock_gain", "clock_last_gain"]
SIGNALS = TREND + [
    "diverge",
    "stale_high",
    "weak_clock",
    "flat_idm",
    "overlap",
    "trend_missing",
]
SMOOTH = {
    f"{group}_{heads}_{n}_{pct}": [group, heads, n, pct]
    for group in ["prob", "ratio", "both"]
    for heads in (["two", "joint"] if group != "ratio" else ["two"])
    for n in [2, 4, 6]
    for pct in [50, 100]
}
FORM = {
    f"{mode}_{head}": [mode, head]
    for mode in ["trend", "signal"]
    for head in ["two", "joint"]
}
PLAN = dict(
    lock=LOCK,
    coefficients=SMOOTH,
    form=FORM,
    refit="Prior 3 years available from 2022, D-8. 2023 model warmup, then 2024 through 2026-11-01. Both top2 and place have fixed 30% weight. No same-day quotes.",
    stabilize="Mean raw slopes over last n Jan/July fits incl current, mix at pct into current standardized design. Intercept and offset multiplier of one remain. prob = v32 win/top2/place. ratio = only the 2-vs-3 learned logit slope. joint also smooths the three v32 slopes in third.",
    evaluation="Compare to v32 and locked third30. All, each year, 2025+, 2025H2+, latest year. Lower top2, place Briers and fixed-v32 market MAE with identical win or lower NLL. Strict 3 score decision separate. Also require lower late exact-second market error vs v32 and overall nonworse changed scores vs lock for promotion. Reused periods, no live changes.",
    windows="Compare 3,5,7 year heads on common dates. Separate comparison if insufficient coverage.",
    direct="Use actual root targets for second and third. Independent models, no prices.",
)


def freeze():
    OUT.mkdir(exist_ok=True)
    proof = c.sealed(c.read(f.OUT / "fits.json"), "fit_sha")
    assert (
        proof["sha"] == c.file_sha(f.OUT / "predictions.parquet")
        and proof["odds_invariant"]
    )
    arch = f.replay.prev
    sources = c.read(arch.OUT / "plan.json")["sources"]
    sha = {str(k): c.file_sha(k) for k in (arch.HISTORY, arch.old.F)}
    assert all(sha[k] == sources[k] for k in sha)
    a = c.seal(
        dict(
            plan=PLAN,
            base=proof["fit_sha"],
            sources=sha,
            code=c.file_sha(Path(__file__)),
        ),
        "plan_sha",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert a == c.read(path)
    else:
        c.write(path, a)


def form_data(z):
    arch = f.replay.prev
    raw = pd.read_parquet(
        arch.HISTORY,
        columns=["horse_id", "race_date", "idm", "finish_order"],
        filters=[("track_code", "=", 2)],
    )
    raw = raw[raw.finish_order.ge(1)].sort_values(["horse_id", "race_date"])
    assert not raw.duplicated(["horse_id", "race_date"]).any()
    info = pd.read_parquet(
        arch.old.F,
        columns=K + ["idm", "last5_clock_trend", "form_time_gap_km_last"],
        filters=[("track_code", "=", 2), ("race_date", ">=", "2022")],
    )
    d = z.merge(info, on=K, validate="one_to_one")
    assert d[K].equals(z[K])
    ids = pd.Index(raw.horse_id.unique())

    def keys(a):
        return ids.get_indexer(a.horse_id) * 100000 + a.race_date.to_numpy(
            "datetime64[D]"
        ).astype("int64")

    order = keys(raw)
    assert (np.diff(order) > 0).all()
    where = np.searchsorted(order, keys(d) - 7, side="right")[:, None] - np.arange(1, 7)
    valid = (where >= 0) & (
        ids.get_indexer(raw.horse_id)[where] == ids.get_indexer(d.horse_id)[:, None]
    )
    assert (keys(d)[:, None] - order[where])[valid].min() >= 7
    hist = pd.DataFrame(np.where(valid, raw.idm.to_numpy(float)[where], np.nan))
    recent = hist.iloc[:, :3].mean(axis=1)
    z = z.copy()
    z["idm_change"] = d.idm - recent
    z["idm_recent"] = recent - hist.iloc[:, 3:].mean(axis=1)
    z["clock_gain"] = -d.last5_clock_trend
    z["clock_last_gain"] = d.form_time_gap_km_mean3 - d.form_time_gap_km_last
    z["diverge"] = z.idm_change.clip(lower=0) * (-z.clock_gain).clip(lower=0)
    z["stale_high"] = d.idm_vs_field.clip(lower=0) * (-z.idm_recent).clip(lower=0)
    p2 = d.v32_top2 - d.v32_win
    z["weak_clock"] = p2 * (-z.clock_gain).clip(lower=0)
    z["flat_idm"] = p2 * (-z.idm_change).clip(lower=0)
    z["overlap"] = (
        p2.gt(0.1) & p2.le(0.15) & d.idm_vs_field.gt(0) & d.idm_vs_field.le(5)
    ).astype(float)
    z["trend_missing"] = z[TREND].isna().sum(axis=1)
    return z


def smooth(models, features, pct):
    cur = models[-1]
    assert all(m["features"] == cur["features"] for m in models)
    weights = np.array(cur["weights"])
    for name in features:
        j = cur["features"].index(name)
        slopes = [m["weights"][j + 1] / m["scale"][j] for m in models]
        weights[j + 1] += (
            pct / 100 * (np.mean(slopes) * cur["scale"][j] - weights[j + 1])
        )
    return dict(cur, weights=weights.tolist())


def design(z, head, extra):
    if head == "two":
        x, off, _ = f.old.second_design(z)
    else:
        x, off = f.exact_design(z, 2)
    return x.join(z[extra]) if extra else x, off


def train_form(train, head, extra):
    rows = train[train.place & ~train.win if head == "two" else ~train.top2]
    x, off = design(rows, head, extra)
    return up.fit(
        x,
        off,
        rows.top2.to_numpy(float) if head == "two" else rows.place.to_numpy(float),
    )


def predict(feed, models):
    assert not set(EVENTS).intersection(feed)
    active = feed.field_size.ge(8).to_numpy()
    a = feed[active]
    field = f.Field(a)
    v = feed[V].to_numpy(float)
    scores = {}
    for head in ("two", "three"):
        for kind, extra in [("orig", []), ("trend", TREND), ("signal", SIGNALS)]:
            x, off = design(a, head, extra)
            matrix = up.matrix(x, models[-1][kind][head])
            scores[head, kind] = (matrix, off)

    def calc(head, m, kind="orig"):
        x, off = scores[head, kind]
        return off + x @ m["weights"]

    def make(two, three):
        p = v.copy()
        mass = field.allocate(two, field.room)
        p[active, 1] += 0.30 * (field.win + mass - v[active, 1])
        anchor = p[active, 1]
        raw = anchor + field.allocate(three, 1 - anchor)
        p[active, 2] += (raw - p[active, 2]) * 30 / 100
        return p

    latest = models[-1]["orig"]
    two, three = calc("two", latest["two"]), calc("three", latest["three"])
    preds = {LOCK: make(two, three)}
    for tag, (group, heads, n, pct) in SMOOTH.items():
        m = [r["orig"] for r in models[-n:]]
        feats = (V if group != "ratio" else []) + (
            ["offset"] if group != "prob" else []
        )
        beta = smooth([r["two"] for r in m], feats, pct)
        gamma = (
            smooth([r["three"] for r in m], V, pct)
            if heads == "joint"
            else latest["three"]
        )
        preds[tag] = make(calc("two", beta), calc("three", gamma))
    for tag, (kind, head) in FORM.items():
        m = models[-1][kind]
        preds[tag] = make(
            calc("two", m["two"], kind),
            calc("three", m["three"], kind) if head == "joint" else three,
        )
    return preds


def run():
    freeze()
    z = form_data(f.history())
    saved = c.read(f.OUT / "fits.json")["folds"]
    blocks = []
    folds = {}
    for key in sorted(saved):
        day = pd.Timestamp(key)
        start = str((day - pd.DateOffset(years=3)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = z[z.race_date.between(start, last) & z.field_size.ge(8)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        assert train.race_date.max() <= last < key <= test.race_date.min()
        cur = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
            orig=dict(two=f.old.fit_second(train), three=f.exact_train(train, 2)),
        )
        assert cur["orig"]["two"] == saved[key]["second"]
        folds[key] = cur
        if key < "2024":
            continue
        assert cur["orig"]["three"] == saved[key]["outside"]
        for kind, extra in [("trend", TREND), ("signal", SIGNALS)]:
            cur[kind] = {h: train_form(train, h, extra) for h in ("two", "three")}
        feed = test[f.FEATURES + SIGNALS]
        preds = predict(feed, list(folds.values()))
        for value in (1.1, 999.9):
            check = predict(f.old.parent.probe(feed, value), list(folds.values()))
            for tag, p in preds.items():
                np.testing.assert_array_equal(p, check[tag])
        f.check(test, {"third_" + k: p for k, p in preds.items()})
        columns = pd.DataFrame(
            {k: preds[tag][:, i] for tag in preds for i, k in enumerate(cols(tag))},
            index=test.index,
        )
        blocks.append(
            pd.concat(
                [test[K + EVENTS + V + ["field_size"] + SIGNALS], columns], axis=1
            )
        )
        print(key, len(train), len(test), flush=True)
    z = pd.concat(blocks, ignore_index=True)
    ref = pd.read_parquet(
        f.OUT / "predictions.parquet", columns=K + EVENTS + V + cols(LOCK)
    )
    np.testing.assert_array_equal(z[K], ref[K])
    diff = float(
        abs(z[cols(LOCK)].to_numpy(float) - ref[cols(LOCK)].to_numpy(float)).max()
    )
    assert diff < 1e-13, diff
    z[cols(LOCK)] = ref[cols(LOCK)]
    print("max lock difference", diff)
    path = OUT / "predictions.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                sha=c.file_sha(path),
                plan=c.file_sha(OUT / "plan.json"),
                odds_invariant=True,
                folds=folds,
                lock_diff=diff,
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
