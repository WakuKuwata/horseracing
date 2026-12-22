"""Estimate conditional winning chances among finishers using pre-race dirt histories."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import age_replay as ar

d, c, v = ar.d, ar.c, ar.v
ROOT = ar.cr.ROOT.with_name("rolling-extension-v1")
PLAN = Path(__file__).with_name("extension.json")
OUT = ROOT / "conversion"
K = d.keys
H = d.heads
RULES = {"pair": (2, False), "mature": (2, True), "podium": (3, False)}
L2 = 0.02


def source():
    path = d.out / "stock.parquet"
    cards = d.out / "cards.parquet"
    receipt = c.read(d.out / "source.json")["sha"]
    assert all(c.file_sha(p) == receipt[p.stem] for p in (path, cards))
    rows = pd.read_parquet(path, columns=K + d.labels)
    query = pd.read_parquet(cards, columns=K + ["age"])
    witness = d.witness("raw")
    parts = [witness.loc[witness.race_date.lt("2023") | witness.race_date.ge("2026")]]
    for year in (2023, 2024, 2025):
        for m in ("01", "07"):
            file = d.out / f"{year}-{m}-01-v24.parquet"
            proof = c.read(file.with_suffix(".json"))
            assert (
                proof["sha"] == c.file_sha(file)
                and proof["odds_probe"]
                and proof["latest"] < proof["forecast"]
            )
            d.pins[str(file)] = proof["sha"]
            cols = d.cols(d.a.CANDIDATE)
            parts.append(
                pd.read_parquet(file, columns=K + d.labels + cols).rename(
                    columns=dict(zip(cols, H, strict=True))
                )
            )
    pred = d.flat._order(pd.concat(parts, ignore_index=True))
    pd.testing.assert_frame_equal(
        rows, pred[K + d.labels], check_exact=True, check_dtype=False
    )
    frame = pred.merge(query, on=K, validate="one_to_one")
    assert len(frame) == len(rows) and frame.age.notna().all()
    path = d.f.fitting.OUT / "training_full.parquet"
    digest = c.read(d.out / "projection.json")["inputs"][str(path)]
    assert c.file_sha(path) == digest
    d.pins[str(path)] = digest
    history = pd.read_parquet(
        path, columns=["race_date", "horse_id", "finish_order", "track_code"]
    )
    history = history.loc[history.track_code.eq(2) & history.finish_order.ge(1)]
    return frame, history


def features(q, hist):
    past = hist.sort_values(["horse_id", "race_date"]).reset_index(drop=True)
    names = pd.Index(past.horse_id.unique())

    def serial(z):
        return names.get_indexer(z.horse_id) * 100000 + pd.to_datetime(
            z.race_date
        ).to_numpy("datetime64[D]").astype(np.int64)

    k = serial(past)
    assert (np.diff(k) > 0).all()
    today = serial(q)
    i = np.searchsorted(k, today - 7, side="right")[:, None] - np.arange(1, 11)
    valid = (i >= 0) & (
        names.get_indexer(past.horse_id)[i] == names.get_indexer(q.horse_id)[:, None]
    )
    gap = today[:, None] - k[i]
    assert np.all(gap[valid] >= 7)
    rank = past.finish_order.to_numpy(float)[i]
    wins = valid & (rank == 1)
    score = {}
    for name, weight in [
        ("all", valid.astype(float)),
        ("recent", np.exp2(-np.where(valid, gap, 0) / 150) * valid),
    ]:
        w = (weight * wins).sum(1)
        for depth in (2, 3):
            support = (weight * (rank <= depth)).sum(1)
            # Four pseudo starts at a neutral conversion probability.
            rate = (w + 4 / depth) / (support + 4) - 1 / depth
            score[f"{name}_win_given_{depth}"] = rate
            score[f"{name}_top{depth}_support"] = np.log1p(support)
    score["starts"] = np.log1p(valid.sum(1))
    score["last_second"] = ((rank[:, 0] == 2) & valid[:, 0]).astype(float)
    score["last_first"] = wins[:, 0].astype(float)
    score["near_misses"] = ((rank[:, :3] == 2) & valid[:, :3]).sum(1)
    score["dry_spell"] = np.where(wins.any(1), wins.argmax(1), valid.sum(1))
    score["age4"] = q.age.ge(4).to_numpy(float)
    for depth in (2, 3):
        score[f"older_win_given_{depth}"] = (
            score["age4"] * score[f"all_win_given_{depth}"]
        )
    x = pd.DataFrame(score)
    assert np.isfinite(x.to_numpy()).all()
    return x


def train(q, x, depth, older):
    mask = q[f"top{depth}"].to_numpy(bool, copy=True)
    if older:
        mask &= q.age.ge(4).to_numpy()
    z = x[mask]
    y = q.win.to_numpy(float)[mask]
    loc = z.mean(0)
    scale = np.maximum(z.std(0), 0.05)
    z = (z - loc) / scale
    p = q[H].to_numpy(float)[mask]
    offset = logit(p[:, 0] / p[:, depth - 1])

    def loss(b):
        eta = offset + z @ b
        return np.mean(np.logaddexp(0, eta) - y * eta) + L2 * (b @ b) / 2, z.T @ (
            expit(eta) - y
        ) / len(y) + L2 * b

    model = minimize(
        loss,
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-9, ftol=1e-14),
    )
    assert model.success and np.max(np.abs(model.jac)) < 1e-6
    return dict(
        mean=loc.tolist(),
        scale=scale.tolist(),
        coef=model.x.tolist(),
        eligible=len(y),
        winners=int(y.sum()),
        l2=L2,
    )


def predict(q, x, depth, older, fit):
    p = np.ascontiguousarray(q[H].to_numpy(float))
    x = np.ascontiguousarray(x)
    size = q.groupby("race_id", sort=False).size().to_numpy()
    starts = np.r_[0, size.cumsum()[:-1]]
    np.testing.assert_array_equal(
        np.repeat(q.race_id.to_numpy()[starts], size), q.race_id
    )
    active = q.age.ge(4).to_numpy() if older else np.ones(len(q), bool)
    # Keep the reduction order identical on sliced and freshly projected cards.
    score = (((x - fit["mean"]) / fit["scale"]) * fit["coef"]).sum(axis=1)

    def allocate(amount, offset, mass):
        target = np.add.reduceat(amount * active, starts)
        lo, hi = np.full(len(size), -40.0), np.full(len(size), 40.0)
        for _ in range(53):
            mid = (lo + hi) / 2
            cand = mass * expit(offset + np.repeat(mid, size))
            small = np.add.reduceat(cand * active, starts) < target
            lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
        return np.where(active, cand, amount)

    out = p.copy()
    mass = p[:, depth - 1]
    out[:, 0] = allocate(p[:, 0], logit(p[:, 0] / mass) + score, mass)
    if depth == 3:
        # Preserve the second-versus-third odds up to a common field offset.
        second = allocate(
            p[:, 1] - p[:, 0],
            logit((p[:, 1] - p[:, 0]) / (mass - p[:, 0])),
            mass - out[:, 0],
        )
        out[:, 1] = out[:, 0] + second
    assert (
        np.isfinite(out).all()
        and (np.diff(out, axis=1) >= 0).all()
        and np.all((out >= 0) & (out <= 1))
    )
    np.testing.assert_allclose(
        np.add.reduceat(out, starts, axis=0),
        np.add.reduceat(p, starts, axis=0),
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_array_equal(out[~active], p[~active])
    return out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    frame, hist = source()
    design = features(frame, hist)
    x = design.to_numpy(float)
    report = dict(
        code=c.file_sha(__file__),
        plan=c.file_sha(PLAN),
        features=list(design),
        folds={},
        files={},
    )
    for anchor in pd.date_range("2024-01-01", "2026-07-01", freq="2QS-JAN"):
        stamp = str(anchor.date())
        start = str((anchor - pd.DateOffset(years=3)).date())
        end = str(anchor.date() - dt.timedelta(days=8))
        trainmask = frame.race_date.between(start, end).to_numpy()
        testmask = frame.race_date.between(
            stamp, str((anchor + pd.DateOffset(months=6)).date()), inclusive="left"
        ).to_numpy()
        learn = frame.loc[trainmask]
        test = frame.loc[testmask, K + H + ["age"]].reset_index(drop=True)
        assert (
            learn.race_date.max() <= end < test.race_date.min()
            and learn.race_date.str[:7].nunique() == 36
        )
        record = report["folds"][stamp] = dict(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            train=learn.race_id.nunique(),
            test=test.race_id.nunique(),
            models={},
        )
        probe = test.assign(**d.f.parent.ODDS_PROBES)
        xp = features(probe, hist).to_numpy(float)
        np.testing.assert_array_equal(x[testmask], xp)
        for day in (test.race_date.min(), test.race_date.max()):
            mask = test.race_date.eq(day).to_numpy()
            cutoff = str(dt.date.fromisoformat(day) - dt.timedelta(days=7))
            np.testing.assert_array_equal(
                xp[mask],
                features(test.loc[mask], hist[hist.race_date.le(cutoff)]).to_numpy(
                    float
                ),
            )
        values = test[K + H].copy()
        for name, (depth, older) in RULES.items():
            fit = train(learn, x[trainmask], depth, older)
            record["models"][name] = fit
            result = predict(test, x[testmask], depth, older, fit)
            np.testing.assert_array_equal(result, predict(probe, xp, depth, older, fit))
            zero = {**fit, "coef": np.zeros(len(fit["coef"]))}
            np.testing.assert_allclose(
                predict(test, xp, depth, older, zero), test[H], atol=1e-12, rtol=0
            )
            values[d.cols(name)] = result
        path = OUT / (stamp + ".parquet")
        values.to_parquet(path, index=False)
        report["files"][stamp] = c.file_sha(path)
        print(stamp, record["train"], record["test"], flush=True)
    report.update(inputs=d.pins, odds_invariant=True)
    c.write(OUT / "report.json", c.seal(report, "report_sha"))


if __name__ == "__main__":
    run()
