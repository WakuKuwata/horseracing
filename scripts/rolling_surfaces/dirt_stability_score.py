"""Score the same frozen v32 cohorts for all five follow-up families."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_stability as fit, dirt_second_score as old

OUT, c, K, cols, EVENTS, LOCK = fit.OUT, fit.c, fit.K, fit.cols, fit.EVENTS, fit.LOCK
DOC = c.ROOT / "docs/research/dirt-stability.csv"
DEC = DOC.with_name("dirt-stability-decisions.csv")
REFS = ["v32", LOCK]


def load(sources):
    receipt = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert receipt["sha"] == c.file_sha(OUT / "predictions.parquet")
    assert (
        receipt["plan"] == c.file_sha(OUT / "plan.json") and receipt["odds_invariant"]
    )
    assert c.read(OUT / "plan.json")["plan"] == fit.PLAN
    z = pd.read_parquet(OUT / "predictions.parquet")
    source_hash = {}
    for src in sources:
        path = OUT.parent / ("rolling-dirt-" + src + "-v1") / "predictions.parquet"
        external = c.sealed(c.read(path.parent / "fits.json"), "fit_sha")
        source_hash[src] = c.file_sha(path)
        assert external["sha"] == source_hash[src] and external["odds_invariant"]
        q = pd.read_parquet(path)
        arms = [
            a[:-4]
            for a in q
            if a.endswith("_win") and a[:-4] not in REFS and set(cols(a[:-4])) <= set(q)
        ]
        assert arms and len(q) == len(z)
        merged = z[K + EVENTS + fit.V + cols(LOCK) + ["field_size"]].merge(
            q[K + sum(map(cols, arms), [])], on=K, validate="one_to_one"
        )
        assert merged[K].equals(z[K])
        merged.to_parquet(OUT / (src + ".parquet"), index=False)
        z = z.join(merged[sum(map(cols, arms), [])])
    assert (
        z.race_date.is_monotonic_increasing
        and len(z) == 62636
        and not z.duplicated(K).any()
    )
    tags = [k[:-4] for k in z if k.endswith("_win") and k != "v32_win"]
    ix = np.flatnonzero(~z.race_id.duplicated())
    sums = np.add.reduceat(z[EVENTS].to_numpy(float), ix, axis=0)
    small = z.field_size.lt(8)
    for tag in tags:
        p = z[cols(tag)].to_numpy(float)
        assert p.min() > 0 and p.max() < 1 and np.diff(p, axis=1).min() >= -1e-12, tag
        np.testing.assert_allclose(
            np.add.reduceat(p, ix, axis=0), sums, atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(p[small], z.loc[small, fit.V], atol=1e-12, rtol=0)
    prior, sha = old.inputs()
    pd.testing.assert_frame_equal(
        prior[K + EVENTS + fit.V + cols(LOCK)],
        z[K + EVENTS + fit.V + cols(LOCK)],
        check_exact=True,
    )
    z["group"] = prior.group
    return z, tags, sha, source_hash


def compare(z, tags):
    dates = z.race_date.drop_duplicates()
    values = {k: z[cols(k)].to_numpy(float) for k in ["v32"] + tags}
    day = {k: old.daily(z, p) for k, p in values.items()}
    for key, mask in [*old.common.periods(dates), ("late", dates.ge("2025-07-01"))]:
        sel = z.race_date.isin(dates[mask]).to_numpy()
        q = z.loc[sel, K + ["group"]]
        n = int(mask.sum())
        counts = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=old.common.DRAWS
                ),
            ]
        )
        scores = {k: old.metrics(counts @ a[mask.to_numpy()]) for k, a in day.items()}
        info = dict(
            period=key,
            cohort="v32",
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            higher=q.group.eq(1).sum(),
            lower=q.group.eq(-1).sum(),
        )
        for tag in tags:
            for ref in REFS:
                if tag == ref:
                    continue
                diff = scores[tag] - scores[ref]
                assert np.isfinite(diff).all()
                lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                move = np.abs(values[tag][sel] - values[ref][sel])
                changed = (move > 1e-13).any(1)
                rec = dict(
                    **info,
                    arm=tag,
                    reference=ref,
                    changed_rows=changed.sum(),
                    changed_races=q[changed].race_id.nunique(),
                    max_win_change=move[:, 0].max(),
                )
                for k, vals in zip(
                    old.METRICS,
                    zip(scores[ref][0], scores[tag][0], diff[0], lo, hi, strict=True),
                    strict=True,
                ):
                    for label, v in zip(
                        ("base", "new", "delta", "lo", "hi"), vals, strict=True
                    ):
                        rec[k + "_" + label] = v
                yield rec


def decision(df):
    for tag, x in df[df.period.isin(old.REQUIRED)].groupby("arm", sort=False):
        q = x[x.reference.eq("v32")].set_index("period")
        assert set(q.index) == set(old.REQUIRED)
        win = q.win_nll_delta
        ok = (
            (q.max_win_change.eq(0) | win.lt(0))
            & q.top2_brier_delta.lt(0)
            & q.place_brier_delta.lt(0)
            & q.market_pp_delta.lt(0)
        )
        lock = x[x.reference.eq(LOCK)].set_index("period") if tag != LOCK else None
        baseline_ok = (
            tag != LOCK
            and (
                lock.loc["all", [m + "_delta" for m in old.METRICS[:4]]].astype(float)
                <= 0
            ).all()
        )
        late = q.loc["late", "exact2_market_pp_delta"]
        record = dict(
            arm=tag,
            passed=int(ok.sum()),
            failed=",".join(q.index[~ok]),
            strict_three=(
                win.lt(0) & q.top2_brier_delta.lt(0) & q.place_brier_delta.lt(0)
            ).all(),
            overall_vs_lock=baseline_ok,
            eligible=ok.all() and late < 0 and baseline_ok,
        )
        for ref, t in [("v32", q), ("lock", lock)]:
            if t is None:
                continue
            for period in ["all", "late"]:
                for m in old.METRICS:
                    record[f"{ref}_{period}_{m}"] = t.loc[period, m + "_delta"]
        yield record


def main(sources):
    z, tags, prices, sha = load(sources)
    df = pd.DataFrame(compare(z, tags))
    table = pd.DataFrame(decision(df))
    assert len(df) == 13 * (len(tags) * 2 - 1)
    df.to_csv(DOC, index=False)
    table.to_csv(DEC, index=False)
    print(
        table[
            [
                "arm",
                "passed",
                "overall_vs_lock",
                "eligible",
                "v32_all_win_nll",
                "v32_all_top2_brier",
                "v32_all_place_brier",
                "v32_all_market_pp",
                "v32_late_exact2_market_pp",
            ]
        ].to_string(index=False)
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                fits=c.file_sha(OUT / "fits.json"),
                code=c.file_sha(Path(__file__)),
                inputs=sha,
                prices=prices,
                rows=len(df),
                scores=c.file_sha(DOC),
                table=c.file_sha(DEC),
                eligible=table.arm[table.eligible].tolist(),
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="*", default=["windows", "direct"])
    main(parser.parse_args().sources)
