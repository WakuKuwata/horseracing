"""Separate conditional clock models for first, top two, and paid place."""

from datetime import timedelta
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import hurdle_clock_inputs as inp

n, c, t, OUT, hi = inp.n, inp.c, inp.t, inp.OUT, inp.hi
prev = inp.prior.prev


class Head(hi.Head):
    """Same implicit field intercept as Head, using Newton with bisection fallback."""

    def predict(self, adjustment):
        if self.objective == "winner":
            return super().predict(adjustment)
        scores = self.offset + adjustment
        shift = np.zeros(len(self.first))
        for _ in range(10):
            p = expit(scores + shift[self.group])
            error = self.total(p) - self.count
            if abs(error).max() < 1e-12:
                return p
            shift -= np.clip(error / np.maximum(self.total(p * (1 - p)), 1e-10), -2, 2)
        return super().predict(adjustment)


def structure(frame, pop):
    sizes = frame.groupby("race_id", sort=False).size().to_numpy()
    first = sizes.cumsum() - sizes
    active = prev.eligible(frame, pop).to_numpy()
    use = np.logical_or.reduceat(active, first)
    assert (sizes >= 5).all()
    np.testing.assert_array_equal(
        frame.race_id, np.repeat(frame.race_id.to_numpy()[first], sizes)
    )
    return sizes, active, use


def design(frame, active, fit):
    x = np.zeros((len(frame), len(fit["features"])))
    x[active] = n.matrix(frame.loc[active], fit)[:, 1:]
    return x


def train(frame, pop):
    sizes, active, use = structure(frame, pop)
    target = frame.loc[active]
    result = {}
    for name, columns in {**inp.DESIGNS, "binary": inp.BASE}.items():
        heads = []
        for j, label in enumerate(n.EVENTS):
            fields = use & ((sizes >= 8) if j == 2 else True)
            mask = np.repeat(fields, sizes)
            sample = frame.loc[active & mask, columns]
            fit = dict(
                features=columns,
                rows=len(sample),
                races=int(fields.sum()),
                center=sample.mean().fillna(0).tolist(),
                scale=sample.std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
            )
            x = design(frame, active, fit)[mask]
            offset = frame.loc[mask, n.H[j]].to_numpy(float)
            y = frame.loc[mask, label].to_numpy(float)
            objective = (
                "binary" if name == "binary" else ("winner" if j == 0 else "brier")
            )
            head = Head(offset, sizes[fields], j + 1, objective)
            beta = head.fit(x, y, n.L2)
            if j > 0 or name == "binary":
                check = hi.Head(offset, sizes[fields], j + 1, objective)
                np.testing.assert_allclose(
                    head.predict(x @ beta), check.predict(x @ beta), atol=1e-11, rtol=0
                )
            heads.append(dict(**fit, beta=beta.tolist(), objective=objective))
        result[name] = heads
    result["shared"] = t.fit_two(target, inp.BASE)
    result["full_shared"] = t.fit_two(target, inp.DESIGNS["full"])
    return result


def ordered(base, trial, sizes):
    # A common fraction per race preserves each field total and any frozen head.
    start = sizes.cumsum() - sizes
    gap = np.diff(base, axis=1)
    new = np.diff(trial, axis=1)
    bad = new < 0
    factor = np.ones_like(gap)
    factor[bad] = (1 - 1e-9) * gap[bad] / (gap[bad] - new[bad])
    ratio = np.minimum.reduceat(factor.min(1), start)
    answer = base + (trial - base) * np.repeat(ratio, sizes)[:, None]
    assert (np.diff(answer, axis=1) >= -1e-13).all()
    assert answer.min() > 0 and answer.max() <= 1
    np.testing.assert_allclose(
        np.add.reduceat(answer, start, axis=0),
        np.add.reduceat(base, start, axis=0),
        rtol=0,
        atol=1e-6,
    )
    return answer, int((ratio < 1).sum())


def predict(feed, pop, models):
    assert not set(feed) & set(n.EVENTS + ["top3", "finish_order"])
    sizes, active, use = structure(feed, pop)
    small = np.repeat(sizes < 8, sizes)
    raw = feed[n.H].to_numpy(float)
    base = raw.copy()
    base[small, 2] = base[small, 1]
    trials = {}
    for name, heads in models.items():
        if name in ("shared", "full_shared"):
            delta = design(feed, active, heads) @ np.asarray(heads["beta"])
            a = n.balance(raw, delta, feed.race_id)
        else:
            a = base.copy()
            for j, fit in enumerate(heads):
                fields = use & ((sizes >= 8) if j == 2 else True)
                mask = np.repeat(fields, sizes)
                head = Head(raw[mask, j], sizes[fields], j + 1, fit["objective"])
                a[mask, j] = head.predict(design(feed, active, fit)[mask] @ fit["beta"])
        a[small, 2] = a[small, 1]
        trials[name] = a
    trials["win_only"] = np.column_stack([trials["independent"][:, 0], base[:, 1:]])
    trials["retention_only"] = np.column_stack(
        [base[:, 0], trials["independent"][:, 1:]]
    )
    answers = {}
    for name, trial in trials.items():
        a, count = ordered(base, trial, sizes)
        off = np.repeat(~use, sizes)
        np.testing.assert_array_equal(a[off], base[off])
        np.testing.assert_array_equal(a[small, 2], a[small, 1])
        answers[name] = (a, count)
    np.testing.assert_array_equal(answers["win_only"][0][:, 1:], base[:, 1:])
    np.testing.assert_array_equal(answers["retention_only"][0][:, 0], base[:, 0])
    return answers


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["code"] == c.file_sha(inp.__file__) and proof[
        "plan"
    ] == inp.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "panel.parquet")
    panel = pd.read_parquet(OUT / "panel.parquet")
    stamps = panel.race_date.map(t.h.study.prior._anchor)
    cols = ["race_id", "jump_starts", "idm", *n.H, *inp.DESIGNS["full"]]
    assert not any("odds" in k for k in cols)
    parts, folds = {}, {}
    for day in t.hv.DATES:
        if day.year < 2018:
            continue
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        learn = panel.loc[panel.race_date.between(start, cutoff)].reset_index(drop=True)
        test = panel.loc[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        fold = folds[str(day)] = dict(
            first=start, last=learn.race_date.max(), cutoff=cutoff
        )
        frame = test[n.K + n.EVENTS].copy()
        frame[["base_" + k for k in n.EVENTS]] = t.hv.paid(
            test, test[n.H].to_numpy(float)
        )
        for pop in inp.PLAN["populations"]:
            assert (
                learn.loc[prev.eligible(learn, pop)]
                .race_date.map(t.h.study.prior._anchor)
                .nunique()
                == 6
            )
            models = train(learn, pop)
            fold[pop] = dict(models=models, constrained={})
            feed = test[cols]
            probe = predict(feed.assign(**t.h.PROBE), pop, models)
            for name, (a, count) in predict(feed, pop, models).items():
                np.testing.assert_array_equal(a, probe[name][0])
                fold[pop]["constrained"][name] = count
                block = frame.copy()
                block[["new_" + k for k in n.EVENTS]] = a
                parts.setdefault(pop + "_" + name, []).append(block)
        print(day, flush=True)
    assert len(folds) == 18 and len(parts) == len(inp.ARMS) * 2
    old = c.sealed(c.read(inp.prior.OUT / "report.json"), "report_sha")
    files = {}
    for name, blocks in parts.items():
        frame = pd.concat(blocks, ignore_index=True)
        pop, method = name.split("_", 1)
        key = pop + "_speed"
        path = inp.prior.OUT / (key + ".parquet")
        assert c.file_sha(path) == old["files"][key]
        columns = (
            list(frame)
            if method == "shared"
            else n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
        )
        pd.testing.assert_frame_equal(
            frame[columns], pd.read_parquet(path)[columns], rtol=0, atol=1e-12
        )
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                inputs=c.file_sha(OUT / "inputs.json"),
                features=cols,
                folds=folds,
                files=files,
                code=c.file_sha(__file__),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
