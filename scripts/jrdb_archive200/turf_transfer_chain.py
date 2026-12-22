"""Matched replay of bilateral turf transfers before the historical correction stack."""

from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .turf_transfer_chain_sources import OUT, KEYS, LABELS, HEADS, t, a, save

PLAN = Path(__file__).with_suffix(".json")
STEPS = ("raw", "v7", "v10", "v13", "v14", "v15", "corrected")
ARMS = ("control", "fixed", "cadence", "refit")


def root_table(early, pins):
    years = (2018, 2019, 2020) if early else (2024, 2025, 2026)
    parts = [pd.read_parquet(OUT / f"{y}.parquet") for y in years]
    root = pd.concat(parts, ignore_index=True)
    if not early:
        fields = t.base._load_source(pins)[0]["training_full.parquet"]
        cards = pd.read_parquet(
            fields,
            columns=[*KEYS, *t.prev.FIELDS],
            filters=[("track_code", "=", 1), ("race_date", ">=", "2024-01-01")],
        )
        root = a.flat._join(root, cards, t.prev.FIELDS)
        before = t.prev.read_inputs(
            {"training_start": "2023-01-01", "stop": "2024-01-01"}, pins
        )
        root = pd.concat([before, root], ignore_index=True)
    root = a.flat._order(root)
    root["training_anchor"] = root.race_date.str[:4] + np.where(
        root.race_date.str[5:7].lt("07"), "-01-01", "-07-01"
    )
    assert (
        not root.duplicated(["horse_id", "race_date"]).any()
        and root.place_training_eligible.all()
    )
    plan = json.loads(t.PLAN.read_text())
    history = t.prev.historical_features(root, "raw", plan)
    x = {e: t.conditions(root, "raw", e, history, plan) for e in t.EVENTS}
    proof = {}
    for stamp, target in root.loc[
        root.race_date.str[:4].gt(root.race_date.min()[:4])
    ].groupby("training_anchor"):
        anchor = pd.Timestamp(stamp)
        cutoff = (anchor - pd.Timedelta(days=8)).date().isoformat()
        first = (anchor - pd.DateOffset(years=1)).date().isoformat()
        train = root.loc[root.race_date.between(first, cutoff)]
        assert train.race_date.max() <= cutoff < stamp <= target.race_date.min()
        weights = {e: t.train_event(train, v, "raw", e, plan) for e, v in x.items()}
        features = {e: v.loc[target.index] for e, v in x.items()}
        proposed = t.transfer(target, "raw", features, weights)[0]
        dirty = target.assign(**t.base.PRICE_AND_LABEL_PROBES)
        test = {
            e: t.conditions(dirty, "raw", e, history.loc[target.index], plan)
            for e in t.EVENTS
        }
        np.testing.assert_array_equal(
            t.transfer(dirty, "raw", test, weights)[0], proposed
        )
        root.loc[target.index, t.archive.columns("raw", "candidate")] = proposed
        proof[stamp] = dict(
            last=train.race_date.max(),
            races=int(train.race_id.nunique()),
            models=weights,
        )
    root = root[root.race_date.str[:4].astype(int).isin(years)].reset_index(drop=True)
    save("transfer-early.json" if early else "transfer-recent.json", proof)
    return root


class Context:
    def __init__(self, early, root, pins):
        clock = a.v10
        folder = a.chronology.turf.ROOT
        release = a._frame(clock.release_path(folder), "release_sha", pins)
        _, meta, registry = clock.verify_release(folder, release)
        path = a.chronology.turf.serving.artifact_root(folder) / "release/form.parquet"
        path = a.flat._checked_file(path, registry["files"][path.name], pins)
        start = "2016-01-01" if early else "2020-07-01"
        raw = pd.read_parquet(
            path, columns=a.v16.HISTORY_COLUMNS, filters=[("race_date", ">=", start)]
        )
        self.facts = a.v16.research._facts(raw)
        self.cache = {}
        turf = pd.read_parquet(
            path, columns=[*KEYS, *clock.research.RAW], filters=[("track_code", "=", 1)]
        )
        self.history = a.matchup._history(
            turf.loc[turf.race_date.ge(start), list(a.matchup.FORM_COLUMNS)]
        )
        native = a.p.forecast.dirt.t.HISTORY
        evidence = a._frame(
            a.v16_base.earlier.DIRECTORY / "report.json", "report_sha", pins
        )
        path = a.flat._checked_file(native, evidence["input_sha"][str(native)], pins)
        fields = list(dict.fromkeys([*clock.research.CARD, *a.v15.CONNECTIONS]))
        data = pd.read_parquet(
            path, columns=[*KEYS, *fields], filters=[("track_code", "=", 1)]
        )
        self.cards = a.flat._join(root[KEYS], data, fields)
        if early:
            facts = clock.research._clock_facts(turf, meta)
            panel = a.p.Panel(
                a._with_predictions(
                    root[[*KEYS, *LABELS]], a._forecast(root, "v7_control")
                )
            )
            self.x10 = clock.research._design(panel, self.cards, facts)[0][
                clock.RECIPE["family"]
            ]
        else:
            self.x10 = np.concatenate(
                [np.load(OUT / f"{y}.npz")["x10"] for y in (2024, 2025, 2026)]
            )
        assert len(root) == len(self.x10)
        self.root = root

    def match(self, panel, indices):
        # Cache only raw pair evidence. The expected matchup and its interaction terms depend on each arm.
        graph = a.matchup
        assert a.previous.RECIPE["family"] == "all_mean"
        values = np.zeros((len(indices), 3))
        cards = self.cards.iloc[indices].reset_index(drop=True)
        pd.testing.assert_frame_equal(panel.rows[KEYS], cards[KEYS], check_dtype=False)
        for start, n, day in zip(panel.starts, panel.sizes, panel.days, strict=True):
            k = slice(start, start + n)
            key = indices[start]
            if key not in self.cache:
                group = cards.iloc[k]
                epoch = int(np.datetime64(day, "D").astype(int))
                first, second = graph._edges(
                    self.history, group, epoch, group.distance.iat[0]
                )
                self.cache[key] = graph._mix(
                    graph._evidence(*first, bridge=False),
                    graph._evidence(*second, bridge=True),
                )
            w, observed = self.cache[key]
            parent = np.log(np.maximum(panel.p[k, 0], 1e-14))
            pair = np.tanh((parent[:, None] - parent[None, :]) / 2)
            term = (w * (observed - pair)).sum(axis=1) / (w.sum(axis=1) + graph.RIDGE)
            strength = np.sqrt(np.clip(panel.p[k, 0] * n, 0, 6)) - 1
            shape = np.clip(n * (panel.p[k, 2] - panel.p[k, 0]), 0, 5) - 2
            block = np.column_stack((term, term * strength, term * shape))
            values[k] = block - block.mean(axis=0)
        return values


def panelize(rows, p):
    panel = a.p.Panel(
        a._with_predictions(rows[[*KEYS, *LABELS]].reset_index(drop=True), p)
    )
    np.testing.assert_array_equal(panel.p, p)
    return panel


def fit_front(ctx, idx, stage7, prior10=None):
    panel = panelize(ctx.root.iloc[idx], stage7)
    x = ctx.x10[idx]
    clock = a.matchup.residual._fit(panel, x, a.v10.RECIPE["penalty"])
    prior = (
        a.chronology.turf.replay._incumbent(panel, x, clock)
        if prior10 is None
        else panelize(ctx.root.iloc[idx], prior10)
    )
    matchup = a.matchup.residual._fit(
        prior, ctx.match(prior, idx), a.previous.RECIPE["penalty"]
    )
    return dict(v10_fit=clock, v13_fit=matchup)


def apply_front(ctx, idx, shift, weights):
    rows = ctx.root.iloc[idx]
    raw = a._forecast(rows, "raw_candidate" if shift else "raw_control")
    v7 = a._forecast(rows, "v7_control") + 0.6 * (
        raw - a._forecast(rows, "raw_control")
    )
    panel = panelize(rows, v7)
    after = a.chronology.turf.replay._incumbent(panel, ctx.x10[idx], weights["v10_fit"])
    x13 = ctx.match(after, idx)
    v13 = a.previous.earlier._predict(after, {"all_mean": x13}, weights["v13_fit"])
    stage14, held, _ = a._v14_with_cards(panel.rows, ctx.cards.iloc[idx], after.p, v13)
    assert not held
    return dict(raw=raw, v7=v7, v10=after.p, v13=v13, v14=a._forecast(stage14)), stage14


def fit_back(ctx, stage14, stage15):
    # Inputs are already cut by date. The wrapper's extra calendar filter must retain the July history.
    last = str(stage14.race_date.max())
    coef, ledger = a._fit_v15(stage14, str(int(last[:4]) + 1))
    panel = a.p.Panel(stage15)
    paired = a.v16.research._attach(panel, ctx.cards, "turf")
    data = a.v16.research._features(panel, paired, ctx.facts)[
        a.v16.RECIPE["half_life"]
    ][a.v16.RECIPE["family"]]
    fitted = a.v16.research.scoring._fit(
        panel, data, "runner_calibrated", a.v16.RECIPE["penalty"]
    )
    assert ledger.race_date.max() == last == stage15.race_date.max()
    return dict(v15_ledger=ledger, v15_fit=coef, v16_fit=fitted)


def apply_back(ctx, idx, values, stage14, weights):
    stage15, held, _ = a._v15_apply(stage14, weights["v15_ledger"], weights["v15_fit"])
    assert not held
    sizes = a.flat.refinement.odds.sizes_from_ids(stage15.race_id.to_numpy())
    card = ctx.cards.iloc[idx].reset_index(drop=True)
    end = stage15.race_date.max()
    forecast, held, _ = a.v16.apply(
        card,
        sizes,
        a._forecast(stage15),
        ctx.facts[ctx.facts.race_date.le(end)],
        weights["v16_fit"],
    )
    assert not held
    values.update(v15=a._forecast(stage15), corrected=forecast)
    return stage15


def verify_odds_invariance(ctx, idx, results, coefficients):
    probes = {k: v for k, v in t.base.PRICE_AND_LABEL_PROBES.items() if "odds" in k}
    assert {
        "jra_win_odds",
        "jra_place_odds_low",
        "jra_place_odds_high",
    } <= probes.keys()
    probe = copy(ctx)
    probe.root = ctx.root.assign(**probes)
    probe.cards = ctx.cards.assign(**probes)
    probe.cache = {}
    for arm, expected in results.items():
        weights = coefficients[arm]
        values, stage14 = apply_front(probe, idx, arm in ("fixed", "refit"), weights)
        apply_back(probe, idx, values, stage14, weights)
        for step in STEPS:
            np.testing.assert_array_equal(values[step], expected[step])
    return dict(columns=list(probes), rows=len(idx), arms=list(results), max_gap=0.0)


def trace(ctx, early):
    root = ctx.root
    warm = "2019" if early else "2024"
    mask = root.race_date.str.startswith(warm)
    idx = np.flatnonzero(mask)
    if early:
        before = np.flatnonzero(root.race_date.str.startswith("2018"))
        first = fit_front(ctx, before, a._forecast(root.iloc[before], "v7_control"))
    else:
        first = dict(np.load(OUT / "2024.npz"))
    prior = {}
    for shift in (False, True):
        values, stage14 = apply_front(ctx, idx, shift, first)
        stage15 = stage14
        if not early:
            first["v15_ledger"] = pd.read_parquet(OUT / "2024-ledger.parquet")
            stage15 = apply_back(ctx, idx, values, stage14, first)
            if not shift:
                a._assert_vectors(
                    values["corrected"], a._forecast(root.iloc[idx], "witness")
                )
        prior[shift] = [idx, values["v7"], values["v10"], stage14, stage15]
    if early:
        fixed = fit_front(ctx, idx, prior[False][1])
        fixed.update(fit_back(ctx, *prior[False][3:]))
    outputs, proof = [], {}
    for stamp, block in root.loc[root.race_date.str[:4].gt(warm)].groupby(
        "training_anchor"
    ):
        print(stamp, "replaying", flush=True)
        idx = block.index.to_numpy()
        start = pd.Timestamp(stamp)
        cutoff = (start - pd.Timedelta(days=8)).date().isoformat()
        first_day = (start - pd.DateOffset(years=1)).date().isoformat()
        if not early:
            fixed = dict(np.load(OUT / f"{stamp[:4]}.npz"))
            fixed["v15_ledger"] = pd.read_parquet(OUT / f"{stamp[:4]}-ledger.parquet")
        assert fixed["v15_ledger"].race_date.max() < block.race_date.min()
        results = {}
        coefficients = dict(control=fixed, fixed=fixed)
        for arm, shift in [("control", False), ("fixed", True)]:
            values, s14 = apply_front(ctx, idx, shift, fixed)
            apply_back(ctx, idx, values, s14, fixed)
            results[arm] = values
        report = {}
        if stamp.startswith("2025"):
            report["matched_incumbent_max_gap"] = a._assert_vectors(
                results["control"]["corrected"], a._forecast(block, "witness")
            )
        for arm, shift in [("cadence", False), ("refit", True)]:
            old, v7, v10, p14, p15 = prior[shift]
            days = root.iloc[old].race_date.to_numpy()
            assert np.array_equal(days, p14.race_date.to_numpy()) and np.array_equal(
                days, p15.race_date.to_numpy()
            )
            valid = days <= cutoff
            last_year = valid & (days >= first_day)
            assert days[valid].max() <= cutoff < stamp <= block.race_date.min()
            new = fit_front(ctx, old[last_year], v7[last_year], v10[last_year])
            new.update(
                fit_back(
                    ctx,
                    p14[valid].reset_index(drop=True),
                    p15[valid].reset_index(drop=True),
                )
            )
            values, s14 = apply_front(ctx, idx, shift, new)
            s15 = apply_back(ctx, idx, values, s14, new)
            results[arm] = values
            coefficients[arm] = new
            report[arm] = dict(
                first=days[last_year].min(),
                last=days[valid].max(),
                front_rows=int(last_year.sum()),
                back_rows=int(valid.sum()),
                fits={k: v.tolist() for k, v in new.items() if k.endswith("_fit")},
            )
            prior[shift] = [
                np.r_[old, idx],
                np.vstack([v7, values["v7"]]),
                np.vstack([v10, values["v10"]]),
                pd.concat([p14, s14], ignore_index=True),
                pd.concat([p15, s15], ignore_index=True),
            ]
        report["odds_probe"] = verify_odds_invariance(ctx, idx, results, coefficients)
        for k in ("raw", "v7"):
            np.testing.assert_array_equal(results["refit"][k], results["fixed"][k])
            np.testing.assert_array_equal(results["cadence"][k], results["control"][k])
        starts = np.r_[
            0, block.groupby(t.RACE, sort=False).size().to_numpy().cumsum()[:-1]
        ]
        columns = {}
        for arm, stages in results.items():
            for stage, p in stages.items():
                assert (
                    np.isfinite(p).all()
                    and np.all((p >= 0) & (p <= 1))
                    and np.all(np.diff(p, axis=1) >= -1e-12)
                )
                assert (
                    np.max(abs(np.add.reduceat(p, starts, axis=0) - [1, 2, 3])) < 1e-9
                )
                columns.update(
                    {f"{stage}_{arm}_{name}": p[:, i] for i, name in enumerate(HEADS)}
                )
        outputs.append(block[[*KEYS, *LABELS, "training_anchor"]].assign(**columns))
        proof[stamp] = report
        print(stamp, "done", flush=True)
    return pd.concat(outputs, ignore_index=True), proof


@threadpool_limits.wrap(limits=1)
def run():
    pins = {}
    for p in [
        *Path(__file__).parent.glob("turf_transfer_chain*.py"),
        PLAN,
        t.PLAN,
        Path(t.__file__),
        Path(a.__file__),
        *OUT.glob("20*.*"),
        OUT / "early.json",
        OUT / "annual.json",
    ]:
        pins[str(p.resolve())] = a.c.file_sha(p.resolve())
    (OUT / "protocol.json").write_bytes(PLAN.read_bytes())
    for early, label in ((True, "separate"), (False, "production_recipe")):
        root = root_table(early, pins)
        print(label, len(root), flush=True)
        context = Context(early, root, pins)
        outputs, proof = trace(context, early)
        dest = OUT / f"{label}.parquet"
        outputs.to_parquet(dest, index=False)
        save(label + ".json", dict(sha=a.c.file_sha(dest), folds=proof, pins=pins))


if __name__ == "__main__":
    run()
