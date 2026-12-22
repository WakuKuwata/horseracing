"""Relearn the four dirt corrections on rolling upstream out-of-period predictions."""

import pickle
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
from .dirt_inputs import (
    a,
    f,
    keys,
    labels,
    heads,
    c,
    flat,
    out,
    pd,
    stock,
    g,
    pins,
    read,
    table,
)

STAGES = ["v7", "v8", "v9", "v12"]


def cols(stage):
    return [f"{stage}_{h}" for h in heads]


def load():
    doc = c.read(out / "source.json")
    for name, sha in doc["sha"].items():
        path = out / ("history.pkl" if name == "history" else name + ".parquet")
        assert c.file_sha(path) == sha
    cards, old, base = [
        pd.read_parquet(out / (name + ".parquet"))
        for name in ["cards", "legacy", "stock"]
    ]
    with (out / "history.pkl").open("rb") as fh:
        opponent, formal = pickle.load(fh)
    return cards, old, base, opponent, formal


def witness(name):
    blocks = []
    for root, arm in [
        (a.OUT, a.CANDIDATE),
        (a.latest_check.OUT, a.latest_check.CANDIDATE),
        (a.gate.OUT, a.latest_check.CANDIDATE),
    ]:
        part = table(root, name + ".parquet")
        blocks.append(
            part[[*keys, *labels, *cols(arm)]].rename(
                columns=dict(zip(cols(arm), heads))
            )
        )
    return flat._order(pd.concat(blocks, ignore_index=True))


def dated(year, base, raw, truth, stats):
    current = base.loc[base.race_date.str.startswith(str(year))].reset_index(drop=True)
    original = raw.loc[raw.race_date.str.startswith(str(year))]
    if year in (2023, 2024, 2025):
        batches = []
        for month in ("01", "07"):
            path = out / f"{year}-{month}-01-v24.parquet"
            batch = c.read(path.with_suffix(".json"))
            assert (
                batch["odds_probe"]
                and batch["sha"] == c.file_sha(path)
                and batch["latest"] < batch["forecast"]
            )
            pins[str(path)] = batch["sha"]
            batches.append(pd.read_parquet(path))
        generated = pd.concat(batches, ignore_index=True).rename(
            columns=dict(zip(cols(a.CANDIDATE), heads))
        )
        if len(original):
            both = original.merge(generated, on=keys, validate="one_to_one")
            assert len(both) == len(original)
            diff = np.abs(
                both[[h + "_x" for h in heads]].to_numpy()
                - both[[h + "_y" for h in heads]].to_numpy()
            )
            stats["raw_witness"] = {
                "races": both.race_id.nunique(),
                "max": float(diff.max()),
            }
            print("2025 overlap", stats["raw_witness"], flush=True)
            assert diff.max() < 1e-12
        original = generated
    pd.testing.assert_frame_equal(
        current[keys + labels],
        original[keys + labels].reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    panel = stock.PriorFitPanel(current, current[cols("stock")].to_numpy(float))
    return g.replace_global(
        panel,
        truth,
        current[cols("old")].to_numpy(float),
        original[heads].to_numpy(float),
    )


def deployed():
    def load_weights(module, key):
        manifest = flat.production._doc(
            module.release_path(c.ROOT), "release_sha", pins
        )
        path = module.release_path(c.ROOT).parent / "coefficients.json"
        return c.read(flat._checked_file(path, manifest["files"][path.name], pins))[key]

    return stock._from_weights(
        dict(
            draw=load_weights(g.dirt.parents.draw, "coefficients"),
            pace=load_weights(g.product.research.pace, "coefficients"),
            opponent=load_weights(g.product, "matrix"),
            incident=load_weights(f.graph.upper.recent, "dirt"),
        )
    )


def fixed(year):
    if year == 2021:
        w = read(f.graph.OUT)["coefficient_fits"]
        return stock._from_weights(
            {
                k: w[v]["parameters"]
                for k, v in zip(
                    ("draw", "pace", "opponent", "incident"), ("v8", "v9", "v12", "v13")
                )
            }
        )
    if year >= 2025:
        return stock.load_coefficients(year, pins=pins)
    p = flat._checked_file(
        g.OUT / "coefficients.json", read(g.OUT)["files"]["coefficients.json"], pins
    )
    return stock._from_weights(c.read(p)[str(year)])


def fit(past, cards, opponent, formal):
    def panel(stage):
        return stock.PriorFitPanel(past, past[cols(stage)].to_numpy(float))

    p7, p8, p9, p12 = map(panel, STAGES)
    card, x8, x9 = g.dirt.parents._project(p7, cards)
    x11 = g._opponent(p9, card, opponent)
    return g.Correction(
        g.pooling.residual._fit(p7, x8, g.dirt.parents.draw_study.PENALTY),
        g.pooling.residual._fit(p8, x9, 0.04),
        g.pooling.residual._fit(p9, x11, g.product.RECIPE["penalty"]),
        g.incident._fixed_fit(p12, formal, g.incident.EXPECTED_RULE),
    )


def revised(panel, weights, cards, opponent, formal):
    pred = g.apply(panel, cards, opponent, formal, weights)
    test = g.apply(
        panel, cards.assign(**f.parent.ODDS_PROBES), opponent, formal, weights
    )
    for stage, prob in pred.items():
        panel.check(prob)
        np.testing.assert_array_equal(prob, test[stage])
    return pred


def record(weights):
    return dict(
        draw=weights.draw.tolist(),
        pace=weights.pace.tolist(),
        opponent=weights.opponent.tolist(),
        incident=next(iter(weights.incident.values())).tolist(),
    )


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", stock._panel)
def run(last=2026):
    cards, old, base, opponent, formal = load()
    raw, reference = witness("raw"), witness("corrected")
    bankcols = [*keys, *labels, *sum([cols(k) for k in STAGES], [])]
    bank = [old[bankcols]]
    forecasts = []
    audit = {"folds": {}, "years": {}, "odds_probe": True, "price_features": False}
    for year in range(2021, last + 1):
        p = dated(year, base, raw, cards, audit)
        before = revised(p, fixed(year), cards, opponent, formal)
        frame = p.rows[keys + labels].copy()
        frame[cols("v7")] = p.p
        frame[cols("base")] = before["v13"]
        if year >= 2025:
            live = revised(p, deployed(), cards, opponent, formal)
            frame[cols("live")] = live["v13"]
            for stage in STAGES[1:]:
                frame[cols("live_" + stage)] = live[stage]
        known = frame.merge(reference[keys + heads], on=keys, validate="one_to_one")
        delta = None
        if len(known):
            delta = float(
                np.max(np.abs(known[cols("base")].to_numpy() - known[heads].to_numpy()))
            )
            print(year, "parity", len(known), delta, flush=True)
            assert delta < 1e-12
        audit["years"][str(year)] = dict(
            rows=len(frame),
            races=frame.race_id.nunique(),
            witness_rows=len(known),
            maximum_delta=delta,
        )
        if year == 2021:
            for stage in STAGES[1:]:
                frame[cols(stage)] = before[stage]
            bank.append(frame[bankcols])
            continue
        for month in [1, 7]:
            stamp = date(year, month, 1)
            first, cutoff = stamp.replace(year=year - 3), stamp - timedelta(days=8)
            until = date(year + 1, 1, 1) if month == 7 else date(year, 7, 1)
            past = pd.concat(bank, ignore_index=True)
            past = past.loc[
                past.race_date.between(str(first), str(cutoff))
            ].reset_index(drop=True)
            assert (
                not past.duplicated(keys).any()
                and past.race_date.str[:7].nunique() == 36
            )
            current = frame.loc[
                frame.race_date.between(str(stamp), str(until), inclusive="left")
            ].reset_index(drop=True)
            assert past.race_date.max() <= str(cutoff) < current.race_date.min()
            w = fit(past, cards, opponent, formal)
            current_panel = stock.PriorFitPanel(
                current, current[cols("v7")].to_numpy(float)
            )
            after = revised(current_panel, w, cards, opponent, formal)
            for stage in STAGES[1:]:
                current[cols(stage)] = after[stage]
            bank.append(current[bankcols])
            current[cols("new")] = after["v13"]
            depth = current.groupby("race_id").place.transform("sum")
            assert depth.isin([2, 3]).all() and current.place_training_eligible.all()
            result = current[[*keys, "win", "top2", "place"]].copy()
            extra = []
            if year >= 2025:
                extra = ["live", *STAGES[1:], *["live_" + k for k in STAGES[1:]]]
            for arm in ("base", "new", *extra):
                result[[arm + "_win", arm + "_top2"]] = current[cols(arm)[:2]]
                result[arm + "_place"] = current[cols(arm)[2]].where(
                    depth.eq(3), result[arm + "_top2"]
                )
            forecasts.append(result)
            audit["folds"][str(stamp)] = dict(
                first=past.race_date.min(),
                last=past.race_date.max(),
                races=past.race_id.nunique(),
                rows=len(past),
                forecast_from=current.race_date.min(),
                forecast_to=current.race_date.max(),
                test_races=current.race_id.nunique(),
                coefficients=record(w),
            )
            print(stamp, len(past), len(current), flush=True)
    if last == 2026:
        combined = pd.concat(forecasts, ignore_index=True)
        for name, mask in [
            ("predictions", combined.race_date.ge("2024")),
            ("supplement", combined.race_date.lt("2024")),
        ]:
            path = out / (name + ".parquet")
            combined.loc[mask].to_parquet(path, index=False)
            audit[name] = c.file_sha(path)
        c.write(
            out / "replay.json",
            dict(
                **audit,
                inputs=pins,
                source=c.file_sha(out / "source.json"),
                code=c.file_sha(__file__),
                protocol=c.file_sha(Path(__file__).with_name("protocol.json")),
            ),
        )


if __name__ == "__main__":
    run()
