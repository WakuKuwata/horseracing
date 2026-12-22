"""Test whether a race-level market-input dropout makes the annual winner head more robust."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from scripts.jrdb_morning184 import common as C

OUT = C.ROOT / "artifacts/sk-10am-market-input-dropout-20261125"
EARLY_CODE = C.ROOT / "artifacts/sk-10am-annual-early-stop-20261124/experiment.py"
EARLY = runpy.run_path(str(EARLY_CODE))
E, W, BASE, O = (EARLY[k] for k in ("E", "W", "BASE", "O"))
YEARS, SEEDS = (2024, 2025, 2026), (1, 2, 3)
MARKET = BASE["REMOVED"]
ROUNDS = W["ROUNDS"]
MASK_RULE = "SHA256(market-dropout-v1:<race_id>) first 8 bytes, big-endian, mod 5 == 0"
REG = OUT / "registration.json"


def register():
    base = EARLY["registration"]()
    for pin in base["pins"]["source"].values():
        E.verified(pin)
    assert set(MARKET) <= set(base["numeric"]) and len(MARKET) == 13 and ROUNDS == 300
    C.write(REG, C.seal({
        "created_at": dt.datetime.now(dt.UTC).isoformat(), "implementation": E.as_ref(Path(__file__).resolve()),
        "reference": E.as_ref(EARLY["REG"]), "pins": base["pins"],
        "numeric": base["numeric"], "categorical": base["categorical"],
        "evaluation_fits": base["evaluation_fits"], "parameters": W["PARAMS"],
        "training_periods": {str(year): [2010, year - 1] for year in YEARS},
        "seeds": list(SEEDS), "rounds": ROUNDS,
        "treatment": {"columns": MARKET, "fraction_expected": 0.2, "mask_rule": MASK_RULE},
        "held_price": "Original JRDB 10:00 quote for every horse in all arms",
        "initial_selection": "Single fixed masking fraction. Previously inspected evaluation races.",
        "primary": "masked vs unmasked annual head (same three seeds, features and training race IDs)",
        "roi_settlement": "JRDB closing win odds proxy; same current204 ticket count within each race",
    }, "registration_sha"), immutable=True)


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    assert E.verified(reg["implementation"]) == Path(__file__).resolve()
    assert E.verified(reg["reference"]) == EARLY["REG"]
    return reg


def masked(race):
    digest = hashlib.sha256(f"market-dropout-v1:{race}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5 == 0


def fit(year):
    p = registration()
    train = EARLY["read_rows"](p, 2010, year - 1)
    held = EARLY["read_rows"](p, year, year)
    assert train.race_date.max() < held.race_date.min()
    assert not set(train.race_id).intersection(held.race_id)
    spec = EARLY["schema"](p, train)
    names = spec["numeric"] + spec["categorical"]
    cats = list(range(len(spec["numeric"]), len(names)))
    X, Y = (design_matrix(f, spec) for f in (train, held))
    selected = {race for race in train.race_id.unique() if masked(race)}
    treated = train.race_id.isin(selected).to_numpy()
    columns = [names.index(col) for col in MARKET]
    X[np.ix_(treated, columns)] = np.nan
    y = train.won.to_numpy(float)
    sizes, test_sizes = (O.sizes_from_ids(f.race_id.to_numpy()) for f in (train, held))
    assert 0.18 <= len(selected) / len(sizes) <= 0.22
    objective = O.conditional_objective(sizes, y)
    dest = OUT / "fits" / str(year)
    spec_path = C.write(dest / "feature-spec.json", spec, immutable=True)
    seed_scores = []
    for seed in SEEDS:
        stage = dest / str(seed)
        receipt = stage / "fit.json"
        if receipt.exists():
            done = C.sealed(C.read(receipt), "fit_sha")
            assert done["registration"] == p["registration_sha"] and done["seed"] == seed
            saved = pd.read_parquet(E.verified(done["prediction"]))
            E.verified(done["model"])
            assert saved[E.FIELDS].equals(held[E.FIELDS])
            seed_scores.append(saved.parent.to_numpy(float))
            continue
        start = monotonic()
        dataset = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=cats)
        model = lgb.train({**p["parameters"], "objective": objective, "seed": seed},
                          dataset, num_boost_round=ROUNDS)
        assert model.current_iteration() == ROUNDS
        score = model.predict(Y, num_threads=1, raw_score=True)
        seed_scores.append(O.probabilities(score, test_sizes))
        with TemporaryDirectory(dir=dest, prefix=f".{seed}-") as work:
            tmp = Path(work)
            model.save_model(str(tmp / "model.txt"))
            reloaded = lgb.Booster(model_file=str(tmp / "model.txt"))
            np.testing.assert_array_equal(score, reloaded.predict(Y, num_threads=1, raw_score=True))
            held[E.FIELDS].assign(parent=seed_scores[-1]).to_parquet(tmp / "prediction.parquet", index=False)
            def archived(name):
                return {"path": str(stage / name), "sha256": E.sha(tmp / name)}
            C.write(tmp / "fit.json", C.seal({
                "registration": p["registration_sha"], "year": year, "seed": seed,
                "feature_spec": E.as_ref(spec_path), "train_races": int(len(sizes)),
                "train_rows": len(train), "training_through": train.race_date.max(),
                "masked_races": len(selected), "masked_rows": int(treated.sum()),
                "masked_race_ids_sha": C.digest(sorted(selected)), "test_races": int(len(test_sizes)),
                "model": archived("model.txt"), "prediction": archived("prediction.parquet"),
                "native_reload_matches": True, "seconds": monotonic() - start,
            }, "fit_sha"), immutable=True)
            tmp.rename(stage)
        W["emit"]("masked_fit_done", year=year, seed=seed, seconds=monotonic()-start)


def evaluate():
    p = registration()
    held = EARLY["read_rows"](p, 2024, 2026)
    assert len(held) == 85515 and held.race_id.nunique() == 6249
    anchor = pd.read_parquet(E.verified(p["pins"]["fixed204"]))
    baseline = EARLY["registration"]()
    saved_walk = E.read(E.verified(baseline["walk_report"]))
    control = pd.read_parquet(E.verified(saved_walk["predictions"]))
    assert anchor[E.FIELDS].equals(held[E.FIELDS]) and control[E.FIELDS].equals(held[E.FIELDS])
    data_ref = E.read(E.verified(p["pins"]["long_registration"]))["data"]["evaluation"]
    time_columns = E.C.KEYS + ["post_hhmm"]
    times = pd.read_parquet(E.verified(data_ref), columns=time_columns)
    assert times[E.C.KEYS].equals(held[E.C.KEYS])
    hour, minute = divmod(times.post_hhmm.astype(int), 100)
    panels = BASE["incumbent_inputs"](p["pins"], held)
    chunks, manifests = [], {}
    for year, (use, field, sizes, bump, c112, current, _) in panels.items():
        np.testing.assert_array_equal(current, anchor.loc[use, "current204"])
        predictions = []
        scope = field.reset_index(drop=True)
        for seed in SEEDS:
            fit_path = OUT / "fits" / str(year) / str(seed) / "fit.json"
            fit = C.sealed(C.read(fit_path), "fit_sha")
            assert fit["registration"] == p["registration_sha"] and fit["training_through"] < scope.race_date.min()
            saved = pd.read_parquet(E.verified(fit["prediction"]))
            E.verified(fit["model"])
            assert saved[E.FIELDS].equals(scope[E.FIELDS])
            predictions.append(saved.parent.to_numpy(float))
            manifests[f"{year}/{seed}"] = E.as_ref(fit_path)
        raw = EARLY["combine"](np.mean(predictions, axis=0), sizes, bump, c112)
        candidate, _ = BASE["calibrate"](scope, raw)
        chunks.append(scope.assign(current204=current, annual3=control.loc[use, "expanding"].to_numpy(float),
                                   masked3=candidate, lead_minutes=(hour * 60 + minute - 600)[use].to_numpy()))
    full = pd.concat(chunks, ignore_index=True)
    assert full[E.FIELDS].equals(held[E.FIELDS])
    close = pd.read_parquet(E.verified(p["pins"]["closing"]), columns=E.C.KEYS + ["odds", "won", "race_date"])
    close = close.rename(columns={"odds": "close", "won": "close_won", "race_date": "close_date"})
    full = full.merge(close, on=E.C.KEYS, validate="one_to_one", how="left", sort=False)
    assert full.close.ge(1).all() and full.won.equals(full.close_won) and full.race_date.equals(full.close_date)
    full["gross"] = (100 * full.close * full.won).round().astype(int)
    arms = ("current204", "annual3", "masked3")
    results = {}
    for key, sample in {"pooled": full, **{str(y): full.loc[held.year.eq(y)] for y in YEARS}}.items():
        groups = {"all": sample, "lead_90_to_150": sample.loc[sample.lead_minutes.between(90, 150)]}
        results[key] = {}
        for limit, rows in groups.items():
            scores = {name: rows[E.FIELDS].assign(p_raw=rows[name]) for name in arms}
            results[key][limit] = {
                "races": int(rows.race_id.nunique()),
                "masked_vs_annual3": E.compare_pair(scores["masked3"], scores["annual3"]),
                "masked_vs_current204": E.compare_pair(scores["masked3"], scores["current204"]),
                "matched_roi_proxy": W["matched_roi"](rows, arms, rows.gross),
            }
    dest = OUT / "paired-predictions.parquet"
    assert not dest.exists()
    full[E.FIELDS + ["lead_minutes", *arms]].to_parquet(dest, index=False)
    C.write(OUT / "report.json", C.seal({
        "status": "COMPLETED", "registration": E.as_ref(REG), "predictions": E.as_ref(dest),
        "results": results, "fits": manifests, "held_price_is_jrdb_10am": True,
        "production_changes": 0,
    }, "report_sha"), immutable=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit", "evaluate"))
    action = cli.parse_args().action
    if action == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(fit, reversed(YEARS)))
    else:
        {"register": register, "evaluate": evaluate}[action]()
