"""221 J1: 芝の土台(木 2 本とカテゴリ埋め込み)を、起点を引数にして学習する(本番には触らない)。

今の芝の土台(`stable_turf_annual_adopted_runtime`・2026-07-01 起点)の部品は次の 3 つ。
- 木 2 本(`all_rival_and_pace`・`both_rival_sources`): `stable_goal_turf_long_graph_train.train` と同じく、
  `stable_production_training._split`(学習の始まりだけ 2007-01-01)と `_fit_flat` で学習する。
- カテゴリ埋め込み: `stable_goal_turf_rival_graph_embedding.run` と同じく、芝の 2016 年以降の行で
  `_vocab` と `_fit`(乱数の種は固定)で学習する。
- 上の層(`common-upper-layers.json`): 学習しない。2026-07 版をそのまま写す(2027 年版の扱いは未決定・spec §9)。

学習の行は、long-rival-training(〜11-01)に `turf_rows` の新しい行をつないだもの。
2026-07-01 起点で回すと、木 4 ファイルの sha と埋め込みの中身が本番の芝の土台と一致することを確かめる(`parity`)。

    live/.venv/bin/python -m scripts.stable_rollover221.turf_fit --turf <turf_rows の出力> --anchor 2026-07-01 --output <dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_goal_turf_long_rival_shadow as shadow
from scripts.jrdb_archive200 import stable_goal_turf_rival_graph_embedding as embedding
from scripts.jrdb_archive200 import stable_production_training as production
from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as runtime
from scripts.jrdb_morning184.common import file_sha

from . import packet, turf_rows

c, flat = production.c, production.flat
history = turf_rows.history
KEYS = flat.KEYS
ROOT = production.ROOT
STREAMS = history.v2.STREAMS
TRUNK_FROM = "2007-01-01"
CATEGORY_FILE, LAYER_FILE = runtime.CAT_FILE, runtime.LAYER_FILE


def rows(turf_dir, pins):
    """long-rival-training through 2026-11-01 followed by the new turf rows."""
    turf_dir = Path(turf_dir).resolve()
    report = flat.production._doc(turf_dir / "report.json", "report_sha", pins)
    name = "turf-rows.parquet"
    new = pd.read_parquet(flat._checked_file(turf_dir / name, report["files"][name], pins))
    old = turf_rows.long_rows(pins)
    new, old, columns, cast = packet.align(new, old)
    c.require(columns == list(old.columns) and old.race_date.max() < new.race_date.min(), "TURF221_FIT_ROWS")
    table = flat._order(pd.concat([old, new], ignore_index=True))
    c.require(not table.duplicated(KEYS).any() and table.dtypes.equals(old.dtypes), "TURF221_FIT_TABLE")
    return table, report["covered_through"], {"report_sha": report["report_sha"], "cast": cast}


def _architecture(pins):
    plan = flat.production._doc(history.OUT / "registration.json", "registration_sha", pins)
    c.require(plan["candidate_training_start"] == TRUNK_FROM, "TURF221_TRUNK_START")
    return plan["architecture"]


@threadpool_limits.wrap(limits=1)
def fit(turf_dir, anchor, output):
    config = production.policy()
    today = datetime.now(ZoneInfo(config["timezone"])).date()
    c.require(anchor <= today, "TURF221_FUTURE_ANCHOR")
    rules = production.period(anchor, config)
    c.require(rules["anchor"] == anchor.isoformat(), "TURF221_NOT_AN_ANCHOR")
    pins = {}
    table, through, source = rows(turf_dir, pins)
    architecture = _architecture(pins)
    store = ArtifactStore(Path(output).resolve())
    files = {}

    # Trunk: the 2007-start split of `stable_goal_turf_long_graph_train.train`.
    trunk_policy = {**config, "history_from": {**config["history_from"], "flat": TRUNK_FROM}}
    learn, tune = production._split(table, "flat", rules, trunk_policy, through)
    _check_split(learn, tune, rules, TRUNK_FROM)
    trunk = {"training_rows": len(learn), "calibration_rows": len(tune),
             "trained_through": learn.race_date.max(), "calibrated_through": tune.race_date.max()}
    for stream in STREAMS:
        model, spec = production._fit_flat(learn, tune, architecture[stream], anchor)
        prefix = f"{history.ARMS[1]}/{stream}"
        for path in (
            store.write_bytes(f"{prefix}/model.txt", model.model_to_string().encode()),
            store.write_json(f"{prefix}/model-inputs.json", spec),
        ):
            files[str(path.relative_to(store.root))] = file_sha(path)
        print(anchor, stream, "trunk fitted", flush=True)

    # Category embedding: turf rows from the flat history start, as `embedding.run`.
    features = list(history.rivals.ARMS[history.v2.MAIN])
    categories = [n for n in architecture[history.v2.MAIN]["categorical"] if n != "track_code"]
    turf = flat._order(table.loc[table.track_code.eq(1) & table.race_date.ge(config["history_from"]["flat"])])
    learn_t, tune_t = production._split(turf, "flat", rules, config, through)
    _check_split(learn_t, tune_t, rules, config["history_from"]["flat"])
    c.require(learn_t.track_code.eq(1).all() and tune_t.track_code.eq(1).all(), "TURF221_EMBEDDING_NOT_TURF")
    weights, temperatures, vocab, steps = embedding._fit(learn_t, tune_t, features, embedding._vocab(learn_t, categories))
    network = {
        "fit": {"weights": [w.tolist() for w in weights], "temperatures": temperatures,
                "encoding": vocab, "updates": steps},
        "features": features,
        "categorical_features": categories,
    }
    path = store.write_json(CATEGORY_FILE, network)
    files[path.name] = file_sha(path)
    print(anchor, "category embedding fitted", flush=True)

    # Upper layers: copied unchanged from the deployed 2026-07 foundation (decision pending).
    layers = flat._checked_file(shadow.OUT / LAYER_FILE, runtime.MODEL_PINS[LAYER_FILE], pins)
    copied = store.root / LAYER_FILE
    shutil.copyfile(layers, copied)
    files[LAYER_FILE] = file_sha(copied)

    parity = _parity(store.root, files) if anchor.isoformat() == runtime.PERIOD["anchor"] else None
    return store.write_json(
        "report.json",
        c.seal(
            {
                "schema": "stable-rollover221-turf-foundation-fit-v1",
                "period": rules,
                "covered_through": through,
                "rows": source,
                "trunk": trunk,
                "embedding": {"training_rows": len(learn_t), "calibration_rows": len(tune_t),
                              "categories": vocab[1], "updates": steps},
                "upper_layers": "copied from the deployed 2026-07-01 foundation (not refitted)",
                "files": files,
                "parity_2026_07": parity,
                "inputs": pins,
                "code": {
                    str(Path(p).resolve().relative_to(ROOT)): file_sha(Path(p))
                    for p in (__file__, turf_rows.__file__, production.__file__, embedding.__file__,
                              embedding.model.__file__, history.__file__)
                },
                "same_day_jra_odds_in_predictors": False,
            },
            "report_sha",
        ),
    )


def _check_split(learn, tune, rules, start):
    """Weights learn from [start, calibration_from); temperatures from [calibration_from, results_through]."""
    c.require(
        learn.race_date.min() >= start
        and learn.race_date.max() < rules["calibration_from"]
        and tune.race_date.min() >= rules["calibration_from"]
        and tune.race_date.max() <= rules["results_through"]
        and not set(learn.race_id) & set(tune.race_id),
        "TURF221_SPLIT_BOUNDS",
    )


def _parity(folder, files):
    """At the deployed anchor: trunk file bytes and the embedding fit equal the production foundation."""
    trunk = {name: files.get(name) == digest for name, digest in runtime.MODEL_PINS.items()
             if name not in (CATEGORY_FILE, LAYER_FILE)}
    deployed = json.loads((shadow.OUT / CATEGORY_FILE).read_text())
    c.require(file_sha(shadow.OUT / CATEGORY_FILE) == runtime.MODEL_PINS[CATEGORY_FILE], "TURF221_DEPLOYED_CATEGORY")
    ours = json.loads((folder / CATEGORY_FILE).read_text())
    return {
        "trunk_files_identical": trunk,
        "category_fit_identical": ours["fit"] == deployed["fit"],
        "category_features_identical": ours["features"] == deployed["features"]
        and ours["categorical_features"] == deployed["categorical_features"],
        "category_file_identical": files[CATEGORY_FILE] == runtime.MODEL_PINS[CATEGORY_FILE],
        "layers_identical": files[LAYER_FILE] == runtime.MODEL_PINS[LAYER_FILE],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--turf", type=Path, required=True)
    p.add_argument("--anchor", type=date.fromisoformat, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    print(fit(a.turf, a.anchor, a.output))


if __name__ == "__main__":
    main()
