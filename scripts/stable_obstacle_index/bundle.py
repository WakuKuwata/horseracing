"""障害の v10 = v9 の土台に、その日の JRDB の指数(KYI の 57 列・K)を足したもの(2026-12-23・specs/237)。

土台の木だけが v9 と違う。その後の v2〜v7 の補正と v9 の段は、本番の関数と係数をそのまま使う。

- 土台は 2026-07 起点で学んだ K 入りの木。2027 年前半も学び直さずに使う(過去の 15 の半期で、半年古いままでも同じだけ良かった)。
- K はその日の朝の KYI から作る。JRDB の基準オッズ・基準人気(前日に JRDB が出す予想)は入るが、JRA のオッズは使わない。
- v9 の段の同時計算が収束しないレースは、段をかける前の値(K 入りの土台 → v7 まで)を書く。表示を空にしない。
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as s
from horseracing_training import field_anchor as anchors
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.hurdle_rolling import history, runtime
from scripts.hurdle_rolling import model as layer_model
from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8
from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import sk_serving

ROOT = c.ROOT
MODEL, PARENT_MODEL = "jrdb-stable-pl-obstacle-day-index-v10", "jrdb-stable-pl-obstacle-field-v9"
SCHEMA = "stable-obstacle-index-v1"
TRAINED = "2026-07-01"
MODEL_SHA = "e00611517070cdc20b9ac265b95f842d39046471128d5713258814a00ae57c56"
MODEL_FILE, SPEC_FILE = "model.txt", "model-inputs.json"
STAGE1_FILE, STAGE2_FILE = "confirm-2011-2014.json", "on-v9-2019-2026.json"
FILES = (MODEL_FILE, SPEC_FILE, STAGE1_FILE, STAGE2_FILE)
STAGE1 = "05f95add77bf"  # the protocols the two reports were scored under (first 12 digits)
STAGE2 = "d77175da54a1"
K_COLUMNS = list(sk_serving.K_FEATURES)
JRDB_FORECAST_ODDS = ("jrdb197_k_kijun_odds", "jrdb197_k_kijun_place_odds")  # JRDB's own day-before forecast
NOT_CONVERGED = ("HURDLE_FIELD_JOINT_CONVERGENCE", "HURDLE_FIELD_BALANCE")
CODE = ("scripts/stable_obstacle_index/__init__.py", "scripts/stable_obstacle_index/bundle.py")
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
KEYS = ["race_id", "horse_id"]


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence(folder):
    one = c.sealed(c.read(Path(folder) / STAGE1_FILE), "report_sha")
    two = c.sealed(c.read(Path(folder) / STAGE2_FILE), "report_sha")
    c.require(one["protocol_sha"].startswith(STAGE1) and one["candidate"] == "k" and one["result"]["verdict"] == "IMPROVES"
              and two["protocol_sha"].startswith(STAGE2)
              and all(two["result"][n]["outcome"] == "REMAINS" for n in ("k_on_v9", "k_extended")), "OBSTACLE_INDEX_EVIDENCE")
    return {"stage1": one["report_sha"], "on_v9": two["report_sha"]}


def prepare(output, *, model, stage1, on_v9, parent):
    """One half-year's bundle on the v9 record `parent` (its July release, or the extension that reuses it)."""
    store = ArtifactStore(Path(output).resolve())
    sources = {MODEL_FILE: Path(model) / MODEL_FILE, SPEC_FILE: Path(model) / SPEC_FILE, STAGE1_FILE: stage1, STAGE2_FILE: on_v9}
    for name, path in sources.items():
        store.write_bytes(name, Path(path).read_bytes())
    folder = Path(output).resolve()
    c.require(parent["model"] == PARENT_MODEL, "OBSTACLE_INDEX_PARENT")
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "source": "jrdb", "track_code": s.OBSTACLE_TRACK_CODE,
        "model_year": dt.date.fromisoformat(TRAINED).year, "anchor": parent["anchor"], "valid_until": parent["valid_until"],
        "parent_model": PARENT_MODEL, "parent_release_sha": parent["release_sha"], "base_release_sha": parent["base_release_sha"],
        "trained_anchor": TRAINED, "k_columns": K_COLUMNS, "target_market_prices_used": False, "evidence": _evidence(folder),
        "files": {n: c.file_sha(folder / n) for n in FILES}, "code_sha": _code_sha()}, "release_sha")
    store.write_json("manifest.json", record)
    _open(folder, record)
    return record


def _open(folder, record):
    folder = Path(folder)
    c.require(
        c.sealed(c.read(folder / "manifest.json"), "release_sha") == record and record["schema"] == SCHEMA
        and record["model"] == MODEL and record["parent_model"] == PARENT_MODEL and record["trained_anchor"] == TRAINED
        and record["track_code"] == s.OBSTACLE_TRACK_CODE and record["target_market_prices_used"] is False
        and record["k_columns"] == K_COLUMNS and record["code_sha"] == _code_sha() and set(record["files"]) == set(FILES)
        and all(not (folder / n).is_symlink() and c.file_sha(folder / n) == sha for n, sha in record["files"].items())
        and record["files"][MODEL_FILE] == MODEL_SHA and record["evidence"] == _evidence(folder),
        "OBSTACLE_INDEX_BINDING")
    model, spec = lgb.Booster(model_file=str(folder / MODEL_FILE)), c.read(folder / SPEC_FILE)
    c.require(
        spec["objective"] == v8.OBJECTIVE and spec["numeric"] == model.feature_name() and spec["numeric"][-len(K_COLUMNS):] == K_COLUMNS
        and not any(("odds" in n and n not in JRDB_FORECAST_ODDS) or n in (*v8.KEYS, *v8.inputs.LABELS, "finish_order") for n in spec["numeric"])
        and len(spec["temperatures"]) == 3 and all(np.isfinite(t) and t > 0 for t in spec["temperatures"]), "OBSTACLE_INDEX_INPUTS")
    return model, spec


def load(folder, active, day):
    """The verified bundle of an active record: (manifest, model, its inputs)."""
    start, end = s.turf_rolling_window(day)
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "release_sha")
    c.require(all(record[k] == active[k] for k in BIND) and record["anchor"] == str(start) and record["valid_until"] == str(end),
              "OBSTACLE_INDEX_RECORD")
    return record, *_open(folder, record)


def indices(card, day, cutoff, kyi_member):
    """The 57 K columns of `card`'s runners from the morning's own KYI, in the card's order."""
    c.require(kyi_member is not None and kyi_member.kind == "KYI" and kyi_member.day == day
              and morning.available(kyi_member) <= cutoff, "OBSTACLE_INDEX_KYI")
    made = sk_serving.k_rows(kyi_member.raw, day).astype({n: card[n].dtype for n in KEYS})
    keys = card[KEYS].reset_index(drop=True)
    joined = keys.merge(made, on=KEYS, how="left", validate="one_to_one")
    c.require(joined[KEYS].equals(keys), "OBSTACLE_INDEX_ROWS")
    return joined[K_COLUMNS]


def foundation(root, loaded, rows, day, cutoff, kyi_member):
    """v8's own `_foundation`, step by step, with the K columns joined right before the model when it takes them."""
    src, inputs, v3, v1 = v8.src, v8.inputs, v8.v3, v8.v1
    folder = v1._verified_release(root, loaded.base)
    archive = v1._manifest_file(folder, loaded.base, "history.parquet")
    past, formal = src.production_history(root, day, cutoff, pd.read_parquet(archive, columns=src.HISTORY),
                                          archive_ready_at=dt.datetime.fromisoformat(loaded.base["archive_ready_at"]))
    clocks = v8._clock_history(root, day, cutoff, loaded.clock_archive, formal)
    card = rows.assign(carried_weight=pd.to_numeric(rows.carried_weight, errors="raise"))
    features = src.project(card, past)
    c.require(features[v8.KEYS].equals(card[v8.KEYS].reset_index(drop=True)), "OBSTACLE_INDEX_ROSTER")
    x = inputs._kyi(inputs.original.RouteHistory(past).project(features), card)
    times = v3.clock.project(x, clocks)[:, v3.RECIPE["clock_version"]]
    x = x.assign(**dict(zip(inputs.CLOCK, times.T, strict=True)))
    x = pd.concat([x, inputs._collateral(x, past)], axis=1)
    proof = {"previous_runs_sha": loaded.base["files"][archive.name], "recent_formal_sed": formal,
             "projector_sha": loaded.base["code_sha"][str(Path(src.__file__).relative_to(v8.ROOT))]}
    if set(K_COLUMNS) & set(loaded.specification["numeric"]):
        k = indices(x, day, cutoff, kyi_member)
        x = pd.concat([x.reset_index(drop=True), k], axis=1)
        proof |= {"kyi": morning.reference(kyi_member), "runners_with_index": int(k.notna().any(axis=1).sum())}
    c.require(x[v8.KEYS].equals(features[v8.KEYS]) and all(n in x for n in loaded.specification["numeric"]), "OBSTACLE_INDEX_FEATURES")
    return features, v8.Stage(v1._probabilities(loaded.model, x, loaded.specification), proof)


def layer(rows, base, fit, ledger):
    """v9's own layer, race by race (`hurdle_rolling.runtime.predict`); a race that does not converge keeps `base`."""
    out, joint, counts, held, stopped = base.copy(), [], {}, [], []
    for rid, field in rows.reset_index(drop=True).groupby("race_id", sort=False):
        idx = field.index
        if (len(field) < 4 or field.idm.isna().any() or not field.joken_code.isin(["A3", "OP"]).all()
                or not field.field_size.eq(len(field)).all()):
            held.append(rid)
            continue
        frame = anchors.features(field.assign(op=field.joken_code.eq("OP").astype(float)), ledger)
        counts[rid] = int(frame.two.sum())
        if not counts[rid]:
            continue
        try:
            made = layer_model.predict(frame, anchors.anchor(frame, base[idx], fit["params"]), fit["models"])
        except ValueError as error:
            c.require(str(error) in NOT_CONVERGED, f"OBSTACLE_INDEX_LAYER {error}")
            stopped.append(rid)
            continue
        c.require(np.isfinite(made).all() and layer_model.mass(made).min() >= 0
                  and np.allclose(made.sum(0), [1, 2, 3], rtol=0, atol=1e-9), "OBSTACLE_INDEX_PROBABILITY")
        out[idx] = made
        if not frame.op.iloc[0]:
            joint.append(rid)
    return out, {"field_joint": joint, "field_two": counts, "field_held": held, "field_not_converged": stopped}


@threadpool_limits.wrap(limits=1)
def predict(root, active, parent, rows, day, cutoff, *, kyi_member):
    """(win, top2, top3) per runner and what they were made from."""
    root = Path(root)
    record, model, spec = load(s.obstacle_index_path(root, day, "manifest").parent, active, day)
    c.require(parent["release_sha"] == record["parent_release_sha"], "OBSTACLE_INDEX_PARENT")
    below = c.sealed(c.read(s.obstacle_field_path(root, day, "manifest")), "release_sha")
    c.require(below["release_sha"] == parent["release_sha"], "OBSTACLE_INDEX_PARENT")
    fit, ledger = runtime.load(s.obstacle_field_path(root, day, "manifest").parent, below, day)
    halfyear = c.sealed(c.read(s.obstacle_halfyear_release_path(root)), "release_sha")
    c.require(halfyear["release_sha"] == below["parent_release_sha"] and halfyear["base_release_sha"] == below["base_release_sha"],
              "OBSTACLE_INDEX_PARENT")
    loaded = dataclasses.replace(v8.verify_release(root, halfyear), model=model, specification=spec)
    v8._scope(halfyear, rows, day, cutoff)
    features, first = foundation(root, loaded, rows, day, cutoff, kyi_member)
    seventh = v8._chain(root, loaded, rows, day, cutoff, features, first)[-1]
    settled = history.extend(ledger, day, cutoff, seventh.proof)
    out, notes = layer(rows, seventh.probabilities, fit, anchors.prepare(settled))
    return out, {**seventh.proof, "correction_reference_release_sha": loaded.parent["release_sha"], "foundation_model_sha": record["files"][MODEL_FILE],
                 "foundation_input_spec_sha": record["files"][SPEC_FILE], "foundation_anchor": TRAINED, "field_fit_sha": fit["fit_sha"],
                 "field_recipe": layer_model.RECIPE, "field_history_last": settled.race_date.max(), "field_history_rows": len(settled), **notes}


def publish_parent(write):
    """Write v9 and everything below it first. v9 has no values for a card on which its layer does not converge; v10 handles that per race."""
    try:
        write()
    except ValueError as error:
        if str(error) not in NOT_CONVERGED:
            raise
