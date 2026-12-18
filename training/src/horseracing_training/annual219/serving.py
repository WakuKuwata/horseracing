"""219 第 2 段 b: 年次版の一覧(annual-<year>.json)から、本番の読み込みと同じ形の実行時の束を作る。

今の `load_native_production` は 180 の基礎・C112・P128・CLR の学習年の予測ファイルを必須にしているので、
対象年の行が無い 2027 年版は読めない。ここでは一覧の sha で各ファイルを確かめ、ヘッドごとに
`NativeSeed(manifest, booster, 受領の sha)` の組を返す。予測の計算(各段の `_mean`・`_mean_prediction`・
`mean_prediction`・204 の `predict`)は今のまま使える形にする:

- manifest は各段の予測が読む項目(特徴の並び・辞書・seed・head/arm・rounds など)を持ち、
  その段の予測が使う封印の関数で `manifest_sha` を付ける(180/C112/P128/204 = identity_sha、CLR = 190 の identity_sha、S+K = 201 の digest)。
- 204 の長期(勝ち 15・市場 3)は作り直さない。今の有効化文書の採用文書を、今の 204 の読み込みと同じ手順で読む。
- 「受領の sha」の位置には、一覧の中のその seed の項目の digest を入れる(2026 年版の completed receipt に当たるもの)。

日付による使い分け(どの日にこの束を使うか)はここでは決めない。それは有効化文書の記録で 1 か所で決める(§16.2)。
"""

from __future__ import annotations

import hashlib
import json

from scripts.rollover219.annual import manifest as M

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180 import runner
from horseracing_training.source_exclusive180.contract import require

HEAD_OF = {"C112": "win112", "P128": "win128", "CLR": "winCLR", "S+K": "winSK"}
BASE_HEADS = ("win77", "win100", "top2", "top3")


def _seal(value, key="manifest_sha"):
    body = {k: v for k, v in value.items() if k != key}
    return {**body, key: identity_sha(body)}


def _bytes(item, name):
    path = M.ROOT / item["folder"] / name
    require(not path.is_symlink() and path.is_file(), "ANNUAL_FILE_MISSING")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == item["files"][name], "ANNUAL_FILE_CHANGED")
    return raw


def _json(item, name):
    return json.loads(_bytes(item, name))


def _receipt(item):
    return M.digest(item)


def _booster(factory, raw, features, rounds=None):
    booster = factory(raw)
    require(
        booster.feature_name() == features and booster.num_feature() == len(features),
        "ANNUAL_BOOSTER_FEATURES_DIFFER",
    )
    if rounds is not None:
        require(booster.current_iteration() == rounds, "ANNUAL_BOOSTER_ROUNDS_DIFFER")
    return booster


def _base_heads(doc, factory, seed_type):
    heads = {}
    for head in BASE_HEADS:
        seeds = []
        for item in doc["models"][head]:
            record = _json(item, "annual.json")
            numeric, categorical = runner.features_for(head)
            require(
                record["head"] == head
                and record["numeric"] == numeric
                and record["categorical"] == categorical,
                "ANNUAL_BASE_SCHEMA_DIFFERS",
            )
            spec = _json(item, "feature_spec.json")
            require(
                spec["cat_maps"] == record["cat_maps"]
                and spec["features"] == numeric + categorical,
                "ANNUAL_BASE_SPEC_DIFFERS",
            )
            raw = _bytes(item, "model.txt")
            manifest = _seal(
                {
                    "head": head,
                    "seed": item["seed"],
                    "numeric": numeric,
                    "categorical": categorical,
                    "features": numeric + categorical,
                    "cat_maps": record["cat_maps"],
                    "observed_categories": record["observed_categories"],
                    "rounds": record["rounds"],
                    "actual_iterations": record["actual_iterations"],
                    "model_sha": record["model_sha"],
                    **{k: record[k] for k in M.YEAR_FIELDS},
                }
            )
            require(manifest["model_sha"] == item["files"]["model.txt"], "ANNUAL_MODEL_SHA_DIFFERS")
            booster = _booster(factory, raw, manifest["features"])
            require(
                booster.current_iteration() == manifest["actual_iterations"],
                "ANNUAL_BOOSTER_ROUNDS_DIFFER",
            )
            seeds.append(seed_type(manifest, booster, _receipt(item)))
        heads[head] = tuple(seeds)
    return heads


def _probe_heads(doc, factory, seed_type):
    from horseracing_training.annual219 import probes

    heads = {}
    for arm in ("C112", "P128", "CLR"):
        seeds = []
        for item in doc["models"][arm]:
            record = _json(item, "annual.json")
            R = probes.module(arm)
            require(
                record["arm"] == arm
                and record["features"] == record["numeric"] + record["categorical"],
                "ANNUAL_PROBE_SCHEMA_DIFFERS",
            )
            raw = _bytes(item, "model.txt")
            keep = [
                "arm",
                "seed",
                "features",
                "numeric",
                "categorical",
                "cat_maps",
                "observed_categories",
                "rounds",
                "actual_iterations",
                "model_sha",
                "params",
                *M.YEAR_FIELDS,
            ]
            keep += ["objective_profile", "recipe"] if arm == "CLR" else []
            manifest = _seal({k: record[k] for k in keep})
            require(manifest["model_sha"] == item["files"]["model.txt"], "ANNUAL_MODEL_SHA_DIFFERS")
            if arm == "CLR":
                require(
                    manifest["objective_profile"] == R.objective_profile("CLR"),
                    "ANNUAL_CLR_PROFILE_DIFFERS",
                )
            booster = _booster(factory, raw, manifest["features"])
            require(
                booster.current_iteration() == manifest["actual_iterations"],
                "ANNUAL_BOOSTER_ROUNDS_DIFFER",
            )
            seeds.append(seed_type(manifest, booster, _receipt(item)))
        require(
            [s.manifest["seed"] for s in seeds] == list(range(1, 16)), "ANNUAL_SEED_SET_INCOMPLETE"
        )
        heads[HEAD_OF[arm]] = tuple(seeds)
    return heads


def _sk_head(doc, factory, seed_type):
    from horseracing_eval.jrdb_production201 import digest as sk_digest
    from scripts.jrdb_production201.model import _native_profile

    ref = doc["sk_category_maps"]
    path = M.ROOT / ref["path"]
    require(path.is_file() and M.sha(path) == ref["file_sha"], "ANNUAL_SK_MAPS_CHANGED")
    maps = json.loads(path.read_bytes())
    seeds = []
    for item in doc["models"]["S+K"]:
        record = _json(item, "annual.json")
        require(
            record["features"] == maps["numeric"] + maps["categorical"]
            and record["data_through"] == maps["data_through"]
            and record["train_rows"] == maps["training_rows"],
            "ANNUAL_SK_SCHEMA_DIFFERS",
        )
        raw = _bytes(item, "model.txt")
        body = {
            "head": "winSK",
            "seed": item["seed"],
            "features": record["features"],
            "numeric": maps["numeric"],
            "categorical": maps["categorical"],
            "cat_maps": maps["cat_maps"],
            "observed_categories": maps["observed_categories"],
            "rounds": record["rounds"],
            "model_sha": record["model_sha"],
            **{k: record[k] for k in M.YEAR_FIELDS},
        }
        manifest = {**body, "manifest_sha": sk_digest(body)}
        require(manifest["model_sha"] == item["files"]["model.txt"], "ANNUAL_MODEL_SHA_DIFFERS")
        booster = _booster(factory, raw, manifest["features"], 300)
        _native_profile(booster, raw, manifest)
        seeds.append(seed_type(manifest, booster, _receipt(item)))
    return {"winSK": tuple(seeds)}


def _market_heads(doc, activation, factory, seed_type):
    """204 の長期は今の採用文書のまま。annual15 だけ年次版に替える。"""
    from horseracing_eval import jrdb_production204 as R
    from scripts.jrdb_production204 import model as M204

    reused = doc["reused_from_activation"]["values_sha"]
    require(
        all(M.digest(activation.get(k)) == v for k, v in reused.items()),
        "ANNUAL_REUSED_PARTS_DIFFER",
    )
    promotion, reg = R.validate_promotion(activation)
    encoder = {
        "cat_maps": reg["long_category_maps"],
        "observed_categories": reg["long_observed_categories"],
        "categorical": reg["categorical"],
    }
    heads = {}
    for head, items in promotion["models"].items():
        is_market = head == R.MARKET_HEAD
        numeric = reg["numeric"] + (["lead_minutes"] if is_market else [])
        rounds = R.MARKET_ROUNDS if is_market else 300
        base = {
            **encoder,
            "numeric": numeric,
            "features": numeric + reg["categorical"],
            "head": head,
            "rounds": rounds,
            "training_years": reg["long_training_years"],
        }
        heads[head] = M204._load_seeds(items, base, booster_factory=factory)
    specs, items = [], []
    for item in doc["models"]["annual15"]:
        record = _json(item, "annual.json")
        spec = _json(item, "feature-spec.json")
        specs.append(spec)
        require(record["model_sha"] == item["files"]["model.txt"], "ANNUAL_MODEL_SHA_DIFFERS")
        items.append(
            {
                "seed": item["seed"],
                "model": {
                    "path": str(M.ROOT / item["folder"] / "model.txt"),
                    "file_sha": item["files"]["model.txt"],
                },
                "completion": {"file_sha": _receipt(item)},
                "record": record,
            }
        )
    require(all(s == specs[0] for s in specs), "ANNUAL15_SPECS_DIFFER")
    spec = specs[0]
    require(
        spec["numeric"] == reg["numeric"] and spec["categorical"] == reg["categorical"],
        "SK204_ANNUAL_FEATURES_DIFFER",
    )
    first = items[0]["record"]
    years = (int(first["train_start"][:4]), int(first["training_last_race_date"][:4]))
    base = {
        **spec,
        "features": spec["numeric"] + spec["categorical"],
        "head": R.ANNUAL_HEAD,
        "rounds": 300,
        "training_years": list(range(years[0], years[1] + 1)),
        "promotion_sha": doc["annual_sha"],
    }
    heads[R.ANNUAL_HEAD] = M204._load_seeds(items, base, booster_factory=factory)
    return heads


def load_annual_heads(
    manifest_path, *, expected_annual_sha, activation, booster_factory=None, check_files=True
):
    """年次版の一覧から、ヘッドごとの seed の組と結び付けを返す。一覧・ファイル・コードが違えば止める。"""
    import lightgbm as lgb

    from horseracing_training.source_exclusive180.production import NativeSeed

    doc, problems = M.check(manifest_path, require_files=check_files)
    require(not problems and doc["annual_sha"] == expected_annual_sha, "ANNUAL_MANIFEST_NOT_VALID")
    factory = booster_factory or (lambda raw: lgb.Booster(model_str=raw.decode("utf-8")))
    heads = {}
    heads.update(_base_heads(doc, factory, NativeSeed))
    heads.update(_probe_heads(doc, factory, NativeSeed))
    heads.update(_sk_head(doc, factory, NativeSeed))
    heads.update(_market_heads(doc, activation, factory, NativeSeed))
    binding = {
        "annual_sha": doc["annual_sha"],
        "serving_year": doc["serving_year"],
        "model_vintage": doc["model_vintage"],
        "data_through": doc["data_through"],
        "quality_file_sha": doc["reused_from_activation"]["quality_file_sha"],
        "completed_receipt_shas": {
            h: [s.completed_receipt_sha for s in ss] for h, ss in heads.items()
        },
        "model_manifest_shas": {
            h: [s.manifest["manifest_sha"] for s in ss] for h, ss in heads.items()
        },
        "model_shas": {h: [s.manifest["model_sha"] for s in ss] for h, ss in heads.items()},
    }
    binding["binding_sha"] = identity_sha(binding)
    return doc, heads, binding
