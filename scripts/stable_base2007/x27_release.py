"""224 X27(`jrdb-stable-pl-flat-sk-2027h1-v27`):X26 の土台の木 4 本だけを S+K 入りに替えた版(本番には未結線)。

二段の判定(第 1 段 IMPROVES・CLEAN、第 2 段 NO_HARM)と利用者の決定(2026-12-17「A で進める」)による。
本番で使うのは、J6 の配線のパッチを当て、利用者の承認を得て採用記録を書いたあとだけ。

作り:
- 予測は X26(`v24_extension.predict`)をそのまま呼ぶ。計算の間だけ次の 2 か所を替える(`patched`)。
  1. 芝:`turf_extension._forecasts` の木 2 本(`v4_trunk_2007/<stream>`)をこの版の木に替え、行に S+K を足す。
     上の層・埋め込み・重みは X26 のまま。
  2. ダート:v23 の `_mix` に渡る根(`reference/<role>`)をこの版の木に替え、行に S+K を足す。
     方向の専門家・出走経験の専門家・補正は X26 のまま(v23 の根は v21 の根と同じバイト)。
- S+K は `sk_serving` で作る。K はその日の朝の KYI、S は保存済みの SED(〜2026-11-01・この版の中に固定)と、
  それより後の確定版 SED(form にある日を全部・7 日遅れ)。
- 木は `x27_trees` の出力(照合 2 に合格したもの)を写す。

    live/.venv/bin/python -m scripts.stable_base2007.x27_release prepare --x26 <X26 のフォルダ> \\
        --turf <x27_trees turf の出力> --dirt <x27_trees dirt の出力> --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_goal_dirt_new_turn_specialist_july as direction
from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as turf_runtime
from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover221 import turf_extension, v24_extension

from . import sk_serving

ROOT = c.ROOT
MODEL = "jrdb-stable-pl-flat-sk-2027h1-v27"
SCHEMA = "stable-base2007-x27-v1"
KEYS = sk_serving.KEYS
STREAMS = turf_runtime.graph.v2.STREAMS
TURF_PREFIX = turf_runtime.graph.CANDIDATE
ROLES = direction.MODEL_COMPONENTS
SED_BASE_FILE = "sed-history-base.parquet"
TREES_ANCHOR = "2026-07-01"
# 本番の form の保存版の終わり(`stable_forecast.HISTORY_END`)。それより後は本番の form と同じ確定版 SED を使う。
# 保存済みの SED は S の表が読んだ 11-01 まで。11-07・08 は 221 と同じ古い確定版(利用者決定 2026-12-16)を足す。
SED_BASE_END = dt.date(2026, 11, 8)
EVIDENCE_FILE = "stage2-report.json"
EVIDENCE_SOURCE = ROOT / "artifacts/stable-base2007/stage2/score-v1/report.json"
EVIDENCE_PINS = {
    "stage1_protocol_sha": "7993a7ec9fbfd5d99222acda1996947d3a4231df089b215239c4e2adac6bc1ce",
    "stage2_protocol_sha": "e4f7524ef795d456ac48a63b5c82fd5ba614a49245a48d19c86eeca927554626",
    "stage2_report_sha": "52b5d8f9a6e5ca49e4c605481e3024401da3285cff9df3e84b5fb179eaeefcc8",
    "stage2_verdict": "NO_HARM",
}
DECISION = {"date": "2026-12-17", "by": "user", "choice": "A で進める",
            "context": "X26 from 2027-01-04; X27 checked in January and switched in on a non-race weekday (spec 224 §8)."}
COMPONENT_POSITION = "replaces the four foundation trees of X26 (turf trunk 2, dirt root 2); everything else is X26"
CODE = (
    "scripts/stable_base2007/x27_release.py", "scripts/stable_base2007/sk_serving.py",
    "scripts/jrdb_loop_probe197/common.py",
    "scripts/jrdb_loop_probe197/features_k.py", "scripts/jrdb_loop_probe197/features_s.py",
)
FIELDS = {
    "schema", "model", "parent_model", "parent_release_sha", "base_release_sha", "x26_model", "x26_release_sha",
    "valid_window", "files", "trees", "sk_columns",
    "sed_base", "evidence", "decision", "component_position", "target_market_prices_used", "code_sha", "release_sha",
}


def release_path(root):
    return routes.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _turf_files(folder):
    return {f"{TURF_PREFIX}/{s}/{n}": Path(folder) / "turf" / TURF_PREFIX / s / n
            for s in STREAMS for n in turf_runtime.NAMES}


def _dirt_roots(folder):
    roots = {}
    for role in ROLES:
        base = Path(folder) / "dirt" / role
        tree, spec = lgb.Booster(model_file=str(base / "model.txt")), json.loads((base / "model-inputs.json").read_text())
        c.require(tree.feature_name() == spec["numeric"] + spec["categorical"] and spec["reference_offset"] == 0.65,
                  "X27_DIRT_ROOT_SCHEMA")
        roots[role] = tree, spec
    return roots


def _trees_receipt(folder, part):
    record = c.sealed(c.read(Path(folder) / f"{part}-trees.json"), "trees_sha")
    checks = record["checks"]
    c.require(
        record["schema"] == f"stable-base2007-x27-{part}-trees-v1"
        and record["anchor"] == TREES_ANCHOR
        and record["serving_changed"] is False
        and checks["reloaded_equals_stage2_tape"]["bitwise"] is True
        and all(v["refit_without_sk_equals_deployed_bytes"] is True for k, v in checks.items()
                if k != "reloaded_equals_stage2_tape")
        and all(c.file_sha(Path(folder) / name) == digest for name, digest in record["files"].items()),
        f"X27_TREES_RECEIPT {part}",
    )
    return record


def _evidence(path):
    report = c.sealed(c.read(path), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_PINS["stage2_report_sha"]
              and report["protocol_sha"] == EVIDENCE_PINS["stage2_protocol_sha"]
              and report["verdict"] == EVIDENCE_PINS["stage2_verdict"], "X27_EVIDENCE")
    return dict(EVIDENCE_PINS)


def _deployed_roots_are_v21(root):
    """The root inside v23 (what X27 replaces) is byte-identical to the v21 root the trees were checked against."""
    v21 = routes.flat_ukc_age_release_path(root).parent / "dirt"
    v23 = routes.flat_turn_specialist_release_path(root).parent / "dirt" / direction.BASE
    c.require(all(c.file_sha(v21 / r / n) == c.file_sha(v23 / r / n) for r in ROLES for n in turf_runtime.NAMES),
              "X27_V23_ROOT_IS_NOT_V21")


def prepare(root, output, parent, *, x26_folder, turf_trees, dirt_trees, sed_base=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    c.require(not output.exists(), "X27_OUTPUT_EXISTS")
    x26_record, _ = v24_extension.load(root, c.sealed(c.read(Path(x26_folder) / "manifest.json"), "release_sha"),
                                       parent, folder=x26_folder)
    _deployed_roots_are_v21(root)
    receipts = {"turf": _trees_receipt(turf_trees, "turf"), "dirt": _trees_receipt(dirt_trees, "dirt")}
    c.require(receipts["turf"]["sk_columns"] == receipts["dirt"]["sk_columns"]
              and receipts["turf"]["sk_sources"] == receipts["dirt"]["sk_sources"], "X27_TREES_DISAGREE")
    store = ArtifactStore(output)
    for part, folder in (("turf", turf_trees), ("dirt", dirt_trees)):
        for name in receipts[part]["files"]:
            store.write_bytes(name, (Path(folder) / name).read_bytes())
        store.write_bytes(f"{part}-trees.json", (Path(folder) / f"{part}-trees.json").read_bytes())
    from scripts.jrdb_archive200 import stable_forecast as forecast
    from scripts.stable_rollover221 import flat_rows

    c.require(forecast.HISTORY_END == SED_BASE_END, "X27_HISTORY_END_CHANGED")
    archived = sk_serving.archived_sed() if sed_base is None else sed_base
    c.require(archived.race_date.max() <= sk_serving.ARCHIVE_SED_END.isoformat(), "X27_SED_ARCHIVE_END")
    legacy = []
    for day, (relative, digest) in sorted(flat_rows.LEGACY_FORMAL_SED.items()):
        c.require(sk_serving.ARCHIVE_SED_END < day <= SED_BASE_END and c.file_sha(ROOT / relative) == digest,
                  "X27_LEGACY_FORMAL_SED")
        legacy.append(sk_serving.sed_rows((ROOT / relative).read_bytes(), day))
    history = pd.concat([archived, *legacy], ignore_index=True)
    c.require(not history.duplicated(KEYS).any(), "X27_SED_BASE")
    store.write_parquet(SED_BASE_FILE, history)
    store.write_bytes(EVIDENCE_FILE, EVIDENCE_SOURCE.read_bytes())
    files = {str(p.relative_to(store.root)): c.file_sha(p) for p in sorted(store.root.rglob("*")) if p.is_file()}
    record = c.seal({
        "schema": SCHEMA, "model": MODEL, "parent_model": x26_record["parent_model"],
        "parent_release_sha": x26_record["parent_release_sha"], "base_release_sha": x26_record["base_release_sha"],
        "x26_model": v24_extension.MODEL,
        "x26_release_sha": x26_record["release_sha"], "valid_window": x26_record["valid_window"],
        "files": files, "trees": {p: r["trees_sha"] for p, r in receipts.items()},
        "sk_columns": receipts["turf"]["sk_columns"],
        "sed_base": {"through": SED_BASE_END.isoformat(), "rows": len(history),
                     "archived_through": sk_serving.ARCHIVE_SED_END.isoformat(),
                     "legacy_formal": {d.isoformat(): h for d, (_, h) in sorted(flat_rows.LEGACY_FORMAL_SED.items())}},
        "evidence": _evidence(store.root / EVIDENCE_FILE), "decision": DECISION,
        "component_position": COMPONENT_POSITION, "target_market_prices_used": False, "code_sha": _code_sha(),
    }, "release_sha")
    path = store.write_json("manifest.json", record)
    load(root, record, parent, folder=output, x26_folder=x26_folder)
    return path


def load(root, selected, parent, *, folder=None, x26_folder=None):
    """Verify an X27 folder and the X26 it stands on; return (record, folder, x26 record, x26 folder)."""
    root = Path(root).resolve()
    folder = release_path(root).parent if folder is None else Path(folder).resolve()
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    x26_record, x26_folder = v24_extension.load(
        root, c.sealed(c.read((v24_extension.release_path(root).parent if x26_folder is None else Path(x26_folder))
                              / "manifest.json"), "release_sha"),
        parent, folder=x26_folder)
    _deployed_roots_are_v21(root)
    on_disk = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} - {"manifest.json"}
    c.require(
        set(record) == FIELDS
        and record["schema"] == SCHEMA and record["model"] == MODEL
        and selected["release_sha"] == record["release_sha"]
        and record["x26_model"] == v24_extension.MODEL
        and all(record[k] == x26_record[k] for k in ("parent_model", "parent_release_sha", "base_release_sha"))
        and record["x26_release_sha"] == x26_record["release_sha"]
        and record["valid_window"] == x26_record["valid_window"]
        and on_disk == set(record["files"])
        and all(c.file_sha(folder / name) == digest for name, digest in record["files"].items())
        and {p: _trees_receipt(folder, p)["trees_sha"] for p in ("turf", "dirt")} == record["trees"]
        and len(record["sk_columns"]) == 87
        and record["sed_base"]["through"] == SED_BASE_END.isoformat()
        and record["evidence"] == _evidence(folder / EVIDENCE_FILE)
        and record["decision"] == DECISION
        and record["component_position"] == COMPONENT_POSITION
        and record["target_market_prices_used"] is False
        and record["code_sha"] == _code_sha(),
        "X27_RELEASE_BINDING",
    )
    return record, folder, x26_record, x26_folder


# ---------------------------------------------------------------- serving
def join_sk(frame, sk):
    """Left-join S+K onto `frame` by key; rows, order and index unchanged."""
    c.require(not set(sk.columns[2:]) & set(frame.columns), "X27_SK_ALREADY_IN_ROWS")
    table = sk.astype({k: frame[k].dtype for k in KEYS})
    out = frame.merge(table, on=KEYS, how="left", validate="many_to_one")
    c.require(len(out) == len(frame) and out[KEYS].reset_index(drop=True).equals(frame[KEYS].reset_index(drop=True)),
              "X27_SK_JOIN_CHANGED_ROWS")
    out.index = frame.index
    return out


def serving_sk(folder, record, day, cutoff, rows, form, kyi_member, sed_members):
    """S+K for the day's flat rows, with the sources proven available by the cutoff."""
    last = day - dt.timedelta(days=sk_serving.C.LAG_DAYS)
    c.require(kyi_member is not None and kyi_member.kind == "KYI" and kyi_member.day == day
              and morning.available(kyi_member) <= cutoff, "X27_KYI_ORIGINAL_REQUIRED_BY_CUTOFF")
    later = {}
    for member in sed_members:
        c.require(member.kind == "SED" and SED_BASE_END < member.day <= last and member.day not in later
                  and morning.has_formal_details(member) and morning.available(member) <= cutoff,
                  f"X27_SED_MEMBER {member.day}")
        later[member.day] = member
    needed = sorted({d for d in form.race_date if SED_BASE_END.isoformat() < d <= last.isoformat()})
    c.require([d.isoformat() for d in sorted(later)] == needed, "X27_SED_DAYS_DIFFER_FROM_FORM")
    base = pd.read_parquet(folder / SED_BASE_FILE)
    history = pd.concat([base, *(sk_serving.sed_rows(later[d].raw, d) for d in sorted(later))], ignore_index=True)
    c.require(not history.duplicated(KEYS).any(), "X27_SED_HISTORY_DUPLICATE")
    cards = rows.loc[rows.track_code.isin((1, 2)), [*KEYS, "race_date"]].reset_index(drop=True)
    sk = sk_serving.features(cards, kyi_member.raw, history, record["sk_columns"])
    s_cols, k_cols = record["sk_columns"][:30], record["sk_columns"][30:]
    proof = {
        "kyi": morning.reference(kyi_member),
        "sed": [morning.reference(later[d]) for d in sorted(later)],
        "sed_base_through": SED_BASE_END.isoformat(),
        "runners": len(sk),
        "coverage": {"S": float(sk[s_cols].notna().mean().mean()), "K": float(sk[k_cols].notna().mean().mean()),
                     "K_any": float(sk[k_cols].notna().any(axis=1).mean())},
        "values_sha": hashlib.sha256(pd.util.hash_pandas_object(sk, index=False).to_numpy().tobytes()).hexdigest(),
    }
    return sk, proof


def _call(part, joined, sk_columns):
    k = [n for n in sk_columns if n.startswith("jrdb197_k_")]
    return {"part": part, "rows": len(joined), "k_any": float(joined[k].notna().any(axis=1).mean())}


@contextlib.contextmanager
def patched(sk, turf_files, dirt_roots, calls):
    """Inside: the turf trunk and the dirt root read `turf_files` / `dirt_roots`, with S+K on their rows."""
    sk_columns = list(sk.columns[2:])
    turf_original, mix_original = turf_extension._forecasts, direction._mix

    def forecasts(card, sizes, paths):
        c.require(set(turf_files) <= set(paths), "X27_TURF_PATHS")
        joined = join_sk(card, sk)
        calls.append(_call("turf", joined, sk_columns))
        return turf_original(joined, sizes, {**paths, **turf_files})

    def mix(projected, bundle, history, loaded, *, include_diagnostic=False):
        c.require(not include_diagnostic, "X27_DIRT_DIAGNOSTIC")
        models, plan, geometry = loaded
        order = [*plan["predictor_order"], *(n for n in sk_columns if n not in plan["predictor_order"])]
        joined = join_sk(projected, sk)
        calls.append(_call("dirt", joined, sk_columns))
        return mix_original(joined, bundle, history,
                            ({**models, direction.BASE: dirt_roots}, {**plan, "predictor_order": order}, geometry))

    with patch.object(turf_extension, "_forecasts", forecasts), patch.object(direction, "_mix", mix):
        yield


def predict(root, release, day, cutoff, rows, form, incumbent, *, parent, history_receipts, ukc_member, bac_member,
            form_archive_sha, kyi_member, sed_members, folder=None, x26_folder=None, trees=None):
    """X26's foundation with the four S+K trees (`trees`=(turf files, dirt roots) replaces them, for checks)."""
    record, folder, x26_record, x26_folder = load(root, release, parent, folder=folder, x26_folder=x26_folder)
    c.require(record["valid_window"][0] <= day.isoformat() < record["valid_window"][1], "X27_PREDICT_WINDOW")
    receipts = {r["member_sha256"] for r in history_receipts
                if r.get("kind") == "SED" and not r.get("history_role") and r["data_date"] > SED_BASE_END.isoformat()}
    c.require({morning.reference(m)["member_sha256"] for m in sed_members} == receipts, "X27_SED_NOT_THE_FORM_SOURCES")
    sk, sk_proof = serving_sk(folder, record, day, cutoff, rows, form, kyi_member, sed_members)
    calls = []
    turf_files, dirt_roots = (_turf_files(folder), _dirt_roots(folder)) if trees is None else trees
    with patched(sk, turf_files, dirt_roots, calls):
        values, proof = v24_extension.predict(
            root, x26_record, day, cutoff, rows, form, incumbent, history_receipts=history_receipts,
            ukc_member=ukc_member, bac_member=bac_member, form_archive_sha=form_archive_sha, folder=x26_folder,
        )
    tracks = set(rows.track_code.astype(int))
    c.require(sorted(k["part"] for k in calls) == sorted(n for t, n in ((1, "turf"), (2, "dirt")) if t in tracks),
              "X27_PATCH_CALLS")
    return values, c.seal({"x26": proof, "release_sha": record["release_sha"], "sk": sk_proof, "joins": calls,
                           "valid_window": record["valid_window"], "target_market_prices_used": False},
                          "foundation_sha")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--x26", type=Path, required=True)
    a.add_argument("--turf", type=Path, required=True)
    a.add_argument("--dirt", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    parent = routes.turf_clock_profile_activation(ROOT, now=dt.datetime.now(routes.JST))
    c.require(parent is not None, "X27_PARENT_V16_NOT_ACTIVE")
    print(prepare(ROOT, args.output, parent, x26_folder=args.x26, turf_trees=args.turf, dirt_trees=args.dirt))


if __name__ == "__main__":
    main()
