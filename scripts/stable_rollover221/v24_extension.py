"""221 J5: 2026-07 版の平地 v24 を、学び直さずに 2027 年前半へ延長する版 X26(`jrdb-stable-pl-flat-extended-2027h1-v26`)。

J4 の過去比較(spec 221 §16・道 B_from_january_then_C)と利用者の決定(2026-12-17「延長の準備に進める」)による。
本番には触らない。本番で使うのは、J5 の配線のパッチを当て、利用者の承認を得て採用記録を書いたあとだけ。

作り:
- 位置は H25 と同じ(親 v16 の補正の前で、生の確率の土台を置き換える)。土台の計算は本番の v24 の `predict` を
  そのまま呼ぶ。v24 の連鎖(v17・v18・v19・v20・v21・v23・v24)は本番の置き場の配布物をそのまま読む。
  採用記録は読まない。かわりに 7 つの配布物の全ファイルの sha と親子のつながりを、この版の記録に固定する。
- 2027 年の日を拒否する箇所だけを、計算の間だけ替える(`lifted`)。替えるのは次の 4 種類で、
  どれも上限の日付を「使える期間」の終わり(2027-07-01)に替えるだけ。下限(学習の起点)はそのまま。
  1. 芝の土台(`stable_turf_annual_adopted_runtime.predict`)→ H25 と同じ芝の延長の一式(`turf_extension`)。
  2. `stable_goal_dirt_new_peer_july._runtime_rows` の行の範囲(各段から呼ばれる)。
  3. `stable_goal_dirt_new_bac_turn_july._projection` の期間。
  4. `stable_dirt_documented_exposure_runtime.predict` の期間。
  2〜4 は本番の関数のソースから、決めた文字列を 1 か所ずつ置き換えて作る(元のファイルの sha も固定する)。
  洗い出しは、12-13 の保存済みの入力で v24 の土台の計算の間に通った行を全部記録して行った(spec §17)。

    live/.venv/bin/python -m scripts.stable_rollover221.v24_extension prepare --turf <turf_extension の出力> --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import types
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as routes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_dirt_documented_exposure_runtime as exposure_runtime
from scripts.jrdb_archive200 import stable_flat_exposure_specialist_release as v24
from scripts.jrdb_archive200 import stable_goal_dirt_new_bac_turn_july as bac_turn
from scripts.jrdb_archive200 import stable_goal_dirt_new_peer_july as peer_july
from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as turf_runtime
from scripts.jrdb_morning184 import common as c

from . import turf_extension

MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"
SCHEMA = "stable-rollover221-flat-x26-v1"
VALID_FROM, VALID_UNTIL = turf_extension.VALID_FROM, turf_extension.VALID_UNTIL
COMPONENT_POSITION = "before the existing flat correction graph"
# The deployed v24 chain, bottom to top: (model, release path, the record's link to its parent).
CHAIN = (
    (routes.FLAT_ANNUAL_MODEL, routes.flat_annual_release_path),
    (routes.FLAT_PEER_MODEL, routes.flat_peer_release_path),
    (routes.FLAT_CONNECTION_MODEL, routes.flat_connection_release_path),
    (routes.FLAT_CONNECTION_HISTORY_MODEL, routes.flat_connection_history_release_path),
    (routes.FLAT_UKC_AGE_MODEL, routes.flat_ukc_age_release_path),
    (routes.FLAT_TURN_SPECIALIST_MODEL, routes.flat_turn_specialist_release_path),
    (routes.FLAT_EXPOSURE_SPECIALIST_MODEL, routes.flat_exposure_specialist_release_path),
)
V24_RELEASE_SHA = "0305cfbf6be65c063a868ecdc8e2f06313301256e23cf95158efe7dd05ed0ba4"
TRAINED_PERIOD = {"anchor": "2026-07-01", "next_anchor": "2027-01-01"}
# The past-anchor comparison that chose this route (J4; spec 221 §16).
EVIDENCE_SOURCE = c.ROOT / "artifacts/stable-rollover221/j4-extension-score-v1/report.json"
EVIDENCE_FILE = "extension-evidence.json"
EVIDENCE_PINS = {
    "file_sha256": "27a8fff12939d01c3982f7b6a0aafa42633dd8759c46780540f90a257f487e06",
    "report_sha": "b961b287822f85a3a4c79eb4d9692cfba2e582575dc0ea83b1352eac2a603ff7",
    "protocol_sha": "74b397506ec4a567eff61871c1106335ffd6735bc320662c4adb7fd5fa5745c7",
    "route": "B_from_january_then_C",
}
DECISION = {
    "date": "2026-12-17",
    "by": "user",
    "choice": "延長の準備に進める",
    "context": "J4: the July v24 dirt extended over the next half beat the H25 dirt on all three targets "
               "(winner NLL -0.0146); serving it still needs the user's approval of the activation.",
}
# (module, function, [(old, new)]): each `old` occurs exactly once in the function's source.
LIFTS = (
    (peer_july, "_runtime_rows", (
        ('        and rows.race_date.lt(bounds["next_anchor"]).all()\n',
         f'        and rows.race_date.lt("{VALID_UNTIL}").all()\n'),
        ('        "DIRT_PEER_JULY_INFERENCE_SCOPE",\n', '        "X26_DIRT_PEER_JULY_EXTENDED_SCOPE",\n'),
    )),
    (bac_turn, "_projection", (
        ('        plan["period"]["anchor"] <= day.isoformat() < plan["period"]["next_anchor"],\n'
         '        "DIRT_TURN_V22_VINTAGE_PERIOD",\n',
         f'        plan["period"]["anchor"] <= day.isoformat() < "{VALID_UNTIL}",\n'
         '        "X26_DIRT_TURN_V22_EXTENDED_PERIOD",\n'),
    )),
    (exposure_runtime, "predict", (
        ('        and date.fromisoformat(PERIOD[0]) <= date.fromisoformat(receipt["date"]) < date.fromisoformat(PERIOD[1]),\n'
         '        "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_ASOF_AND_SCOPE",\n',
         '        and date.fromisoformat(PERIOD[0]) <= date.fromisoformat(receipt["date"])'
         f' < date.fromisoformat("{VALID_UNTIL}"),\n'
         '        "X26_DIRT_DOCUMENTED_EXPOSURE_EXTENDED_SCOPE",\n'),
    )),
)


def release_path(root):
    return routes.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_sha():
    modules = (Path(__file__), Path(turf_extension.__file__), Path(v24.__file__), Path(turf_runtime.__file__),
               *(Path(module.__file__) for module, _, _ in LIFTS))
    return {str(p.resolve().relative_to(c.ROOT)): c.file_sha(p) for p in modules}


def lifted_source(module, name, replacements):
    source = inspect.getsource(getattr(module, name))
    for old, new in replacements:
        c.require(source.count(old) == 1, f"X26_LIFT_SOURCE_CHANGED: {module.__name__}.{name}")
        source = source.replace(old, new)
    return source


def lifted_function(module, name, replacements):
    """The production function rebuilt from its source with the named replacements, in the module's own globals."""
    original = getattr(module, name)
    code = compile(lifted_source(module, name, replacements), f"<x26 {module.__name__}.{name}>", "exec")
    (function_code,) = (k for k in code.co_consts if isinstance(k, types.CodeType) and k.co_name == name)
    function = types.FunctionType(function_code, original.__globals__, name, original.__defaults__, original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__
    function.__doc__ = original.__doc__
    return function


def _folder_digest(folder):
    folder = Path(folder)
    c.require(folder.is_dir() and not any(p.is_symlink() for p in folder.rglob("*")), "X26_CHAIN_FOLDER")
    return c.digest({str(p.relative_to(folder)): c.file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()})


def _chain(root):
    """The deployed v24 chain: records sealed, each linked to the one below, every file digested."""
    out, previous = {}, None
    for model, path in CHAIN:
        location = path(root)
        record = c.sealed(c.read(location), "release_sha")
        c.require(
            record["model"] == model
            and record["period"] == TRAINED_PERIOD
            and (previous is None or (record["parent_model"] == previous["model"]
                                      and record["parent_release_sha"] == previous["release_sha"]
                                      and record["base_release_sha"] == previous["base_release_sha"]
                                      and record["turf_foundation_sha"] == previous["turf_foundation_sha"])),
            "X26_CHAIN_LINK",
        )
        out[model] = {"release_sha": record["release_sha"], "folder_sha": _folder_digest(location.parent)}
        previous = record
    c.require(previous["release_sha"] == V24_RELEASE_SHA, "X26_CHAIN_TOP")
    bottom = c.sealed(c.read(CHAIN[0][1](root)), "release_sha")
    return out, bottom, previous


def _evidence(path):
    c.require(c.file_sha(path) == EVIDENCE_PINS["file_sha256"], "X26_EVIDENCE_FILE")
    report = c.sealed(c.read(path), "report_sha")
    c.require(
        report["report_sha"] == EVIDENCE_PINS["report_sha"]
        and report["protocol_sha"] == EVIDENCE_PINS["protocol_sha"]
        and report["route"] == EVIDENCE_PINS["route"]
        and report["serving_changed"] is False,
        "X26_EVIDENCE",
    )
    return dict(EVIDENCE_PINS)


def _turf(folder, top):
    manifest, _, extension = turf_extension.verify_extension(folder)
    c.require(
        manifest["release_sha"] == top["turf_foundation_sha"] == extension["base_release_sha"]
        and extension["refitted"] is False
        and extension["trained_period"] == manifest["period"]
        and extension["valid_from"] <= VALID_FROM and VALID_UNTIL <= extension["valid_until"],
        "X26_TURF_EXTENSION",
    )
    return manifest, extension


def _lifts():
    return [
        {"module": module.__name__, "function": name, "replacements": len(replacements),
         "source_sha": c.digest(lifted_source(module, name, replacements))}
        for module, name, replacements in LIFTS
    ]


def prepare(root, output, parent, *, turf_dir):
    """Copy the verified turf extension and the J4 evidence into one folder and seal an inactive manifest."""
    root = Path(root).resolve()
    chain, bottom, top = _chain(root)
    manifest, sources, extension = turf_extension.verify_extension(Path(turf_dir).resolve())
    store = ArtifactStore(Path(output).resolve())
    for relative, source in sources.items():
        store.write_bytes(f"turf/{relative}", source.read_bytes())
    for name in ("manifest.json", "extension.json", turf_extension.EVIDENCE_FILE):
        store.write_bytes(f"turf/{name}", (Path(turf_dir) / name).read_bytes())
    store.write_bytes(EVIDENCE_FILE, EVIDENCE_SOURCE.read_bytes())
    _turf(store.root / "turf", top)
    record = c.seal(
        {
            "schema": SCHEMA,
            "model": MODEL,
            "parent_model": routes.TURF_CLOCK_PROFILE_MODEL,
            "parent_release_sha": parent["release_sha"],
            "base_release_sha": parent["base_release_sha"],
            "extended_model": routes.FLAT_EXPOSURE_SPECIALIST_MODEL,
            "chain": chain,
            "trained_period": TRAINED_PERIOD,
            "valid_window": [VALID_FROM, VALID_UNTIL],
            "turf_foundation_sha": manifest["release_sha"],
            "turf_extension_sha": extension["extension_sha"],
            "evidence": _evidence(store.root / EVIDENCE_FILE),
            "decision": DECISION,
            "lifts": _lifts(),
            "component_position": COMPONENT_POSITION,
            "target_market_prices_used": False,
            "code_sha": _code_sha(),
        },
        "release_sha",
    )
    c.require(bottom["parent_release_sha"] == parent["release_sha"], "X26_PARENT_V16")
    path = store.write_json("manifest.json", record)
    load(root, record, parent, folder=path.parent)
    return path


def load(root, selected, parent, *, folder=None):
    """Verify a staged or installed X26 folder against the deployed chain; return the record and the folder."""
    root = Path(root).resolve()
    folder = release_path(root).parent if folder is None else Path(folder).resolve()
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    chain, bottom, top = _chain(root)
    manifest, extension = _turf(folder / "turf", top)
    c.require(
        set(record) == {
            "schema", "model", "parent_model", "parent_release_sha", "base_release_sha", "extended_model", "chain",
            "trained_period", "valid_window", "turf_foundation_sha", "turf_extension_sha", "evidence", "decision",
            "lifts", "component_position", "target_market_prices_used", "code_sha", "release_sha",
        }
        and record["schema"] == SCHEMA
        and selected["release_sha"] == record["release_sha"]
        and record["model"] == MODEL
        and parent["model_version"] == record["parent_model"] == routes.TURF_CLOCK_PROFILE_MODEL
        and parent["release_sha"] == record["parent_release_sha"] == bottom["parent_release_sha"]
        and parent["base_release_sha"] == record["base_release_sha"] == top["base_release_sha"]
        and record["extended_model"] == top["model"]
        and record["chain"] == chain
        and record["trained_period"] == TRAINED_PERIOD
        and record["valid_window"] == [VALID_FROM, VALID_UNTIL]
        and record["turf_foundation_sha"] == manifest["release_sha"]
        and record["turf_extension_sha"] == extension["extension_sha"]
        and record["evidence"] == _evidence(folder / EVIDENCE_FILE)
        and record["decision"] == DECISION
        and record["lifts"] == _lifts()
        and record["component_position"] == COMPONENT_POSITION
        and record["target_market_prices_used"] is False
        and record["code_sha"] == _code_sha(),
        "X26_RELEASE_BINDING",
    )
    return record, folder


@contextlib.contextmanager
def lifted(root, folder):
    """Inside: the four date refusals of the v24 chain end at VALID_UNTIL; the turf goes through the extension."""
    v17_turf = (routes.flat_annual_release_path(Path(root)).parent / "turf").resolve()
    turf_folder = Path(folder).resolve() / "turf"

    def turf_predict(root, day, cutoff, feature_rows, form, incumbent, *, release_dir=None, history_receipts=()):
        c.require(release_dir is not None and Path(release_dir).resolve() == v17_turf, "X26_TURF_CALLER")
        return turf_extension.predict(
            root, day, cutoff, feature_rows, form, incumbent,
            release_dir=turf_folder, history_receipts=history_receipts,
        )

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(turf_runtime, "predict", turf_predict))
        for module, name, replacements in LIFTS:
            stack.enter_context(patch.object(module, name, lifted_function(module, name, replacements)))
        yield


def predict(root, release, day, cutoff, rows, form, incumbent, *, history_receipts, ukc_member, bac_member,
            form_archive_sha, folder):
    """v24's foundation over the extension window: the deployed chain with only its date refusals lifted."""
    root, folder = Path(root).resolve(), Path(folder).resolve()
    top = c.sealed(c.read(routes.flat_exposure_specialist_release_path(root)), "release_sha")
    c.require(
        c.sealed(c.read(folder / "manifest.json"), "release_sha") == release
        and release["valid_window"][0] <= day.isoformat() < release["valid_window"][1]
        and top["release_sha"] == release["chain"][routes.FLAT_EXPOSURE_SPECIALIST_MODEL]["release_sha"],
        "X26_PREDICT_RELEASE_OR_WINDOW",
    )
    with lifted(root, folder):
        values, proof = v24.predict(
            root, top, day, cutoff, rows, form, incumbent, history_receipts=history_receipts,
            ukc_member=ukc_member, bac_member=bac_member, form_archive_sha=form_archive_sha,
        )
    return values, c.seal(
        {"extended_v24": proof, "release_sha": release["release_sha"], "valid_window": release["valid_window"],
         "target_market_prices_used": False},
        "foundation_sha",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--turf", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    now = __import__("datetime").datetime.now(routes.JST)
    parent = routes.turf_clock_profile_activation(c.ROOT, now=now)
    c.require(parent is not None, "X26_PARENT_V16_NOT_ACTIVE")
    print(prepare(c.ROOT, args.output, parent, turf_dir=args.turf))


if __name__ == "__main__":
    main()
