"""2027 年前半も今の本番(平地 v29〜v33・障害 v8/v9)を使うための延長(2026-12-22・本番には未結線)。

今の登録は 2026-07 起点で、12-31 で切れる。係数は学び直さず、7 月版をそのまま 2027-01-01〜06-30 に使う。
過去の 5 つの半期で、延長は土台の v24 より 3 つの指標とも良く、学び直しとはほぼ同じだった(extension_check)。

- 7 月版の配布物・採用記録は変えない。2027-01-01 の置き場に、7 月版の sha を名指しした延長の記録だけを置く。
  係数の学習の起点は 2026-07-01 と書いたままにする(延長だと分かる)。
- 平地の親は X26(v24 の延長・spec 221 §17)。障害の v8 は同じ配布物のまま、使える終わりだけを延ばす。
- 計算は各段の本番の関数。`extended` の中だけ、読み込み(`load`)を「延長の記録を調べ、7 月版を 7 月版の検査で読む」に替える。
- ダート(v30)は、7 日前までの自分の予測の誤差と過去走を使う。7 月版の記録は 12-20 までなので、
  その後の開催日の分は、本番が保存した v30 の予測の入力の記録(`dirt_rolling.unsettled`)から足す。着順は
  これまでどおり確定版だけから付く。

2026-12-31 以前の日には、`extended` は何もしない。

    live/.venv/bin/python -m scripts.stable_rollover2027.chain_extension prepare --x26 artifacts/stable-rollover221/x26-staging-v1 --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

from horseracing_eval import stable_forecast as s
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

ROOT = c.ROOT
SCHEMA = "stable-rollover2027-chain-extension-v1"
FROM, UNTIL = "2027-01-01", "2027-07-01"
TRAINED, TRAINED_UNTIL = "2026-07-01", "2027-01-01"
TRAINED_DAY = dt.date(2026, 12, 31)  # a day of the July half: the July releases are checked as of this day
X26 = "jrdb-stable-pl-flat-extended-2027h1-v26"
EVIDENCE = ROOT / "artifacts/stable-rollover2027/extension-check-v1/report.json"
EVIDENCE_SHA = "10606c0e7011c3501e1568103ec4f006b3d369205982659a68a401ca337cbda9"
BIND = ("anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha", "release_sha")
FIELDS = {"schema", "model", "anchor", "valid_until", "parent_model", "parent_release_sha", "base_release_sha",
          "trained_anchor", "trained_release_sha", "refitted", "evidence_sha", "target_market_prices_used", "code_sha",
          "release_sha"}
CODE = ("scripts/stable_rollover2027/chain_extension.py",)


def layers():
    """(model, path of its files, runtime module), bottom to top; the flat chain, then the obstacle layer."""
    from scripts.dirt_exact import runtime as v33
    from scripts.dirt_podium import runtime as v32
    from scripts.dirt_rolling import runtime as v30
    from scripts.hurdle_rolling import runtime as v9
    from scripts.turf_podium import runtime as v31
    from scripts.turf_rolling import runtime as v29

    return (
        (s.TURF_ROLLING_MODEL, s.turf_rolling_path, v29),
        (s.DIRT_ROLLING_MODEL, s.dirt_rolling_path, v30),
        (s.TURF_PODIUM_MODEL, s.turf_podium_path, v31),
        (s.DIRT_PODIUM_MODEL, s.dirt_podium_path, v32),
        (s.DIRT_EXACT_MODEL, s.dirt_exact_path, v33),
        (s.OBSTACLE_FIELD_MODEL, s.obstacle_field_path, v9),
    )


def _code_sha():
    return {p: c.file_sha(ROOT / p) for p in CODE}


def _evidence():
    report = c.sealed(c.read(EVIDENCE), "report_sha")
    c.require(report["report_sha"] == EVIDENCE_SHA and report["passed"] is True, "EXTENSION_EVIDENCE")
    return EVIDENCE_SHA


def trained(root, path):
    """The July release of one layer: (folder, manifest, active record)."""
    folder = path(root, TRAINED_DAY, "manifest").parent
    c.require(folder.name == TRAINED, "EXTENSION_TRAINED_FOLDER")
    return (folder, c.sealed(c.read(folder / "manifest.json"), "release_sha"),
            c.sealed(c.read(folder / "active.json"), "active_sha"))


def records(root, x26_record):
    """The extension's manifests, each naming the July release it reuses and its 2027 parent."""
    out, parent = {}, (X26, x26_record["release_sha"], x26_record["base_release_sha"])
    evidence = _evidence()
    for model, path, _ in layers():
        _, july, _ = trained(root, path)
        obstacle = model == s.OBSTACLE_FIELD_MODEL
        if obstacle:  # v8 itself is reused, so its release stays the parent
            parent = (july["parent_model"], july["parent_release_sha"], july["base_release_sha"])
        c.require(july["model"] == model and july["valid_until"] == TRAINED_UNTIL and july["base_release_sha"] == parent[2],
                  f"EXTENSION_TRAINED_RELEASE {model}")
        record = c.seal({
            "schema": SCHEMA, "model": model, "anchor": FROM, "valid_until": UNTIL, "parent_model": parent[0],
            "parent_release_sha": parent[1], "base_release_sha": parent[2], "trained_anchor": TRAINED,
            "trained_release_sha": july["release_sha"], "refitted": False, "evidence_sha": evidence,
            "target_market_prices_used": False, "code_sha": _code_sha(),
            **({"track_code": july["track_code"], "model_year": july["model_year"]} if obstacle else {}),
        }, "release_sha")
        out[model] = record
        parent = (model, record["release_sha"], record["base_release_sha"])
    return out


def prepare(output, *, x26, root=ROOT):
    """Stage the X26 bundle and the six extension records in one folder (nothing is activated)."""
    from scripts.stable_rollover221 import v24_extension

    output, x26 = Path(output).resolve(), Path(x26).resolve()
    c.require(not output.exists(), "EXTENSION_OUTPUT_EXISTS")
    stock = s.turf_clock_profile_activation(root, now=dt.datetime.now(dt.UTC))
    x26_record, _ = v24_extension.load(root, c.sealed(c.read(x26 / "manifest.json"), "release_sha"), stock, folder=x26)
    c.require(x26_record["model"] == X26 and x26_record["valid_window"][0] <= FROM and x26_record["valid_window"][1] == UNTIL, "EXTENSION_X26")
    store = ArtifactStore(output)
    for path in sorted(p for p in x26.rglob("*") if p.is_file()):
        store.write_bytes(f"{X26}/{path.relative_to(x26)}", path.read_bytes())
    for model, record in records(root, x26_record).items():
        store.write_json(f"{model}/manifest.json", record)
    return output


def marker(record, effective, now, *, model=None, anchor=None, valid_until=None, **fields):
    """A dated activation in the form `_rolling_for` reads."""
    value = {
        "model_version": model or record["model"], "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        "anchor": anchor or record["anchor"], "valid_until": valid_until or record["valid_until"],
        **{k: record[k] for k in ("parent_model", "parent_release_sha", "base_release_sha", "release_sha")},
        **fields,
    }
    c.require(now.astimezone(s.JST).date() < effective and value["anchor"] <= effective.isoformat() < value["valid_until"],
              "EXTENSION_EFFECTIVE_DATE")
    return c.seal(value, "active_sha")


# ---------------------------------------------------------------- serving
def _verified(folder, active, model, july):
    record = c.sealed(c.read(folder / "manifest.json"), "release_sha")
    extra = {"track_code", "model_year"} if model == s.OBSTACLE_FIELD_MODEL else set()
    c.require(
        set(record) == FIELDS | extra and record["schema"] == SCHEMA and record["model"] == model
        and all(record[k] == active[k] for k in BIND) and record["anchor"] == FROM and record["valid_until"] == UNTIL
        and record["trained_anchor"] == TRAINED and record["trained_release_sha"] == july["release_sha"]
        and july["model"] == model and record["base_release_sha"] == july["base_release_sha"]
        and record["refitted"] is False and record["evidence_sha"] == EVIDENCE_SHA
        and record["target_market_prices_used"] is False and record["code_sha"] == _code_sha(),
        "EXTENSION_BINDING",
    )
    return record


def recorded_errors(root, after, day):
    """v30's own pre-race dirt values for every race day in (after, day): {date: rows}, from the inputs each saved
    forecast names. Only the forecasts are read here; the results are joined later from the formal files."""
    out, base = {}, s.artifact_root(root)
    for folder in sorted(p for p in base.glob("20*-*-*") if after < p.name < day.isoformat()):
        saved, rows, inputs = folder / s.DIRT_ROLLING_MODEL, [], {}
        date = dt.date.fromisoformat(folder.name)
        for path in sorted(saved.glob("*.json")) if saved.is_dir() else ():
            value = s.read_forecast(path, date, path.stem, now=dt.datetime.combine(date, dt.time(23, 59), s.JST))
            sha = value["input_sha"]
            if sha not in inputs:
                source = c.sealed(c.read(saved / "inputs" / f"{sha}.json"), "input_sha")
                c.require(source["input_sha"] == sha and source["release_sha"] == value["release_sha"], "EXTENSION_ERRORS_INPUT")
                inputs[sha] = {}
                for row in source["dirt_rolling"]["unsettled"]:
                    inputs[sha].setdefault(row["race_id"], []).append(row)
            mine = inputs[sha].get(path.stem, [])  # turf races have no rows here
            c.require(not mine or sorted(r["horse_id"] for r in mine) == sorted(h["horse_id"] for h in value["horses"]),
                      "EXTENSION_ERRORS_FIELD")
            rows.extend(mine)
        if rows:
            out[folder.name] = rows
    return out


@contextlib.contextmanager
def extended(root, day):
    """Inside, for a day of the extension: every layer reads its July release, and v8 serves until UNTIL."""
    if not FROM <= day.isoformat() < UNTIL:
        yield
        return
    from scripts.jrdb_archive200 import stable_obstacle_halfyear_release as v8

    def loader(model, path, original):
        def load(folder, active, asked):
            c.require(asked == day and Path(folder) == path(root, day, "manifest").parent, "EXTENSION_LOAD_DAY")
            source, july, july_active = trained(root, path)
            _verified(Path(folder), active, model, july)
            loaded = original(source, july_active, TRAINED_DAY)
            if model != s.DIRT_ROLLING_MODEL:
                return loaded
            fit, history, pending = loaded
            last = max([history.race_date.max(), *pending])
            return fit, history, {**pending, **recorded_errors(root, last, day)}
        return load

    def scope(release, rows, asked, cutoff, *, original=v8._scope):
        c.require(release["period"]["next_anchor"] == TRAINED_UNTIL, "EXTENSION_OBSTACLE_PERIOD")
        return original({**release, "period": {**release["period"], "next_anchor": UNTIL}}, rows, asked, cutoff)

    with contextlib.ExitStack() as stack:
        for model, path, runtime in layers():
            stack.enter_context(patch.object(runtime, "load", loader(model, path, runtime.load)))
        stack.enter_context(patch.object(v8, "_scope", scope))
        yield


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--x26", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    out = prepare(args.output, x26=args.x26)
    print(json.dumps({p.parent.name: c.read(p)["release_sha"] for p in sorted(out.glob("*/manifest.json"))}, indent=1))


if __name__ == "__main__":
    main()
