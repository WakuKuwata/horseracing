"""219 第 2 段 b の G3: 見ていない期間(2026-11-09〜12-27)で、2027 年版が 2026 年版より明らかに悪くないかを見る。

役割は故障の検出(採否の検定ではない・spec §15.5)。3 段に分け、着順を読むのは最後の段だけ。

    predict   着順を読まない。期間の各開催日について、確定した受領のある各レースの最後の受領(発走に一番近い最終の予測)を、
              その受領が計算したときの有効化文書の写し(model-config.snapshot.json)で読み込み、同じ入力・同じ時計で
              2026 年版と 2027 年版の最終の合成予測を作る(第 1 段の probe と同じ作り直し)。コードの固定の照合だけは外す
              (当時のコードの sha を固定しているため。読み込みと予測は今のコード)。2026 年版が当時の保存値と一致したかを記録する。
              2027 年版は、学び直した 9 ヘッドだけを一覧のものに替え、ほかのヘッド(204 の長期など)はその日のまま。
    protocol  見る前に固定する手順のファイルを書く(一覧の annual_sha・期間・止める規則・指標・採点のコードの sha)。
              台帳(docs/validation-ledger)への登録は利用者の確認を取ってから、結果を見る前に行う。
    score     台帳に登録した手順でだけ動く。着順を DB から読むだけで読み、レースごとの差(2027 年版 − 2026 年版)を
              開催日ブロックのブートストラップで区間にし、complete.py が読む結果(ANNUAL219_G3_V1)を書く。

  live/.venv/bin/python -m scripts.rollover219.annual.g3 predict --manifest <annual-2027.json> --out <dir> [--day YYYY-MM-DD ...]
  live/.venv/bin/python -m scripts.rollover219.annual.g3 protocol --manifest <annual-2027.json>
  live/.venv/bin/python -m scripts.rollover219.annual.g3 score --predictions <dir> --out <result.json>
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
from pathlib import Path

from scripts.rollover219.annual import complete as K
from scripts.rollover219.annual import manifest as M

ROOT = M.ROOT
SERVICE_ROOT = ROOT / "artifacts/source-exclusive180/service"
PROFILE = ROOT / "artifacts/source-exclusive180/private/operations.env"
PROTOCOL_PATH = ROOT / "specs/219-rollover-2027-place-heads/g3-protocol.json"
LEDGER_ENTRY = "219-g3-annual2027"
INDEX_KIND = "ANNUAL219_G3_PREDICTIONS_V1"
DAY_KIND = "ANNUAL219_G3_DAY_V1"
#: The heads stage 2b retrains; every other head of the day's activation stays as it was.
RETRAINED = ("win77", "win100", "top2", "top3", "win112", "win128", "winCLR", "winSK", "winSK204Annual15")
VERSIONS = ("2026", "2027")
COLUMNS = ("p_raw", "p_top2_raw", "p_top3_raw")
CLIP = 1e-6
BOOTSTRAP = 10000
SEED = 20261228
METRICS = {
    "winner_nll": "-log(p_raw[winner] / sum(p_raw)) per race",
    "top2_bce": "mean over the race's horses of the log loss of p_top2_raw (clipped to [1e-6, 1-1e-6]) against finished in 1-2",
    "top3_bce": "the same for p_top3_raw against finished in 1-3",
    "difference": "per race: 2027 minus 2026 (positive = 2027 worse); point = mean over races",
    "interval": "95% percentile interval of the race-weighted mean, resampling meeting days with replacement",
}
ELIGIBILITY = [
    "a race of the window with a committed receipt; its last committed receipt by completion time",
    "both versions predicted it; every predicted horse has a result (finished, stopped or disqualified)",
    "exactly one finished horse is first",
    "top2/top3: only races where both versions have that head for every horse (paired). top2 fails the 2026"
    " quality check and is hidden by both versions, so its unshown values (the top-2 head averaged on the rows"
    " the top-3 head gets) are compared. Both are descriptive.",
]


def code_sha():
    return M.sha(Path(__file__))


def _seal(doc, key):
    body = {k: v for k, v in doc.items() if k != key}
    return {**body, key: M.digest(body)}


def _sealed(doc, key):
    K.require(doc.get(key) == M.digest({k: v for k, v in doc.items() if k != key}), f"ANNUAL_G3_{key.upper()}")
    return doc


# --- predict (no outcome is read) -------------------------------------------------------------------


def served_days(window=K.WINDOW):
    days = []
    for folder in sorted(SERVICE_ROOT.glob("20??-??-??")):
        if window["from"] <= folder.name <= window["through"] and any(
            folder.glob("*/prediction-*/compute-receipt.committed.json")
        ):
            days.append(folder.name)
    return days


def final_receipts(day):
    """Each race's last committed receipt of ``day``, by its completion time."""
    from scripts.jrdb_morning184 import common as C

    found = {}
    for path in sorted((SERVICE_ROOT / day).glob("*/prediction-*/compute-receipt.json")):
        if not path.with_name("compute-receipt.committed.json").is_file():
            continue
        receipt = C.read(path)
        at = (receipt["prediction_audit"]["completed_at"], str(path))
        if receipt["race_id"] not in found or at > found[receipt["race_id"]][0]:
            found[receipt["race_id"]] = (at, path, receipt)
    return [found[r][1:] for r in sorted(found)]


def load_annual(manifest_path, activation):
    from horseracing_training.annual219 import serving

    pending, problems = M.check(manifest_path)
    K.require(not problems, "ANNUAL_MANIFEST_NOT_VALID")
    _doc, heads, binding = serving.load_annual_heads(
        manifest_path, expected_annual_sha=pending["annual_sha"], activation=activation
    )
    return pending, heads, binding


def annual_production(base, heads, binding):
    """The day's 2026 production with the retrained heads replaced by the 2027 ones."""
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.source_exclusive180.production import NativeProduction

    replaced = {h: heads[h] for h in RETRAINED if h in base.heads}
    K.require(set(replaced) >= set(RETRAINED) - {"winSK204Annual15"}, "ANNUAL_G3_HEADS_MISSING")
    lists = ("completed_receipt_shas", "model_manifest_shas", "model_shas")
    new = {k: v for k, v in base.binding.items() if k != "binding_sha"}
    for key in lists:
        new[key] = {**base.binding[key], **{h: binding[key][h] for h in replaced}}
    new.update(model_vintage=binding["model_vintage"], annual_sha=binding["annual_sha"])
    new["binding_sha"] = identity_sha(new)
    return NativeProduction(base.registration, base.quality, base.activation, {**base.heads, **replaced}, new)


def _unshown_top2(production, store):
    """predict_native's head average, also averaging the top-2 head on the rows it gives the top-3 head.

    top2 fails the 2026 quality check (both versions inherit it), so predict_native hides it in every race;
    G3 still compares its raw values on exactly the rows the shown heads use. Nothing shown changes.
    """
    from horseracing_training.source_exclusive180 import production as P

    original = P._mean

    def mean(seeds, rows):
        values = original(seeds, rows)
        if seeds is production.heads.get("top3") and "top2" in production.heads:
            top2 = original(production.heads["top2"], rows)
            store.update({int(n): float(v) for n, v in zip(rows["horse_number"], top2, strict=True)})
        return values

    return original, mean


def _values(out):
    return {int(k): [None if v == "None" else float(v) for v in row] for k, row in out["values"].items()}


def predict_day(day, annual, *, policy):
    """One day: every race's final receipt predicted again by both versions. Nothing is written."""
    from scripts.jrdb_morning184 import common as C
    from scripts.rollover219 import release as Z
    from scripts.source_exclusive180 import service

    _pending, heads, binding = annual
    noon = dt.datetime.combine(dt.date.fromisoformat(day), dt.time(12), Z.JST)
    races = []
    for path, receipt in final_receipts(day):
        record = {
            "race_id": receipt["race_id"],
            "receipt": str(path.relative_to(SERVICE_ROOT)),
            "receipt_sha": C.file_sha(path),
            "served_head": receipt["prediction_audit"]["head"],
            "horses": {int(r["horse_number"]): str(r["horse_id"]) for r in receipt["predictions"]},
        }
        try:
            snapshot = Path(receipt["model_config_snapshot_path"])
            K.require(C.file_sha(snapshot) == receipt["model_config_file_sha"], "ANNUAL_G3_SNAPSHOT_CHANGED")
            # each receipt has its own snapshot; one runtime at a time keeps the memory flat
            runtime = service.load_runtime(snapshot, day=dt.date.fromisoformat(day), policy=policy, clock=lambda: noon)
            versions = {
                "2026": runtime,
                "2027": {**runtime, "production": annual_production(runtime["production"], heads, binding)},
            }
            for name, value in versions.items():
                from horseracing_training.source_exclusive180 import production as P

                top2 = {}
                original, P._mean = _unshown_top2(value["production"], top2)
                try:
                    out = Z._predict_again(value, policy, dt.date.fromisoformat(day), path, receipt)
                finally:
                    P._mean = original
                record[name] = {
                    "head": out["head"],
                    "hidden_heads": out["hidden_heads"],
                    "identical_to_served": out["identical_to_served"],
                    "prediction_rows_sha": out["prediction_rows_sha"],
                    "values": _values(out),
                    "top2_unshown": {str(n): v for n, v in sorted(top2.items())} if "top2" in out["hidden_heads"] else None,
                }
        except Exception as error:  # recorded per race; scoring excludes it and says why
            record["refused"] = f"{type(error).__name__}: {str(error)[:200]}"
        races.append(record)
        runtime = versions = None
        gc.collect()
    return _seal({"kind": DAY_KIND, "day": day, "races": races}, "day_sha")


def predict(out, *, manifest_path, days=None):
    """Write one file per day and an index. Code pins are not checked (see the module doc)."""
    from horseracing_eval import source_exclusive180 as contract
    from horseracing_training.source_exclusive180 import production as P

    from scripts.rollover219 import release as Z

    out = Path(out).absolute()
    out.mkdir(parents=True, exist_ok=True)
    P._code_pins = lambda activation: None
    activation = json.loads((ROOT / "config/source-exclusive-model180.json").read_bytes())
    annual = load_annual(manifest_path, activation)
    policy = contract.load_policy(Z.R.POLICY)
    days = days or served_days()
    files = {}
    for day in days:
        path = out / f"day-{day}.json"
        if not path.exists():
            path.write_text(json.dumps(predict_day(day, annual, policy=policy), ensure_ascii=False, sort_keys=True) + "\n")
        files[day] = {"path": str(path), "file_sha": M.sha(path)}
    index = _seal(
        {
            "kind": INDEX_KIND,
            "manifest": {"path": M.rel(manifest_path), "file_sha": M.sha(manifest_path), "annual_sha": annual[0]["annual_sha"]},
            "window": K.WINDOW,
            "days": files,
            "code_sha": code_sha(),
            "code_pins_checked": False,
            "outcomes_read": False,
            "written_at": dt.datetime.now(dt.UTC).isoformat(),
        },
        "index_sha",
    )
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return index


# --- the protocol -----------------------------------------------------------------------------------


def protocol(manifest_path, path=PROTOCOL_PATH):
    pending, problems = M.check(manifest_path)
    K.require(not problems and pending["status"] == "PENDING_G3", "ANNUAL_MANIFEST_NOT_PENDING")
    doc = {
        "kind": K.PROTOCOL_KIND,
        "ledger_entry": LEDGER_ENTRY,
        "manifest_annual_sha": pending["annual_sha"],
        "window": K.WINDOW,
        "baseline": "2026",
        "candidate": str(pending["serving_year"]),
        "stop_rule": K.STOP_RULE,
        "role": "failure detection only: anything but the stop rule switches; the size of any improvement is descriptive",
        "eligibility": ELIGIBILITY,
        "metrics": METRICS,
        "bootstrap": {"resamples": BOOTSTRAP, "seed": SEED, "unit": "meeting day"},
        "retrained_heads": list(RETRAINED),
        "predictions": "g3.py predict: each race's final committed receipt and its activation snapshot; code pins not checked",
        "scorer_code_sha": code_sha(),
    }
    K.require(not Path(path).exists(), "ANNUAL_G3_PROTOCOL_EXISTS")
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return doc


def _registered_protocol(path, ledger_path, today):
    doc, sha = K._read(path)
    entry = K._ledger_entry(doc.get("ledger_entry"), ledger_path)
    K.require(
        entry.get("frozen_before_scoring") is True
        and entry.get("protocol") == {"path": M.rel(path), "sha": sha}
        and dt.date.fromisoformat(entry["recorded"]) <= today,
        "ANNUAL_G3_NOT_PREREGISTERED",
    )
    K.require(doc.get("scorer_code_sha") == code_sha(), "ANNUAL_G3_SCORER_CHANGED")
    return doc


# --- score (reads outcomes) -------------------------------------------------------------------------


def outcomes(race_ids):
    """{race_id: {horse_id: (result_status, finish_order)}} from the database, read-only."""
    from horseracing_db.models.core import RaceResult
    from sqlalchemy import select

    from scripts.source_exclusive180 import manual, service

    profile = manual.read_profile(PROFILE)
    found = {}
    with service.bound_session(profile, read_only=True) as session:
        rows = session.execute(
            select(RaceResult.race_id, RaceResult.horse_id, RaceResult.result_status, RaceResult.finish_order)
            .where(RaceResult.race_id.in_(sorted(race_ids)))
        ).all()
    for race_id, horse_id, status, order in rows:
        found.setdefault(str(race_id), {})[str(horse_id)] = (str(status), order)
    return found


def _bce(p, y):
    p = min(max(p, CLIP), 1 - CLIP)
    return -(math.log(p) if y else math.log(1 - p))


def race_scores(record, results):
    """{target: (2026, 2027)} for the targets this race counts in, or an exclusion reason."""
    if "refused" in record:
        return "PREDICTION_REFUSED"
    horses = {int(n): h for n, h in record["horses"].items()}
    got = results.get(record["race_id"], {})
    status = {n: got.get(h) for n, h in horses.items()}
    if any(s is None or s[0] not in ("finished", "stopped", "disqualified") for s in status.values()):
        return "RESULT_INCOMPLETE"
    first = [n for n, s in status.items() if s[0] == "finished" and s[1] == 1]
    if len(first) != 1:
        return "NOT_ONE_WINNER"
    scores = {}
    values = {v: {int(n): list(row) for n, row in record[v]["values"].items()} for v in VERSIONS}
    for v in VERSIONS:  # a hidden top-2 is compared on its unshown values (see _unshown_top2)
        unshown = record[v].get("top2_unshown") or {}
        for n, row in values[v].items():
            if row[1] is None and str(n) in unshown:
                row[1] = unshown[str(n)]
    if any(set(values[v]) != set(status) for v in VERSIONS):
        return "FIELD_DIFFERS"
    win = []
    for v in VERSIONS:
        total = sum(row[0] for row in values[v].values())
        win.append(-math.log(values[v][first[0]][0] / total))
    scores["winner_nll"] = tuple(win)
    for target, column, cut in (("top2_bce", 1, 2), ("top3_bce", 2, 3)):
        if all(row[column] is not None for v in VERSIONS for row in values[v].values()):
            y = {n: s[0] == "finished" and s[1] is not None and s[1] <= cut for n, s in status.items()}
            scores[target] = tuple(
                sum(_bce(values[v][n][column], y[n]) for n in status) / len(status) for v in VERSIONS
            )
    return scores


def interval(by_day):
    """by_day: {day: [differences]}. Race-weighted mean and its day-block bootstrap interval."""
    import numpy as np

    days = sorted(d for d in by_day if by_day[d])
    sums = np.array([sum(by_day[d]) for d in days])
    counts = np.array([len(by_day[d]) for d in days])
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(days), size=(BOOTSTRAP, len(days)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"point": point, "ci95_low": float(min(low, point)), "ci95_high": float(max(high, point))}


def score(
    predictions, out, *, protocol_path=PROTOCOL_PATH, ledger_path=K.LEDGER, now=None, read_outcomes=outcomes
):
    now = now or dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    today = now.date()
    proto = _registered_protocol(protocol_path, ledger_path, today)  # before any outcome is read
    out = Path(out)
    K.require(not out.exists(), "ANNUAL_G3_RESULT_EXISTS")
    index = _sealed(json.loads((Path(predictions) / "index.json").read_bytes()), "index_sha")
    K.require(
        index["kind"] == INDEX_KIND and index["manifest"]["annual_sha"] == proto["manifest_annual_sha"]
        and index["window"] == proto["window"] and set(index["days"]) == set(served_days(proto["window"])),
        "ANNUAL_G3_PREDICTIONS_INCOMPLETE",
    )
    K.require(index.get("code_sha") == proto["scorer_code_sha"], "ANNUAL_G3_PREDICTIONS_NOT_FROM_FROZEN_CODE")
    records = {}
    for day, ref in sorted(index["days"].items()):
        K.require(M.sha(ref["path"]) == ref["file_sha"], "ANNUAL_G3_PREDICTIONS_CHANGED")
        records[day] = _sealed(json.loads(Path(ref["path"]).read_bytes()), "day_sha")["races"]
    results = read_outcomes({r["race_id"] for races in records.values() for r in races})
    by_target = {t: {} for t in K.TARGETS}
    excluded, identical, counted = {}, 0, 0
    for day, races in records.items():
        for record in races:
            scores = race_scores(record, results)
            if isinstance(scores, str):
                excluded[scores] = excluded.get(scores, 0) + 1
                continue
            counted += 1
            identical += bool(record["2026"]["identical_to_served"])
            for target, (base, candidate) in scores.items():
                by_target[target].setdefault(day, []).append(candidate - base)
    K.require(all(by_target[t] for t in K.TARGETS), "ANNUAL_G3_TARGET_EMPTY")
    differences = {t: interval(by_target[t]) for t in K.TARGETS}
    result = {
        "kind": K.RESULT_KIND,
        "manifest_annual_sha": proto["manifest_annual_sha"],
        "window": proto["window"],
        "baseline": "2026",
        "candidate": proto["candidate"],
        "ledger_entry": proto["ledger_entry"],
        "meeting_days": len([d for d in records if by_target["winner_nll"].get(d)]),
        "races": counted,
        "races_by_target": {t: sum(len(v) for v in by_target[t].values()) for t in K.TARGETS},
        "excluded": dict(sorted(excluded.items())),
        "identical_to_served_2026": identical,
        "differences": differences,
        "stop_rule": K.STOP_RULE,
        "stops": None,
        "predictions_index_sha": index["index_sha"],
        "computed_at": now.isoformat(),
    }
    result["stops"] = K.stops(result)
    result = _seal(result, "result_sha")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--day", action="append")
    b = sub.add_parser("protocol")
    b.add_argument("--manifest", type=Path, required=True)
    c = sub.add_parser("score")
    c.add_argument("--predictions", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "predict":
        index = predict(args.out, manifest_path=args.manifest, days=args.day)
        summary = {"days": list(index["days"]), "index_sha": index["index_sha"]}
    elif args.cmd == "protocol":
        doc = protocol(args.manifest)
        summary = {"path": str(PROTOCOL_PATH), "file_sha": M.sha(PROTOCOL_PATH), "scorer_code_sha": doc["scorer_code_sha"]}
    else:
        result = score(args.predictions, args.out)
        summary = {k: result[k] for k in ("races", "excluded", "differences", "stops", "result_sha")}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
