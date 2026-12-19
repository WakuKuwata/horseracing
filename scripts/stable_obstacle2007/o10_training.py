"""225: O10 の土台(障害の土台 75 列 + K 57 列)を学習する(本番には触らない・2026-12-19)。

O9 と同じ学習(`stable_production_training.train(day, output, packet)` の出力)を土台にする。同じ束・同じ期間・
同じ作り方で、列だけ K を足して `hurdle.training._model`(本番の関数)を呼ぶ。PARAMS は変えない。

- K:行の日の KYI から `sk_serving.k_rows`(朝の予測と同じ関数)で作る。2026-11-08 までは保存済みの KYI の原本、
  それより後は 221 の学習行と同じ選び方(`flat_rows.Archive._archived(day, "KYI")`)の KYI。
- T1:K を足さずに学習すると、土台にした学習(O9)の model.txt とバイト一致すること(行・期間・作り方が同じ証拠)。
- T2(`t2`):2026-07 起点で学習すると、開発で確かめた候補 `k` の 2026-07 の model とバイト一致すること。
- 証拠:第 1 段(confirm・2011〜14 年)と第 2 段(stage2・2019〜20 年)の封印つきの報告の sha を登録に結ぶ。

    live/.venv/bin/python -m scripts.stable_obstacle2007.o10_training train --base <O9 の学習の出力> --packet <束 inputs.json> --output <空>
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_loop_probe197 import common as C
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import sk_serving

from . import develop
from .develop import require

ROOT = develop.ROOT
KEYS = ["race_id", "horse_id"]
K_COLUMNS = list(sk_serving.K_FEATURES)
STAGE1 = {"report": ROOT / "artifacts/stable-obstacle2007/confirm/k-2011-2014-v1/report.json",
          "ledger": "confirm-stable-obstacle-2011-2014-k",
          "protocol_sha": "05f95add77bff74917fe6c1074df0b74e9b86e0ce4f4fbcfa53d10cd6b460aed"}
STAGE2 = {"report": ROOT / "artifacts/stable-obstacle2007/stage2/k-v1/report.json",
          "ledger": "stage2-obstacle-k-2019-2020",
          "protocol_sha": "a17af77ec51e471097ae6ee071d563bf6aa1f82dce3d977d54ce69fdefc18431"}
CODE = ("scripts/stable_obstacle2007/o10_training.py", "scripts/stable_base2007/sk_serving.py",
        "scripts/jrdb_loop_probe197/features_k.py", "scripts/jrdb_loop_probe197/common.py",
        "scripts/jrdb_archive200/stable_production_training.py")


def _sealed(path, field):
    doc = json.loads(Path(path).read_text())
    require(doc == seal({k: v for k, v in doc.items() if k != field}, field), f"O10_SEAL: {Path(path).name}")
    return doc


def evidence():
    """The two stage reports this release stands on (sealed, with the frozen protocols and verdicts)."""
    one, two = _sealed(STAGE1["report"], "report_sha"), _sealed(STAGE2["report"], "report_sha")
    require(one["protocol_sha"] == STAGE1["protocol_sha"] and one["candidate"] == "k"
            and one["result"]["verdict"] == "IMPROVES", "O10_STAGE1_EVIDENCE")
    require(two["protocol_sha"] == STAGE2["protocol_sha"] and two["candidate"] == "k"
            and two["verdict"] == "NO_HARM", "O10_STAGE2_EVIDENCE")
    return {"stage1": {"report_sha": one["report_sha"], "file_sha256": file_sha(STAGE1["report"]),
                       "ledger": STAGE1["ledger"], "protocol_sha": one["protocol_sha"]},
            "stage2": {"report_sha": two["report_sha"], "file_sha256": file_sha(STAGE2["report"]),
                       "ledger": STAGE2["ledger"], "protocol_sha": two["protocol_sha"]}}


def kyi_sources(days, *, archive=None):
    """{day: (bytes, receipt)}: stored originals up to C.WINDOW[1], the 221 archive's KYI member after it."""
    stored = {d.isoformat(): p for d, p in C.raw_days("KYI", start=min(days), end=min(max(days), C.WINDOW[1]))}
    out = {}
    for day in sorted(days):
        stamp = day.isoformat()
        if day <= C.WINDOW[1]:
            require(stamp in stored, f"O10_KYI_MISSING: {stamp}")
            raw = stored[stamp].read_bytes()
            out[stamp] = (raw, {"source": "stored original", "path": str(stored[stamp].relative_to(ROOT)),
                                "sha256": hashlib.sha256(raw).hexdigest()})
        else:
            require(archive is not None, f"O10_KYI_ARCHIVE_NEEDED: {stamp}")
            member = archive._archived(day, "KYI", optional=True)
            require(member is not None, f"O10_KYI_MISSING: {stamp}")
            out[stamp] = (member.raw, {"source": "221 archive member", "sha256": hashlib.sha256(member.raw).hexdigest()})
    return out


def k_table(rows, sources):
    """K (57 columns) for the rows, in their order; a row whose horse is not on that day's KYI stays empty."""
    parts = []
    for stamp, part in rows.groupby("race_date", sort=True):
        k = sk_serving.k_rows(sources[stamp][0], dt.date.fromisoformat(stamp))
        parts.append(k.astype({n: rows[n].dtype for n in KEYS}))
    k = pd.concat(parts, ignore_index=True)
    require(not k.duplicated(KEYS).any(), "O10_K_KEYS")
    out = rows[KEYS].reset_index(drop=True).merge(k, on=KEYS, how="left", validate="one_to_one")
    require(out[KEYS].equals(rows[KEYS].reset_index(drop=True)), "O10_K_ROWS")
    return out[K_COLUMNS]


def _with_k(frame, sources):
    return pd.concat([frame.reset_index(drop=True), k_table(frame, sources)], axis=1)


def _sha(model):
    return hashlib.sha256(model.model_to_string().encode()).hexdigest()


@contextlib.contextmanager
def _calendar(packet, rehearsal):
    """Rehearsals at an old anchor use the packet's own race days as the calendar (as `packet.parity`)."""
    if not rehearsal:
        yield
        return
    from scripts.stable_rollover221 import packet as packet221

    with patch.object(stp.rolling_history, "load_calendar", packet221._row_calendar(Path(packet))):
        yield


def _inputs(base, packet, rehearsal):
    base = Path(base).resolve()
    registration = _sealed(base / "registration.json", "registration_sha")
    report = _sealed(base / "report.json", "report_sha")
    require(report["registration_sha"] == registration["registration_sha"] and report["status"] == "candidate_trained",
            "O10_BASE_TRAINING")
    (registered,) = [p for p in registration["inputs"] if Path(p).name == "inputs.json"]
    packet = Path(packet).resolve()
    require(file_sha(packet) == registration["inputs"][registered], "O10_PACKET_NOT_THE_BASE_PACKET")
    config, rules, contract = registration["policy"], registration["period"], registration["contracts"]["obstacle"]
    require(config == stp.policy(), "O10_POLICY_CHANGED")
    with _calendar(packet, rehearsal):
        rows, through = stp._load_input_packet(packet, registration["contracts"], {}, rules)
    learn, tune = stp._split(rows["obstacle"], "obstacle", rules, config, through["obstacle"])
    return registration, report, contract, learn, tune


@threadpool_limits.wrap(limits=1)
def train(base, packet, output, *, rehearsal=False, archive=None, today=None):
    registration, report, contract, learn, tune = _inputs(base, packet, rehearsal)
    output = Path(output).resolve()
    require(not output.exists(), "O10_OUTPUT_EXISTS")
    proof = evidence()
    hurdle = stp.hurdle
    plain, _ = hurdle.training._model(learn, tune, contract["recipe"], contract["numeric"])
    base_model = Path(base).resolve() / "obstacle/model.txt"
    require(_sha(plain) == file_sha(base_model), "O10_T1_BASE_MODEL_NOT_REPRODUCED")
    days = {dt.date.fromisoformat(d) for d in pd.concat([learn.race_date, tune.race_date]).unique()}
    if archive is None and max(days) > C.WINDOW[1]:
        from scripts.stable_rollover221 import flat_rows

        archive = flat_rows.Archive({}, start=C.WINDOW[1] + dt.timedelta(days=1), upper=max(days))
    sources = kyi_sources(days, archive=archive)
    numeric = [*contract["numeric"], *K_COLUMNS]
    model, spec = hurdle.training._model(_with_k(learn, sources), _with_k(tune, sources), contract["recipe"], numeric)
    require(model.current_iteration() == contract["recipe"]["trees"] and model.feature_name() == numeric,
            "O10_TREE_CONTRACT")
    store = ArtifactStore(output)
    model_path = store.write_bytes("obstacle/model.txt", model.model_to_string().encode())
    spec_path = store.write_json("obstacle/model-inputs.json", spec)
    registered = seal({
        "schema": "stable-obstacle2007-o10-training-registration-v1",
        "base_training": {"registration_sha": registration["registration_sha"], "report_sha": report["report_sha"],
                          "model_sha256": file_sha(base_model)},
        "packet_sha256": file_sha(packet), "period": registration["period"], "policy": registration["policy"],
        "base_contract": contract, "k_columns": K_COLUMNS, "numeric": numeric,
        "kyi": {d: r for d, (_, r) in sorted(sources.items())},
        "evidence": proof, "rehearsal_calendar": bool(rehearsal),
        "same_day_jra_odds_in_predictors": False,
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "registration_sha")
    store.write_json("registration.json", registered)
    return store.write_json("report.json", seal({
        "registration_sha": registered["registration_sha"], "status": "candidate_trained",
        "t1_base_model_reproduced_without_k": True,
        "model": {"trained_from": learn.race_date.min(), "trained_through": learn.race_date.max(),
                  "calibrated_from": tune.race_date.min(), "calibrated_through": tune.race_date.max(),
                  "training_races": int(learn.race_id.nunique()), "calibration_races": int(tune.race_id.nunique()),
                  "k_filled_share": float(k_table(learn, sources).notna().to_numpy().mean()),
                  "files": {"obstacle/model.txt": file_sha(model_path),
                            "obstacle/model-inputs.json": file_sha(spec_path)}},
        "trained_on": (today or dt.date.today()).isoformat(),
    }, "report_sha"))


def t2(output_dir):
    """2026-07 only: the trained model equals the development candidate `k` fitted at 2026-07 (rows-v1 + K)."""
    folder = Path(output_dir).resolve()
    registered = _sealed(folder / "registration.json", "registration_sha")
    require(registered["period"]["anchor"] == "2026-07-01", "O10_T2_ONLY_AT_2026_07")
    develop._init(develop.ROWS, "k")
    state = develop._STATE
    model, _ = develop._fit(state["rows"], dt.date(2026, 7, 1), state["recipe"], state["numeric"], state["params"],
                            state["seeds"])
    require(state["numeric"] == registered["numeric"], "O10_T2_COLUMNS")
    same = _sha(model) == file_sha(folder / "obstacle/model.txt")
    return {"identical": same, "development": _sha(model), "trained": file_sha(folder / "obstacle/model.txt")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True)
    t.add_argument("--packet", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--rehearsal", action="store_true", help="old anchor: the packet's race days stand in for the calendar")
    c = sub.add_parser("t2")
    c.add_argument("--output", required=True)
    a = parser.parse_args(argv)
    if a.command == "train":
        print(train(a.base, a.packet, a.output, rehearsal=a.rehearsal))
    else:
        print(json.dumps(t2(a.output)))


if __name__ == "__main__":
    main()
