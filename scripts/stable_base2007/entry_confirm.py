"""出走条件 24 列と実績 21 列を、2 着以内・3 着以内の確率だけに使う形を固定して、2026 年で 1 回だけ採点する(2026-12-23)。

開発(entry_measure)は 3 案とも不合格だった。1 着の改善は、新しい列のない対照との差がはっきりしなかったため。
2・3 着以内は対照では動かず、列の効き目と言えた。この候補はその結果を見た後に出した別の案で、上振れを含みうる。

候補:v44 の値に、both の着内用の木を足す。1 着の確率は 1 頭も変えない。
  2012-01〜2025-12 の全部で 1 組だけ学ぶ。出発点は v44 の足し算の点数(本番の係数)。木の本数は 2025 年で、その時点より前だけで学んだ v44 の形の上で決める(400 本まで)。
相手:本番の v44 と同じ 1 組(run_years の fixed)。
場所:2026-01〜2026-11-01 の平地・登録版(v33)の上に v36 の形と v44 の点数を足した値。木が読む「今の形の確率」も、本番と同じくこの v36 の形の値。

判定:次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
1. 3 着以内の差の 95% 上端が 0 未満。
2. 2 着以内の差の点推定が 0 以下。(開発の登録版での見込みは −0.0001 で、2,670 レースの区間では見分けられない)
3. 全体・芝・ダートのどれでも、2 着以内・3 着以内の差の 95% 下端が 0 を超えない。
4. 1 着の確率が、全部の馬で相手と同じ。

注意:2026 年は前の候補の確認で何度も使った期間。同じ列は、別のモデルで 2026 年の採点にも使われた。
見込みの大きさ(3 着以内 −0.0004)に対し、2,670 レースの区間の半分の幅は 0.0005 ほど。本当に効いていても、条件 1 を落とすことは十分ありうる。

    live/.venv/bin/python -m scripts.stable_base2007.entry_confirm learn
    live/.venv/bin/python -m scripts.stable_base2007.entry_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.entry_confirm score --output artifacts/stable-base2007/entry/confirm-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_confirm as DC
from . import deep_measure as DM
from . import entry_measure as E
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_years as Y
from . import second_stage_registered as R
from . import skb_after
from . import years_confirm as YC
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/entry-place-confirm-2026.json"
FIXED = E.HOME / "fixed"
ID = "entry-and-market-record-place-only-over-v44-form-2026"
PLACE = ("top2_bce", "top3_bce")
CODE = (*E.CODE, "scripts/stable_base2007/deep_confirm.py", "scripts/stable_base2007/years_confirm.py", "scripts/stable_base2007/entry_confirm.py")


def development():
    r = json.loads((E.HOME / "measure-v1/report.json").read_text())
    require(r["chosen"] is None and r["protocol_sha"] == F.protocol(E.PROTOCOL)["protocol_sha"], "ENTRY_CONFIRM_DEVELOPMENT")
    return r["report_sha"]


def learn(home=FIXED, threads=4):
    require(not home.exists(), "ENTRY_FIXED_EXISTS")
    rows, form, extra, t, _ = Y.material()
    w = json.loads((YC.FIXED / "fixed.json").read_text())["coefficients"]
    start = np.concatenate([np.column_stack([PM.score_of(np.asarray(w[k]), tuple(np.asarray(z[i:i + Y.CHUNK]) for z in t), np.asarray(extra[i:i + Y.CHUNK]))
                                             for k in DM.KINDS]) for i in range(0, len(rows), Y.CHUNK)])
    late = rows.half.isin(YC.LATE).to_numpy()
    s = pd.concat([pd.read_parquet(E.scored(h)) for h in YC.LATE], ignore_index=True)
    s = s.set_index(R._key(s)).reindex(R._key(rows.loc[late]))[list(DM.KINDS)].to_numpy(float)
    require(np.isfinite(s).all(), "ENTRY_CONFIRM_LATE_ROWS")
    models, rounds = E.learned(np.load(E.HOME / "x.npy"), rows, np.asarray(form), start, late, s, threads)
    require(models["place"] is not None, "ENTRY_CONFIRM_NO_TREES")
    home.mkdir(parents=True)
    models["place"].save_model(home / "place.txt")
    (home / "fixed.json").write_text(json.dumps({"rounds": rounds["place"], "columns": json.loads((E.HOME / "names.json").read_text())}))
    return rounds["place"]


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "ENTRY_CONFIRM_EXISTS")
    before = F.protocol(YC.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-entry-place-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "do the entry conditions and the record against the market's expectation improve the top 2 and top 3 of v44's form",
        "rounds": json.loads((FIXED / "fixed.json").read_text())["rounds"], "recent": list(YC.RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "develop": development(), "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in (E.COLUMNS, E.RACES, *sorted(FIXED.iterdir()))}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/entry/confirm-v1", "approximate": False,
        "note": "place only; proposed after the development failed on the winner. The period was used by earlier candidates and the same columns were scored on it in another model"})
    return p["protocol_sha"]


def verdict(r, same_winner):
    v = r["versus_base"]
    good = (same_winner and v["top3_bce"]["ci95"][1] < 0 and v["top2_bce"]["delta"] <= 0
            and not any(r[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in PLACE))
    return "IMPROVES" if good else "NOT_CONFIRMED"


def score(output, threads=4):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "ENTRY_CONFIRM_OUTPUT_EXISTS")
    require(R.tape()[1] == p["tape"], "ENTRY_CONFIRM_TAPE")
    rows, v36, x, t, new = YC.material()
    s = DC.scored(json.loads((YC.FIXED / "fixed.json").read_text()), YC.FIXED, x, t, new)
    races = pd.read_parquet(E.RACES, columns=["race_id", "distance", "track_code"]).drop_duplicates("race_id")
    names, own = E.columns(rows, v36, pd.read_parquet(E.COLUMNS), races)
    require(names == json.loads((FIXED / "fixed.json").read_text())["columns"], "ENTRY_CONFIRM_COLUMNS")
    more = np.column_stack([np.zeros(len(rows)), lgb.Booster(model_file=str(FIXED / "place.txt")).predict(own, raw_score=True, num_threads=threads)])
    v = {k: skb_after.direct(rows, v36, pd.DataFrame(z, columns=["win", "top3"]), 1.0) for k, z in (("base", s), ("entry", s + more))}
    r = F.compared(rows, v, ("base", "entry"))["entry"]
    same = bool(np.array_equal(v["base"][:, 0], v["entry"][:, 0]))
    result = verdict(r, same)
    crossed = {k: {"win_over_top2": int((z[:, 0] > z[:, 1]).sum()), "top2_over_top3": int((z[:, 1] > z[:, 2]).sum())} for k, z in v.items()}
    report = seal({"schema": "stable-base2007-entry-place-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "races": int(rows.race_id.nunique()),
                   "same_winner": same, "crossed": crossed, "change": {n: [float(np.abs(v["entry"] - v["base"])[:, i].mean()), float(np.abs(v["entry"] - v["base"])[:, i].max())]
                                                                       for i, n in enumerate(P.HEADS)}, **r}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {m: [z["delta"], *z["ci95"]] for m, z in r["versus_base"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for c in ("learn", "freeze"):
        sub.add_parser(c)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "learn":
        development()
        print(learn(threads=int(os.environ.get("OMP_NUM_THREADS", 4))))
    elif a.command == "freeze":
        print(freeze())
    else:
        r, label = score(a.output)
        print(r["verdict"], label, r["races"], r["same_winner"], r["crossed"], r["change"], *(f"\n  {k} {P.brief(r[k])}" for k in ("versus_base", "turf", "dirt")),
              *(f"\n  {h} {P.brief(z)}" for h, z in r["by_half"].items()))


if __name__ == "__main__":
    main()
