"""過去走の読み方の次の形(run_deep)のうち開発で選ばれた 1 つを固定して、2 つの期間で 1 回だけ採点する。

候補:開発で選ばれた形(wide / tree / both のどれか 1 つ)。v36 の形の値に、4 列・足し算の点数・(あれば)木の点数を直接足す。
係数と木は 2019-01〜2025-12 で学んだ 1 組だけを、どちらの期間にもそのまま使う。木の本数は 2025 年で決め、2019〜25 年の全部で学び直す。
相手:v40 の形(本番の v40 と同じ係数。これも 2019〜25 年で決めた 1 組)。

2 つの期間:old = 2012〜2018 年・土台(S+K)の予測の上。recent = 2026-01〜2026-11-01・登録版(v33)の上。

判定(run_pool の確認と同じ):次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
- old で 3 つの指標の 95% 上端がすべて 0 未満。
- recent で 3 つの点推定がすべて 0 未満で、下端が 0 を超える指標がない。

注意:
- どちらの期間も前の候補で使っている。old は、学んだ期間(2019〜25 年)より前なので、当時に使えた係数ではない。
- 過去走は 2007-01 から、食い違いと着順の残差は 2011-01 からしかないので、2012 年はその 2 つが浅い。
- 値の目盛り(平均と散らばり)は 2007〜2026 年の全部の過去走から決めた 1 組。

    live/.venv/bin/python -m scripts.stable_base2007.deep_confirm learn     # 選ばれた形の係数と木を 1 組だけ学ぶ
    live/.venv/bin/python -m scripts.stable_base2007.deep_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.deep_confirm score --output artifacts/stable-base2007/run-deep/confirm-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_measure as DM
from . import flow_measure as F
from . import place_stage as P
from . import pool_confirm as PC
from . import pool_measure as PM
from . import run_deep as D
from . import second_stage_registered as R
from . import skb_after
from . import skb_confirm as T
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/run-deep-confirm-2012-2018-2026.json"
FIXED = D.HOME / "fixed"
ID = "run-deep-over-v40-form-2012-2018-and-2026"
OLD, RECENT, LATE = T.OLD, T.RECENT, ("2025-01", "2025-07")
CODE = (*DM.CODE, "scripts/stable_base2007/carry_confirm.py", "scripts/stable_base2007/pool_confirm.py", "scripts/stable_base2007/deep_confirm.py")


def chosen():
    r = json.loads((D.HOME / "measure-v1/report.json").read_text())
    require(r["chosen"] in DM.CANDIDATES and r["protocol_sha"] == F.protocol(DM.PROTOCOL)["protocol_sha"], "DEEP_CONFIRM_DEVELOPMENT")
    return r["chosen"], r["report_sha"]


def grown(rows, form, start, share, x, row, threads):
    """{kind: (model or None, rounds)}: the rounds are chosen on 2025, the trees learned on all the rows."""
    late, out = rows.half.isin(LATE).to_numpy(), {}
    for kind in DM.KINDS:
        def of(m, kind=kind):
            loss, size, curve = DM.losses(rows.loc[m].reset_index(drop=True), form[m])[kind]
            own = m[row]
            return x[own], D.Tree((np.cumsum(m) - 1)[row[own]], share[kind][own], int(m.sum())), DM.from_(loss, start[kind][m]), curve, size
        _, seen = D.boost(*of(~late), D.ROUNDS, watch=of(late)[:3], threads=threads)
        rounds = int(np.argmin(seen))
        out[kind] = (D.boost(*of(np.ones(len(rows), bool)), rounds, threads=threads)[0] if rounds else None, rounds)
    return out


def learn(arm=None, home=FIXED, threads=4):
    require(not home.exists(), "DEEP_FIXED_EXISTS")
    arm = arm or chosen()[0]
    rows, form, x, t, new = DM.material()
    if arm == "tree":
        w = {k: np.asarray(v) for k, v in F.protocol(PC.PROTOCOL)["coefficients"].items()}  # the additive part is v40's own
    else:
        t = DM.widened(t, new)
        w = dict(zip(DM.KINDS, PM.learn(rows, form, t, x, conditional=True), strict=True))
    body = {"arm": arm, "coefficients": {k: v.tolist() for k, v in w.items()}, "rounds": None}
    home.mkdir(parents=True)
    if arm != "wide":
        row, run, pairs = D.pairs(t, new[2], t[3] > 0)
        made = grown(rows, form, {k: PM.score_of(w[k], t, x) for k in DM.KINDS}, {k: D.shares(w[k][x.shape[1]:], t)[row, run] for k in DM.KINDS},
                     pairs, row, threads)
        body["rounds"] = {k: n for k, (_, n) in made.items()}
        for k, (model, _) in made.items():
            if model is not None:
                model.save_model(home / f"{k}.txt")
    (home / "fixed.json").write_text(json.dumps(body))
    return body


def scored(body, home, x, t, new, threads=4):
    """n x 2 (win, place): the additive score and the trees' score of every row."""
    if body["arm"] != "tree":
        t = DM.widened(t, new)
    w = {k: np.asarray(v) for k, v in body["coefficients"].items()}
    out = np.column_stack([PM.score_of(w[k], t, x) for k in DM.KINDS])
    if body["arm"] != "wide":
        row, run, pairs = D.pairs(t, new[2], t[3] > 0)
        for i, k in enumerate(DM.KINDS):
            if body["rounds"][k]:
                f = lgb.Booster(model_file=str(home / f"{k}.txt")).predict(pairs, raw_score=True, num_threads=threads)
                out[:, i] += D.Tree(row, D.shares(w[k][x.shape[1]:], t)[row, run], len(x)).score(f)
    return out


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "DEEP_CONFIRM_EXISTS")
    (arm, develop), body = chosen(), json.loads((FIXED / "fixed.json").read_text())
    require(body["arm"] == arm, "DEEP_CONFIRM_ARM")
    before, own = F.protocol(PC.PROTOCOL), F.protocol(DM.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-run-deep-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": f"does the {arm} reading of past runs improve the v40 form", "arm": arm, "rounds": body["rounds"], "v40_coefficients": before["coefficients"],
        "old": list(OLD), "recent": list(RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": develop, "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], **{k: v for k, v in own["files"].items() if "run-" in k or "runs" in k},
                  **{str(f.relative_to(ROOT)): file_sha(f) for f in sorted(FIXED.iterdir())}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1,
        "protocol": p["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/run-deep/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; the form, the coefficients and the trees come from 2019-2025 only"})
    return p["protocol_sha"], arm


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "DEEP_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "DEEP_CONFIRM_TAPE")
    (t, x), key = PM.material(data, "pool"), pd.Index(R._key(data))
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k] for k in ("value", "known", "today"))
    f = pd.read_parquet(T.HOME / "text.parquet")
    f.index = R._key(f)
    body, v40 = json.loads((FIXED / "fixed.json").read_text()), (p["v40_coefficients"]["win"], p["v40_coefficients"]["place"])
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, T.HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        v36 = F.values(rows, prefix, halves, {"base": home}, f.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])["base"]
        at = key.get_indexer(R._key(rows))
        require((at >= 0).all(), "DEEP_CONFIRM_ROWS")
        own = tuple(z[at] for z in t)
        s = scored(body, FIXED, x[at], own, tuple(z[at] for z in new))
        v = {"base": PM.add(rows, v36, own, x[at], dict.fromkeys(halves, v40)),
             "deep": skb_after.direct(rows, v36, pd.DataFrame(s, columns=["win", "top3"]), 1.0)}
        r = F.compared(rows, v, ("base", "deep"))["deep"]
        out[name] = {"all": r["versus_base"], "races": int(rows.race_id.nunique()), **{k: r[k] for k in ("turf", "dirt", "by_half")}}
    result = T.verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-run-deep-confirm-report-v1", "protocol_sha": p["protocol_sha"], "arm": p["arm"], "verdict": result, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{n}:{m}": [v["delta"], *v["ci95"]] for n in out for m, v in out[n]["all"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("learn")
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "learn":
        F.protocol(DM.PROTOCOL)
        b = learn()
        print(b["arm"], b["rounds"])
    elif a.command == "freeze":
        print(*freeze())
    else:
        r, label = score(a.output)
        print(r["verdict"], label, r["arm"])
        for n in ("old", "recent"):
            print(n, r[n]["races"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
            print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
