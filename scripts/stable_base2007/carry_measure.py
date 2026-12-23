"""過去の食い違いの持ち越し(market_carry の 4 列)を v36 の形に足すと良くなるかを、2020〜25 年で測る(開発・採否には使わない)。

- 相手(base):v36 の形 = v35 の段(156 列)+過去走の文章の点数 0.5 倍(朝の予測)。
- 候補 tree  :段の入力に 4 列を足して学び直す。文章の足し方・段の重みは v36 のまま。段は採点する半期より前の全部の半期だけで学ぶ。
- 候補 direct:段は変えず、4 列の重みつきの和を v36 の形の値に直接足す(1 着は対数・2 着以内と 3 着以内はロジットに。後の 2 つは同じ重み)。
  重みは採点する半期より前(2019-01〜)の v36 の形の値の上で、1 着は勝ち馬の対数損失、着内は 3 着以内の 2 値の損失で決める(罰則なし)。
- 対照:tree_shuffled・direct_shuffled = 同じ 4 列をレースの中で馬どうし入れ替える。
- 採点:土台(S+K)の予測の上・2020-01〜2025-12 の 12 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定・候補ごと):どれか 1 つの指標で、base との差と自分の対照との差の 95% 上端がどちらも 0 未満で、
  登録版の上でも同じ指標が良い向き。さらに、全体でも芝・ダート別でも、下端が 0 を超える指標がないこと。
  両方が満たしたら、1 着の差が小さい(良い)ほうの 1 つだけを確認に進める。

注意:この期間は何度も使った。固定の前に、似た列(馬の近 3 走・騎手・調教師の食い違いなど 9 通り)を馬体重入りの形の上に足す下見を
2021〜25 年で行い、1 着で −0.0016〜−0.0020 を見ている。そのため、ここでの合格は「測り方を変えても残るか」までの意味しかない。

    live/.venv/bin/python -m scripts.stable_base2007.carry_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.carry_measure fit --arm tree --halves 2020-01 2020-07
    live/.venv/bin/python -m scripts.stable_base2007.carry_measure score --output artifacts/stable-base2007/market-carry/measure-v1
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
from scipy.optimize import minimize

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import flow_measure as F
from . import market_carry as C
from . import market_gap as G
from . import place_stage as P
from . import second_stage as S
from . import second_stage_display, skb_after, skb_confirm
from . import second_stage_registered as R
from . import skb_measure as M
from . import skb_text as K
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/market-carry"
PROTOCOL = ROOT / "docs/validation-ledger/market-carry-develop-2020-2025.json"
ARMS = ("tree", "direct", "tree_shuffled", "direct_shuffled")
ALL, LATE = M.HALVES, M.LATE
HALVES = ALL[2:]
ID = "market-carry-on-v36-form-2020-2025"
CODE = (*WM.CODE, "scripts/stable_base2007/market_carry.py", "scripts/stable_base2007/carry_measure.py")


def extra(data, arm):
    f = C.features(data)
    if arm.endswith("_shuffled"):
        f[:] = M.shuffle(f.to_numpy(), data.race_id.to_numpy())
    return f


def fit(arm, halves, *, threads=4, home=HOME):
    """The stages with the four columns: win and place, as the v36 form fits them."""
    require(arm.startswith("tree"), "CARRY_ARM")
    data, _ = P.frame()
    data = pd.concat([data, extra(data, arm)], axis=1)
    columns = [*P.confirm.inputs(), *C.COLUMNS]
    x = S.matrix(data, columns)
    params = {**S.PARAMS, **P.SHAPES[M.SHAPE]["params"], "objective": "binary", "num_threads": threads}
    keys = data[["race_date", "race_id", "horse_id", "horse_number", "half"]]
    for half in halves:
        test, earlier = data.half.eq(half).to_numpy(), data.half.lt(half).to_numpy()
        paths = {s: Path(home) / arm / "scores" / s / f"{half}.parquet" for s in ("win", M.SHAPE)}
        require(not any(p.exists() for p in paths.values()), "CARRY_SCORES_EXIST")
        for p in paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        add = second_stage_display.stage_add(data, columns, targets=(half,))
        out = keys.loc[test].copy()
        for head, label in zip(P.HEADS[1:], P.LABELS[1:], strict=True):
            sample = lgb.Dataset(x.loc[earlier], data.loc[earlier, label].to_numpy(float),
                                 init_score=P._logit(data.loc[earlier, head].to_numpy(float)))
            out[label] = lgb.train(params, sample, P.SHAPES[M.SHAPE]["rounds"]).predict(x.loc[test], raw_score=True)
        keys.loc[test].assign(win=add[test]).to_parquet(paths["win"])
        out.to_parquet(paths[M.SHAPE])
        print(arm, half, flush=True)


def win_weights(x, p, won, race):
    """Weights of x added to log p, by the winner's log loss (races with exactly one winner; rows of a race together)."""
    keep = pd.Series(won).groupby(race).transform("sum").eq(1).to_numpy()
    x, lp, won, code = x[keep], np.log(p[keep]), won[keep] == 1, pd.factorize(race[keep])[0]
    start = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    require(len(start) == code[-1] + 1, "CARRY_RACE_ORDER")

    def loss(w):
        s = lp + x @ w
        e = np.exp(s - np.maximum.reduceat(s, start)[code])
        q = e / np.add.reduceat(e, start)[code]
        return -np.log(q[won]).mean(), -(x[won].sum(0) - q @ x) / len(start)

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def place_weights(x, p, y):
    z = P._logit(np.clip(p, 1e-9, 1 - 1e-9))

    def loss(w):
        s = z + x @ w
        return np.mean(np.logaddexp(0, s) - y * s), x.T @ (1 / (1 + np.exp(-s)) - y) / len(y)

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def weights(rows, base, x, halves):
    """{half: (win weights, place weights)}, each from the halves before it."""
    out = {}
    for half in halves:
        m = rows.half.lt(half).to_numpy()
        out[half] = (win_weights(x[m], base[m, 0], rows.win.to_numpy(float)[m], rows.race_id.to_numpy()[m]),
                     place_weights(x[m], base[m, 2], rows.top3.to_numpy(float)[m]))
    return out


def add(rows, base, x, w):
    """The weighted sum put directly on the values, each half with its own weights."""
    s = np.full((len(rows), 2), np.nan)
    for half, (win, place) in w.items():
        m = rows.half.eq(half).to_numpy()
        s[m, 0], s[m, 1] = x[m] @ win, x[m] @ place
    require(np.isfinite(s).all(), "CARRY_HALF_WITHOUT_WEIGHTS")
    return skb_after.direct(rows, base, pd.DataFrame(s, columns=["win", "top3"]), 1.0)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "CARRY_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-market-carry-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "selection", "question": "does carrying the past market-minus-prediction gap forward improve the v36 form",
        "arms": {"candidates": ["tree", "direct"], "controls": ["tree_shuffled", "direct_shuffled"], "reference": "base"},
        "columns": C.COLUMNS, "window_days": C.WINDOW, "shrink": C.SHRINK, "lag_days": K.LAG_DAYS, "halves": list(HALVES), "mix": M.MIX,
        "weights": R.WEIGHTS, "text_weight": skb_confirm.WEIGHT, "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            G.PANEL, K.HOME / "features.parquet", *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in ALL))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection",
        "question": body["question"], "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 2,
        "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/market-carry/measure-v1", "approximate": False,
        "note": "seen period; development only. Nine similar columns were looked at on 2021-2025 before freezing",
    })
    return body["protocol_sha"]


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "CARRY_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    x = {a: extra(data, a).fillna(0).to_numpy(float) for a in ("direct", "direct_shuffled")}
    key = pd.Index(R._key(data))
    learn = data.half.isin(ALL).to_numpy()
    rows = data.loc[learn].reset_index(drop=True)
    base = F.values(rows, "", ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    w = {a: weights(rows, base, x[a][learn], HALVES) for a in x}
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    homes = {"base": M.home("base"), "tree": HOME / "tree", "tree_shuffled": HOME / "tree_shuffled"}
    out, crossings = {}, {}
    for name, t, prefix, halves in (("foundation_2020_2025", rows.loc[rows.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v, at = F.values(t, prefix, halves, homes, WM.text(t)), key.get_indexer(R._key(t))
        require((at >= 0).all(), "CARRY_ROWS")
        for a in x:
            v[a] = add(t, v["base"], x[a][at], {h: w[a][h] for h in halves})
        out[name] = F.compared(t, v, ("base", *ARMS))
        for a in ("tree", "direct"):
            out[name][a]["versus_shuffled"] = P.compare(t, v[f"{a}_shuffled"], v[a])[0]
        crossings[name] = {a: int(np.sum((q[:, 0] > q[:, 1] + 1e-9) | (q[:, 1] > q[:, 2] + 1e-9))) for a, q in v.items()}
    own, late = out["foundation_2020_2025"], out["registered_2024_2025"]
    improved = {a: M.passes(own[a], late[a]) for a in ("tree", "direct")}
    good = [a for a, m in improved.items() if m]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-market-carry-measure-v1", "protocol_sha": p["protocol_sha"], "races": int(rows.race_id[rows.half.isin(HALVES)].nunique()),
                   "improved": improved, "chosen": chosen, "verdict": "CONTINUE" if good else "CLOSED", "order_crossings": crossings,
                   "direct_weights": {a: {h: [list(map(float, z)) for z in k] for h, k in w[a].items()} for a in w}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in ("tree", "direct") for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=("tree", "tree_shuffled"))
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=4)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["chosen"], r["improved"], r["races"], r["order_crossings"])
        for name in ("foundation_2020_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(x)}" for k, x in v.items() if k != "by_half"))
        for arm in ("tree", "direct"):
            print(arm, *(f"\n  {h} {P.brief(v)}" for h, v in r["foundation_2020_2025"][arm]["by_half"].items()))
        for h, (win, place) in r["direct_weights"]["direct"].items():
            print(h, np.round(win, 2), np.round(place, 2))


if __name__ == "__main__":
    main()
