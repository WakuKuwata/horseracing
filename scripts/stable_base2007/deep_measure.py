"""過去走の読み方の次の形(run_deep)が、v40 の形より良いかを 2020〜25 年で測る(開発・採否には使わない)。

- 相手(base):v40 の形 = v36 の形に、市場の食い違いの 4 列と run_pool の点数を直接足したもの(係数は前回の開発の半期ごとの値をそのまま使う)。
- wide:run_pool と同じ足し算のまま、1 走の中身を 11 項目から 40 項目に増やす(流れ・馬体重・短評・位置取り・相手の強さ・相手のその後)。
- tree:v40 の形の上に、1 走ごとの木の点数を足す。中身は今の 11 項目のまま、近さと今回の条件との組み合わせを読む。
- both:wide の上に、40 項目を全部読む木の点数を足す。
- 対照(arm ごとの _shuffled):新しく足した分だけを、レースの中で馬どうし入れ替えて同じように学び直す。
- 学習:採点する半期より前(2019-01〜)だけ。木の本数は、その最後の 1 年(2020-01 の分だけ最後の半年)で決め、全部で学び直す。
- 採点:土台(S+K)の予測の上・2020-01〜2025-12 の 12 半期。参考に、登録版(v33)の上・2024-01〜2025-12。
- 続ける条件(点数を見る前に固定・候補ごと):
  1 着の差が −0.001 以下で、base との差と対照との差の 95% 上端がどちらも 0 未満、登録版の上でも良い向き。
  全体でも芝・ダート別でも、下端が 0 を超える指標がないこと(1 着・2 着以内・3 着以内)。
  2 つ以上が満たしたら、1 着の差が一番良い 1 つだけを確認に進める。

注意:この期間は何度も使った。固定の前に見たのは、2019-01〜2020-06 の中での木の本数の決まり方と所要時間だけ。

    live/.venv/bin/python -m scripts.stable_base2007.deep_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.deep_measure fit --arm wide --halves 2020-01 2020-07
    live/.venv/bin/python -m scripts.stable_base2007.deep_measure score --output artifacts/stable-base2007/run-deep/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import carry_measure as CM
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_deep as D
from . import run_pool as RP
from . import second_stage_registered as R
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/run-deep-develop-2020-2025.json"
CANDIDATES = ("wide", "tree", "both")
ARMS = tuple(f"{a}{s}" for a in CANDIDATES for s in ("", "_shuffled"))
ALL, LATE, HALVES = CM.ALL, CM.LATE, CM.HALVES
SMALLEST = -0.001
ID = "run-deep-over-v40-form-2020-2025"
CODE = (*PM.CODE, "scripts/stable_base2007/run_deep.py", "scripts/stable_base2007/deep_measure.py")
KINDS = ("win", "place")


def material():
    """(foundation rows of the known halves, their v36-form values, carry columns, run tensors, new contents)."""
    data, _ = P.frame()
    known = data.half.isin(ALL).to_numpy()
    t, x = PM.material(data, "pool")
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k][known] for k in ("value", "known", "today"))
    rows = data.loc[known].reset_index(drop=True)
    form = F.values(rows, "", ALL, {"base": M.home("base")}, WM.text(rows))["base"]
    return rows, form, x[known], tuple(a[known] for a in t), new


def widened(t, new, order=None):
    """The run tensors with the new contents beside the old; `order` moves only the new ones between horses."""
    value, known = (a if order is None else a[order] for a in new[:2])
    known = known & (t[3] > 0)[:, :, None]
    return (np.concatenate([t[0], np.where(known, value, 0)], axis=2), np.concatenate([t[1], known.astype("float32")], axis=2), t[2], t[3])


def losses(rows, form):
    """{kind: (loss, observations, curvature of each horse)} on whole races."""
    race, p = rows.race_id.to_numpy(), np.clip(form[:, [0, 2]], 1e-9, 1 - 1e-9)
    return {"win": (RP.winner_loss(form[:, 0], rows.win.to_numpy(float), race), len(pd.unique(race)), p[:, 0] * (1 - p[:, 0])),
            "place": (RP.place_loss(form[:, 2], rows.top3.to_numpy(float), race), len(rows), p[:, 1] * (1 - p[:, 1]))}


def from_(loss, start):
    return lambda s: loss(start + s)


def cut(m, *arrays):
    return [tuple(a[m] for a in z) if isinstance(z, tuple) else z[m] for z in arrays]


def planted(half, rows, form, start, share, x, row, threads):
    """({kind: score of every row of `half`}, rounds, watched losses) of the trees learned before it."""
    out, rounds, curves = {}, {}, {}
    before = [h for h in ALL if h < half]
    late = before[-2:] if len(before) > 2 else before[-1:]
    spans = {"early": rows.half.isin([h for h in before if h not in late]).to_numpy(), "late": rows.half.isin(late).to_numpy(),
             "before": rows.half.isin(before).to_numpy(), "half": rows.half.eq(half).to_numpy()}
    part = {}
    for name, m in spans.items():
        place = np.cumsum(m) - 1
        own = m[row]
        part[name] = (m, own, place[row[own]], int(m.sum()))
    for kind in KINDS:
        def of(name, kind=kind):
            m, own, i, n = part[name]
            loss, size, curve = losses(rows.loc[m].reset_index(drop=True), form[m])[kind]
            return x[own], D.Tree(i, share[kind][own], n), from_(loss, start[kind][m]), curve, size
        a, b, c = of("early"), of("late"), of("before")
        _, seen = D.boost(*a[:3], *a[3:], D.ROUNDS, watch=b[:3], threads=threads)
        rounds[kind], curves[kind] = int(np.argmin(seen)), [round(v, 6) for v in seen[::10]]
        m, own, i, n = part["half"]
        out[kind] = np.zeros(n)
        if rounds[kind]:
            model, _ = D.boost(*c[:3], *c[3:], rounds[kind], threads=threads)
            out[kind] = D.Tree(i, share[kind][own], n).score(model.predict(x[own], raw_score=True, num_threads=threads))
    return out, rounds, curves


def linear(arm, half, rows, form, x, t):
    """Coefficients {kind: w} of the additive reading before `half`: run_pool's own from last time, or learned here."""
    if arm.startswith("tree"):
        w = json.loads((RP.HOME / "develop/pool" / f"{half}.json").read_text())
        return {k: np.asarray(w[k]) for k in KINDS}
    m = rows.half.lt(half).to_numpy()
    tm, xm = cut(m, t, x)
    win, place = PM.learn(rows.loc[m].reset_index(drop=True), form[m], tm, xm, conditional=True)
    return {"win": win, "place": place}


def fit(arm, halves, home=None, threads=4):
    home = Path(home or D.HOME / "develop") / arm
    kind, mixed = arm.removesuffix("_shuffled"), arm.endswith("_shuffled")
    rows, form, x, t, new = material()
    order = M.shuffle(np.arange(len(rows)), rows.race_id.to_numpy()) if mixed else None
    if kind != "tree":
        t = widened(t, new, order)
    for half in halves:
        require(not (home / f"{half}.parquet").exists(), "DEEP_FIT_EXISTS")
        own, report = rows.half.eq(half).to_numpy(), {}
        if kind == "both":  # the additive part is wide's own
            w = {k: np.asarray(v) for k, v in json.loads((home.parent / arm.replace("both", "wide") / f"{half}.json").read_text())["coefficients"].items()}
        else:
            w = linear(arm, half, rows, form, x, t)
        known = rows.half.le(half).to_numpy()
        tk, xk = cut(known, t, x)
        start = {k: PM.score_of(w[k], tk, xk) for k in KINDS}
        score = {k: v[own[known]] for k, v in start.items()}
        if kind != "wide":
            q, f, today = rows.loc[known].reset_index(drop=True), form[known], new[2][known]
            if mixed:  # whole bundles of runs change horses
                o = M.shuffle(np.arange(len(q)), q.race_id.to_numpy())
                tk, today = tuple(a[o] for a in tk), today[o]
            row, run, pairs = D.pairs(tk, today, tk[3] > 0)
            share = {k: D.shares(w[k][x.shape[1]:], tk)[row, run] for k in KINDS}
            add, report["rounds"], report["watched"] = planted(half, q, f, start, share, pairs, row, threads)
            score = {k: score[k] + add[k] for k in KINDS}
        home.mkdir(parents=True, exist_ok=True)
        report["coefficients"] = {k: v.tolist() for k, v in w.items()}
        (home / f"{half}.json").write_text(json.dumps(report))
        rows.loc[own, ["race_id", "horse_id", "horse_number"]].astype(str).assign(**score).to_parquet(home / f"{half}.parquet", index=False)
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, report.get("rounds", ""), flush=True)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (D.HOME / "develop").exists(), "DEEP_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-run-deep-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does reading more of each past run, or reading its combinations by trees, improve the v40 form",
        "arms": {"candidates": list(CANDIDATES), "controls": [f"{a}_shuffled" for a in CANDIDATES], "reference": "base"},
        "contents": D.NEW, "today": D.TODAY, "tree": D.TREE, "rounds_at_most": D.ROUNDS, "rival_shrink": D.SHRINK, "smallest_win_gain": SMALLEST,
        "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            RP.HOME / "tensors.npz", RP.HOME / "rows.parquet", D.HOME / "contents.npz", *D.SOURCES.values(), RP.FORM, RP.SED, RP.CARD,
            *(RP.HOME / "develop/pool" / f"{h}.json" for h in HALVES),
            *(M.home("base") / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in ALL))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2019-01-01", "until": "2026-01-01"}], "comparisons": 3, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-deep/measure-v1", "approximate": False,
        "note": "seen period; development only. Before freezing only the number of rounds chosen inside 2019-01..2020-06 and the run time were looked at"})
    return body["protocol_sha"]


def passes(own, late):
    win = "winner_nll"
    good = own["versus_base"][win]["delta"] <= SMALLEST and win in M.passes(own, late)
    return bool(good)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "DEEP_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    t, x = PM.material(data, "pool")
    scores = {}
    for a in ARMS:
        s = pd.concat([pd.read_parquet(D.HOME / "develop" / a / f"{h}.parquet") for h in HALVES], ignore_index=True)
        s.index = R._key(s)
        require(s.index.is_unique, "DEEP_KEYS")
        scores[a] = s
    fits = {h: {k: v for k, v in json.loads((RP.HOME / "develop/pool" / f"{h}.json").read_text()).items()} for h in HALVES}
    key = pd.Index(R._key(data))
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out = {}
    for name, q, prefix, halves in (("foundation_2020_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, at = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], key.get_indexer(R._key(q))
        require((at >= 0).all(), "DEEP_ROWS")
        v = {"base": PM.add(q, v36, tuple(z[at] for z in t), x[at], {h: (fits[h]["win"], fits[h]["place"]) for h in halves})}
        for a in ARMS:
            s = scores[a].reindex(R._key(q))
            require(s.win.notna().all(), "DEEP_ROWS")
            v[a] = skb_after.direct(q, v36, pd.DataFrame({"win": s.win.to_numpy(), "top3": s.place.to_numpy()}), 1.0)
        out[name] = F.compared(q, v, ("base", *ARMS))
        for a in CANDIDATES:
            out[name][a]["versus_shuffled"] = P.compare(q, v[f"{a}_shuffled"], v[a])[0]
        for a in ("wide", "tree"):
            out[name]["both"][f"versus_{a}"] = P.compare(q, v[a], v["both"])[0]
    own, late = out["foundation_2020_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a])]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-run-deep-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen,
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "verdict": "CONTINUE" if good else "CLOSED",
                   "rounds": {a: {h: json.loads((D.HOME / "develop" / a / f"{h}.json").read_text()).get("rounds") for h in HALVES} for a in ARMS}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["chosen"], r["passed"], r["races"])
        for name in ("foundation_2020_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
        for arm in CANDIDATES:
            print(arm, *(f"\n  {h} {P.brief(v)}" for h, v in r["foundation_2020_2025"][arm]["by_half"].items()))


if __name__ == "__main__":
    main()
