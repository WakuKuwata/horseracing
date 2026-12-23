"""第 21 回: 過去走 8 走を読む木の上限を 150 本から 600 本に上げ、直前・前日・10 時の 3 時点で物差しで比べる(2026-12-23)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r21.py learn FORM [YEAR …]            # FORM = w(馬体重あり・第 19 回)| e(馬体重なし・第 20 回)
  live/.venv/bin/python scripts/roi_loop/info_screen/r21.py same                           # 150 本までの点数が、今のものと同じか
  live/.venv/bin/python scripts/roi_loop/info_screen/r21.py check                          # 結果を使わない確認
  live/.venv/bin/python scripts/roi_loop/info_screen/r21.py simulate TP WORLD N0 N1        # 正解のわかる模擬(結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r21.py dev                            # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r21-prereg.json。2019 年以降は読まない。
- 変えるのは木の本数の上限だけ。足し算の点数(走の重み)は、今の学習の結果をそのまま読む。
- 本数(10 本刻み)と点数の重み b の決め方は、第 19・20 回と同じ(それより前の年の、学習に使っていない年だけ)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r19
import r20

Y, R, KEYS, WK = r20.Y, r20.R, r20.KEYS, r20.WK
OUT, CAP = Y.INFO / "r21", 600
FROM = {"w": r19.OUT, "e": r20.OUT}
TPS = {"tyb": ("w", "直前"), "prev": ("e", "前日"), "t10": ("e", "10 時")}
W_JUDGE = ("base", *Y.ARMS, "tree", "bundle", "both", "pool", "final", "more")
E_JUDGE = (*r20.JUDGE, "now", "w_more", "more")
Z = 2.394  # 3 つの時点を同時に見るので 98.33% の幅


def base(form: str) -> pd.DataFrame:
    return r19.final() if form == "w" else r20.final()


# ---------- 学習 ----------
def learn(form: str, years: list[int]) -> None:
    home = OUT / form
    home.mkdir(parents=True, exist_ok=True)
    for n in r20.MATERIAL:
        if not (home / n).exists():
            (home / n).symlink_to(FROM["w"] / n)
    kept = {}
    for y in range(r19.START, Y.LAST + 1):
        j = json.loads((FROM[form] / f"scores/{y}.json").read_text())
        kept[j["rows"]] = np.array(j["w"]), j["iterations"]
    f = base(form)
    r19.OUT, r19.STEPS, r19.final = home, CAP // r19.STEP, lambda: f
    r19.pool = lambda _p, n, *_: kept[n]  # 足し算の重みは学び直さない(行の数で年を見分ける)
    r19.learn(years or range(r19.START, Y.LAST + 1))


def same() -> None:
    for form, home in FROM.items():
        worst = {}
        for y in range(r19.START, Y.LAST + 1):
            a, b = pd.read_parquet(home / f"scores/{y}.parquet"), pd.read_parquet(OUT / form / f"scores/{y}.parquet")
            if not a[KEYS].equals(b[KEYS]):
                raise SystemExit("ROWS_DIFFER")
            c = [k for k in a.columns if k not in KEYS]
            worst[y] = float((a[c] - b[c]).abs().to_numpy().max())
        print(form, "150 本までの差の最大", max(worst.values()), {y: v for y, v in worst.items() if v})


# ---------- 組み立て ----------
def arms(form: str, f: pd.DataFrame, shuffle: bool = False) -> tuple[pd.DataFrame, dict]:
    """f(final まで)に、今の形 = deep と、上限 600 本 = more を足す。"""
    keep = r19.OUT, r19.STEPS
    try:
        r19.OUT, r19.STEPS = FROM[form], 15
        f, now = r19.arms(f)
        r19.OUT, r19.STEPS = OUT / form, CAP // r19.STEP
        g, new = r19.arms(f.drop(columns=list(r19.ARMS)), shuffle)
    finally:
        r19.OUT, r19.STEPS = keep
    return f.assign(more=g.deep), {k: {"now": [now[k]["trees"], now[k]["b_deep"]], "more": [new[k]["trees"], new[k]["b_deep"]]} for k in new}


def ready() -> tuple[dict, dict]:
    w, iw = arms("w", r19.final())
    e, ie = arms("e", r20.final())
    return {"w": w, "e": e.merge(w[[*KEYS, "more"]].rename(columns={"more": "w_more"}), on=KEYS, how="left", validate="one_to_one")}, {"w": iw, "e": ie}


class Timed(r20.Timed):
    """第 20 回の時点ごとの物差しで、そろえる相手だけを今の形(deep)に替えたもの。"""

    def __init__(self, f: pd.DataFrame, tp: str):
        keep = r20.JUDGE
        r20.JUDGE = tuple({"now": "old", "deep": "now"}.get(c, c) for c in E_JUDGE if c != "deep")
        try:
            super().__init__(f.rename(columns={"now": "old", "deep": "now"}), tp)
        finally:
            r20.JUDGE = keep


def yard(fs: dict, tp: str) -> tuple[Y.Yardstick, str]:
    """物差しと、その中での今の形の名前。"""
    return (Y.Yardstick(fs["w"], W_JUDGE, base="deep"), "deep") if tp == "tyb" else (Timed(fs["e"], tp), "now")


# ---------- 判定 ----------
def one(fs: dict, mixed: dict, tp: str) -> dict:
    y, now = yard(fs, tp)
    full = y.judge(y.y)
    r = Y.compare(y, "more", now, Z, full)
    d = y.d.assign(f_old=y.d[now], f_new=y.d.more)
    r["conditions"]["3_accuracy_2016_2018_better"] = R.accuracy(d, range(2016, 2019))["diff"] < 0
    lost = y.d[KEYS].merge(mixed[TPS[tp][0]][[*KEYS, "more"]], on=KEYS, how="left", validate="one_to_one").more.to_numpy()
    p, m = full[0], y.year[y.dev]
    return {"name": TPS[tp][1], "bets": y.n, **r, "pass": all(r["conditions"].values()), "level": {"now": Y.level(y, now, p), "more": Y.level(y, "more", p)},
            "accuracy": R.accuracy(d, Y.DEV), "accuracy_shuffled_reads": R.accuracy(d.assign(f_new=lost), Y.DEV)["diff"],
            "judge_weights_2018": dict(zip(y.x_cols, np.round(full[1][2018], 3).tolist(), strict=True)),
            "by_year_ev100": {int(k): {n: [int((y.line[c] & (m == k)).sum()), round(float((p * y.odds)[y.line[c] & (m == k)].mean()), 4), round(float(y.pay[y.line[c] & (m == k)].mean()), 4)]
                                       for n, c in (("now", now), ("more", "more"))} for k in Y.DEV}}


def dev() -> None:
    target = R.once("r21-dev.json")
    fs, info = ready()
    mixed = {form: arms(form, f.drop(columns=[*r19.ARMS, "more"]), shuffle=True)[0] for form, f in fs.items()}  # 点数だけをレースの中で入れ替えた対照
    rep = {"weights": info, "arms": {tp: one(fs, mixed, tp) for tp in TPS}}
    rep["pass"] = [tp for tp in TPS if rep["arms"][tp]["pass"]]
    R.dump(target, rep)


def check() -> None:
    fs, _ = ready()
    old = {n: json.loads((Y.ROOT / f"docs/roi-loop-20261211/{n}-dev.json").read_text()) for n in ("r19", "r20")}
    print({form: {"rows": len(f), "nan": int(f[["final", "deep", "more"]].isna().sum().sum())} for form, f in fs.items()})
    panel = R.panel
    for tp in TPS:
        y, now = yard(fs, tp)
        a, before = (old["r19"]["arms"]["deep"], "final") if tp == "tyb" else (old["r20"]["arms"][tp], "old")
        x = panel(Y.LAST)
        on = x.started.astype(bool)
        x.loc[on, "res_win"] = x[on].groupby("race_id").res_win.transform(lambda v: v.to_numpy()[::-1])
        R.panel = lambda _last, x=x: x
        z, _ = yard(fs, tp)
        R.panel = panel
        out = {"tp": tp, "now_is_recorded_form": R.accuracy(y.d.assign(f_old=y.d[before], f_new=y.d[now]), Y.DEV)["diff"] == a["accuracy"]["diff"],
               "bets_now": y.n, "bets_recorded": (a["level"] if tp == "tyb" else a["level"]["deep"])["ev_100"]["bets"], "bets_more": int(y.line["more"].sum()),
               "same_after_swapping_results": all(np.array_equal(y.pick[c], z.pick[c]) for c in (now, "more")), "results_changed": bool((y.y != z.y).any())}
        if tp != "tyb":
            keys = list(y.d.loc[y.dev, WK].itertuples(index=False, name=None))
            mine = {(r, int(n)) for (r, n), hit in zip(keys, y.line["more"], strict=True) if hit}
            out["same_by_hand"] = mine == r20.by_hand(fs["e"], tp, "more") & {(r, int(n)) for r, n in keys}
        print(out, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "learn":
        learn(a[1], [int(k) for k in a[2:]])
    elif a[0] == "simulate":
        kept_ = yard(ready()[0], a[1])[0]
        Y.OUT, Y.load = OUT / a[1], lambda: kept_
        Y.simulate(a[2], int(a[3]), int(a[4]))
    else:
        {"same": same, "check": check, "dev": dev}[a[0]]()
