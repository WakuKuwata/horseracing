"""診断:S+K 入りの土台の予測と市場の食い違いを解剖する(2026-12-20・既読の 2019〜26 年・方向の参考だけ)。

食い違い d = log(市場の確率) − log(予測の 1 着の確率)(レースの中で平均 0 にそろえる)。

- size   :予測・各時点の市場(前日の基準オッズ・10 時・直前・確定)の勝ち馬 NLL と、食い違いがどの時点で生まれるか。
- apply  :保存した d̂ を、2 着以内・3 着以内、作り方を変えた土台、2026 年の画面の値(連鎖の後)に足してみる。
- second :explain の対照。同じ補正の段を、予測の上のレース内 softmax として学ぶ(教師は着順、または確定の市場)。
- explain:d を特徴の群から当てる(半期ごとに、それより前の半期だけで学習)。当たった分 d̂ を予測に足したとき、
          着順で測った勝ち馬 NLL が良くなるか(市場の「知識」なのか「癖」なのかを分ける)。

採否には使わない。同じレースのオッズは d̂ の入力に入れない(教師にだけ使う)。

    live/.venv/bin/python -m scripts.stable_base2007.market_gap size
    live/.venv/bin/python -m scripts.stable_base2007.market_gap explain --groups own
"""

from __future__ import annotations

import argparse
import glob
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import validation_ledger as vl

from . import candidates, develop

ROOT = vl.ROOT
ROWS = ROOT / "artifacts/stable-base2007/develop/rows-v1"
RUN = ROOT / "artifacts/stable-base2007/develop/runs/jrdb_sk-v1"
PANEL = ROOT / "artifacts/roi_loop/winplace/panel.parquet"
OUT = ROOT / "artifacts/stable-base2007/develop/market-gap-v1"
KEYS = ["race_id", "horse_number"]
TIMES = {"prev": "prev_win", "t10": "t10_win", "tyb": "tyb_win", "fin": "fin_win"}
SMALL_CATS = ["venue_code", "track_code", "joken_code", "grade_code", "sex_code"]
ID_CATS = ["jockey_id", "trainer_id", "sire_line", "damsire_line"]
PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200,
          "lambda_l2": 10.0, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "seed": 20261220, "verbose": -1, "num_threads": 6}
ROUNDS = 400


def _center(values, race):
    return values - values.groupby(race).transform("mean")


def frame():
    """One row per started flat horse 2019+, with the S+K prediction, labels and the market at four times."""
    pred = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(RUN / "predictions/*.parquet")))],
                     ignore_index=True)
    rows, _ = develop._load(ROWS)
    made = candidates.CANDIDATES["jrdb_sk"].make(rows)
    data = pred.merge(made, on=["race_date", "race_id", "horse_id", "horse_number"], how="left", validate="one_to_one")
    panel = pd.read_parquet(PANEL, columns=[*KEYS, *TIMES.values(), "started", "tyb_taken_min", "post_min"])
    data = data.merge(panel, on=KEYS, how="left", validate="one_to_one")
    data["half"] = data.race_date.str[:4] + np.where(data.race_date.str[5:7].astype(int) <= 6, "-01", "-07")
    race = data.race_id
    data["log_p"] = np.log(data.win_probability / data.groupby(race).win_probability.transform("sum"))
    for name, col in TIMES.items():
        inv = 1.0 / data[col].where(data[col] > 0)
        complete = inv.notna().groupby(race).transform("all")
        q = (inv / inv.groupby(race).transform("sum")).where(complete)
        data[f"log_q_{name}"] = np.log(q)
        data[f"d_{name}"] = _center(data[f"log_q_{name}"] - data.log_p, race)
    return data


def nll(data, score, mask=None):
    """Winner NLL of softmax(score) within race, over races with exactly one winner and a complete score."""
    use = data if mask is None else data.loc[mask]
    s = score if mask is None else score.loc[mask]
    race = use.race_id
    ok = s.notna().groupby(race).transform("all") & use.win.groupby(race).transform("sum").eq(1)
    s, race, win = s[ok], race[ok], use.win[ok].astype(bool)
    peak = s.groupby(race).transform("max")
    log_norm = np.log(np.exp(s - peak).groupby(race).transform("sum")) + peak
    return float(-(s - log_norm)[win].mean()), int(win.sum())


def size(data):
    out = {"rows": len(data), "races": int(data.race_id.nunique())}
    full = pd.concat([data[f"log_q_{t}"].notna() for t in TIMES], axis=1).all(axis=1)
    full = full.groupby(data.race_id).transform("all")
    out["races_with_all_times"] = int(data.race_id[full].nunique())
    out["winner_nll"] = {"model": nll(data, data.log_p, full)[0],
                         **{t: nll(data, data[f"log_q_{t}"], full)[0] for t in TIMES}}
    out["sd_of_gap"] = {t: float(data.loc[full, f"d_{t}"].std()) for t in TIMES}
    fin = data.loc[full, "d_fin"]
    out["share_of_final_gap_variance_already_there"] = {
        t: float(1 - (fin - data.loc[full, f"d_{t}"]).var() / fin.var()) for t in ("prev", "t10", "tyb")}
    # How much of the final gap is true: outcome-fitted weight on d (1 = the market is simply right).
    grid = np.round(np.arange(0.0, 1.21, 0.05), 2)
    out["weight_on_final_gap"] = {str(w): nll(data, data.log_p + w * data.d_fin, full)[0] for w in grid}
    out["by_year_model_minus_final"] = {
        y: nll(data, data.log_p, full & data.race_date.str[:4].eq(y))[0]
        - nll(data, data.log_q_fin, full & data.race_date.str[:4].eq(y))[0]
        for y in sorted(data.race_date.str[:4].unique())}
    return out


def _groups(data):
    """Feature groups for explaining the gap. None of them contains a same-race price."""
    contract = json.loads((ROWS / "receipt.json").read_text())["contract"]
    sk = list(candidates.CANDIDATES["jrdb_sk"].columns)
    own = [*contract["numeric"], *sk, *SMALL_CATS]
    groups = {"own": own, "own_ids": [*own, *ID_CATS]}
    for name in ("sk_m1", "sk_t1", "sk_t2", "sk_kyi_rest"):
        cand = candidates.CANDIDATES[name]
        extra = [c for c in cand.columns if c not in sk]
        made = cand.make(data[[c for c in data.columns if c not in extra]])
        for c in extra:
            data[c] = made[c].to_numpy()
        groups[name.removeprefix("sk_")] = [*own, *ID_CATS, *extra]
    return groups


def _matrix(data, columns):
    x = data[columns].copy()
    for c in columns:
        if c in SMALL_CATS or c in ID_CATS or x[c].dtype == object or str(x[c].dtype) in ("string", "str", "category"):
            x[c] = x[c].astype("string").astype("category")
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    return x


def explain(data, columns, target="d_fin"):
    """Walk forward by half-year: fit the gap on earlier halves, predict the next half. Returns d_hat and gains."""
    halves = sorted(data.half.unique())
    known = data[target].notna()
    x = _matrix(data, columns)
    d_hat = pd.Series(np.nan, index=data.index)
    gain = pd.Series(0.0, index=columns)
    for half in halves[2:]:
        train, test = known & data.half.lt(half), data.half.eq(half)
        model = lgb.train(PARAMS, lgb.Dataset(x[train], data.loc[train, target]), ROUNDS)
        d_hat[test] = model.predict(x[test])
        gain += pd.Series(model.feature_importance("gain"), index=columns)
    d_hat = _center(d_hat, data.race_id)
    scored = d_hat.notna() & known
    resid = (data[target] - d_hat)[scored]
    out = {"target": target, "columns": len(columns), "scored_rows": int(scored.sum()),
           "r2": float(1 - resid.var() / data.loc[scored, target].var())}
    # Outcome check: does adding w * d_hat to the prediction help the winner NLL?
    base = nll(data, data.log_p, scored)[0]
    grid = np.round(np.arange(0.0, 1.51, 0.1), 2)
    curve = {str(w): nll(data, data.log_p + w * d_hat, scored)[0] - base for w in grid}
    # Prequential weight: for each half use the best weight on the halves before it (first scored half: 0.5).
    chosen, parts, weights = 0.5, [], {}
    for half in halves[2:]:
        m = scored & data.half.eq(half)
        weights[half] = chosen
        parts.append((data.loc[m], (data.log_p + chosen * d_hat)[m]))
        seen = scored & data.half.le(half)
        chosen = float(min(grid, key=lambda w: nll(data, data.log_p + w * d_hat, seen)[0]))
    preq = pd.concat([p for _, p in parts])
    out["winner_nll"] = {"model": base, "market_final": nll(data, data.log_q_fin, scored)[0],
                         "model_plus_d_hat_prequential": nll(data, preq.reindex(data.index), scored)[0],
                         "delta_by_weight": curve, "prequential_weights": weights}
    out["winner_nll"]["delta_prequential"] = out["winner_nll"]["model_plus_d_hat_prequential"] - base
    out["by_half_delta_prequential"] = {
        h: nll(data, preq.reindex(data.index), scored & data.half.eq(h))[0] - nll(data, data.log_p, scored & data.half.eq(h))[0]
        for h in halves[2:]}
    out["top_gain"] = {k: round(float(v / gain.sum()), 4) for k, v in gain.sort_values(ascending=False).head(25).items()}
    return out, d_hat


def second_stage(data, columns, teacher, rounds=ROUNDS, lag=0, first=None):
    """Control for `explain`: the same walk-forward second stage, but fitted as a race softmax on top of log p.
    teacher="outcome": the target is the winner (0/1). teacher="market": the target is the final market probability.
    lag: leave out that many half-years just before the scored half (the foundation itself leaves out about two).
    first: use only training halves from this one on. Returns the score to add to log p and a report."""
    data = data.reset_index(drop=True)
    halves = sorted(data.half.unique())
    x = _matrix(data, columns)
    one_winner = data.win.groupby(data.race_id).transform("sum").eq(1)
    usable = one_winner & (data.log_q_fin.notna() if teacher == "market" else True)
    target_all = np.exp(data.log_q_fin) if teacher == "market" else data.win.astype(float)
    add = pd.Series(np.nan, index=data.index)
    gain = pd.Series(0.0, index=columns)
    params = {k: v for k, v in PARAMS.items() if k != "objective"}
    for position, half in enumerate(halves):
        if position < 2 + lag:
            continue
        allowed = [h for h in halves[:position - lag] if first is None or h >= first]
        train = data.index[usable & data.half.isin(allowed)]
        _, starts, counts = np.unique(data.race_id[train].to_numpy(), return_index=True, return_counts=True)
        order = np.argsort(starts)
        starts, counts = starts[order], counts[order]
        develop.require(int(counts.sum()) == len(train) and np.array_equal(starts, np.r_[0, counts.cumsum()[:-1]]),
                        "SECOND_STAGE_RACES_NOT_CONTIGUOUS")
        target = target_all[train].to_numpy()

        def loss(scores, _dataset, starts=starts, counts=counts, target=target):
            peak = np.repeat(np.maximum.reduceat(scores, starts), counts)
            e = np.exp(scores - peak)
            prob = e / np.repeat(np.add.reduceat(e, starts), counts)
            return prob - target, np.maximum(prob * (1 - prob), 1e-6)

        sample = lgb.Dataset(x.loc[train], target, init_score=data.log_p[train].to_numpy())
        model = lgb.train({**params, "objective": loss}, sample, rounds)
        test = data.half.eq(half)
        add[test] = model.predict(x[test], raw_score=True)
        gain += pd.Series(model.feature_importance("gain"), index=columns)
    add = _center(add, data.race_id)
    scored = add.notna()
    base = nll(data, data.log_p, scored)[0]
    grid = np.round(np.arange(0.0, 1.51, 0.1), 2)
    chosen, parts = 0.5, []
    scored_halves = sorted(data.half[scored].unique())
    for half in scored_halves:
        m = scored & data.half.eq(half)
        parts.append((data.log_p + chosen * add)[m])
        seen = scored & data.half.le(half)
        chosen = float(min(grid, key=lambda w: nll(data, data.log_p + w * add, seen)[0]))
    preq = pd.concat(parts).reindex(data.index)
    by_half = {h: nll(data, preq, scored & data.half.eq(h))[0] - nll(data, data.log_p, scored & data.half.eq(h))[0]
               for h in scored_halves}
    return {"teacher": teacher, "rounds": rounds, "lag": lag, "first": first, "columns": len(columns),
            "scored_rows": int(scored.sum()),
            "top_gain": {k: round(float(v / gain.sum()), 4) for k, v in gain.sort_values(ascending=False).head(20).items()},
            "delta_weight_1": nll(data, data.log_p + add, scored)[0] - base,
            "delta_by_weight": {str(w): nll(data, data.log_p + w * add, scored)[0] - base for w in grid},
            "delta_prequential": nll(data, preq, scored)[0] - base, "last_weight": chosen,
            "better_halves": f"{sum(v < 0 for v in by_half.values())}/{len(by_half)}", "by_half": by_half}, add


def _bce(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def apply(data, name="own", target="d_fin"):
    """What the saved d_hat does elsewhere: the place heads, a stronger recipe, and the displayed level in 2026."""
    d_hat = pd.read_parquet(OUT / f"d-hat-{name}-{target}.parquet")
    data = data.merge(d_hat[[*KEYS, "d_hat"]], on=KEYS, how="left", validate="one_to_one")
    s = data.loc[data.d_hat.notna()].reset_index(drop=True)
    halves, grid, out = sorted(s.half.unique()), np.round(np.arange(0, 1.21, 0.1), 2), {"rows": len(s)}
    for head, label in (("top2_probability", "top2"), ("top3_probability", "top3")):
        logit, y = np.log(s[head] / (1 - s[head])), s[label].astype(float)
        moved = lambda w, m: _bce(1 / (1 + np.exp(-(logit[m] + w * s.d_hat[m]))), y[m])  # noqa: E731
        chosen, total, better = 0.3, 0.0, 0
        for half in halves:
            m = s.half.eq(half)
            delta = moved(chosen, m) - _bce(s.loc[m, head], y[m])
            total, better = total + delta * m.sum(), better + (delta < 0)
            chosen = float(min(grid, key=lambda w: moved(w, s.half.le(half))))
        out[label] = {"delta_prequential": total / len(s), "better_halves": f"{better}/{len(halves)}",
                      "last_weight": chosen}
    base = nll(s, s.log_p)[0]
    out["on_stronger_recipes"] = {}
    for recipe in ("trees240", "sub_trees240", "bag5_trees400", "winner_first_trees400_bag5"):
        files = sorted(glob.glob(str(ROOT / f"artifacts/stable-base2007/develop/recipe/{recipe}-v1/predictions/*.parquet")))
        pred = pd.concat([pd.read_parquet(f) for f in files])
        log_p = np.log(s[KEYS].merge(pred[[*KEYS, "win_probability"]], on=KEYS, how="left").win_probability)
        out["on_stronger_recipes"][recipe] = {"alone": nll(s, log_p)[0] - base,
                                              "plus_d_hat": nll(s, log_p + s.d_hat)[0] - base}
    from . import chain_diagnostic, stage2_chain  # 2026 tapes: before (raw) and after the correction graph
    turf, _ = stage2_chain._chain_tape(chain_diagnostic.TURF)
    tape = pd.concat([turf, stage2_chain._stage2_tapes()[2]], ignore_index=True)
    tape = tape.astype({"race_id": "string", "horse_number": "int64"}).merge(
        s.astype({"race_id": "string", "horse_number": "int64"})[[*KEYS, "d_hat"]], on=KEYS, how="left")
    tape = tape.loc[tape.d_hat.notna().groupby(tape.race_id).transform("all")].reset_index(drop=True)
    tape["d_hat"] = _center(tape.d_hat, tape.race_id)
    out["displayed_2026"] = {"races": int(tape.race_id.nunique())}
    for level in ("now_raw", "now", "cand_raw", "cand"):
        col = f"{level}_win_probability"
        log_p = np.log(tape[col] / tape.groupby("race_id")[col].transform("sum"))
        ref = nll(tape, log_p)[0]
        out["displayed_2026"][level] = {"winner_nll": ref, **{f"plus_{w}": nll(tape, log_p + w * tape.d_hat)[0] - ref
                                                               for w in (0.3, 0.5, 0.7, 1.0)}}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("size", "explain", "apply", "second"))
    p.add_argument("--teacher", choices=("outcome", "market"), default="outcome")
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--groups", nargs="+", default=["own"])
    p.add_argument("--target", default="d_fin")
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    data = frame()
    if a.action == "size":
        report = size(data)
        (OUT / "size.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))
        return
    if a.action == "apply":
        report = apply(data, a.groups[0], a.target)
        (OUT / f"apply-{a.groups[0]}-{a.target}.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))
        return
    groups = _groups(data)
    if a.action == "second":
        for name in a.groups:
            report, add = second_stage(data, groups[name], a.teacher, a.rounds)
            tag = f"second-{name}-{a.teacher}-{a.rounds}"
            (OUT / f"{tag}.json").write_text(json.dumps(report, indent=1) + "\n")
            data[[*KEYS, "race_date"]].assign(add=add.to_numpy()).dropna().to_parquet(OUT / f"{tag}.parquet", index=False)
            print(tag, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in report.items()
                                   if k not in ("by_half", "delta_by_weight", "top_gain")}))
        return
    for name in a.groups:
        report, d_hat = explain(data, groups[name], a.target)
        (OUT / f"explain-{name}-{a.target}.json").write_text(json.dumps(report, indent=1) + "\n")
        data[[*KEYS, "race_date"]].assign(d_hat=d_hat).dropna().to_parquet(OUT / f"d-hat-{name}-{a.target}.parquet",
                                                                           index=False)
        print(name, json.dumps({k: report[k] for k in ("columns", "scored_rows", "r2")}),
              json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in report["winner_nll"].items()
                          if k != "prequential_weights"}))
        print("  top:", list(report["top_gain"].items())[:12])


if __name__ == "__main__":
    main()
