"""v29〜v33 の係数を学び直さず、そのまま次の半期へ延長すると精度がどれだけ落ちるかを過去で測る(2026-12-22)。

2027 年前半の登録には 12-24 までの確定成績での学び直しが要り、12-22 の時点では始められない。土台の v24 は
学び直さずに延長すると決めてある(spec 221 §17・X26)。上の 5 段も延長でよいかを、過去の半期の境目で確かめる。

- 採点する半期 H は 2024-07〜2026-07 の 5 つ。
- extended:H の全レースに、1 つ前の半期の係数(芝 4 段と騎手・調教師の台帳・芝の同時着順・ダートの変換・勝ち切り/2 着/3 着・
  ダートの同時着順・2 着 3 着の個別)を使う。土台(v24)・過去走・7 日前までの過去の誤差は H の日のもの。
- refit:保存してある、その半期に学び直した値(登録版 v33 の過去の再現・market-progress の new)。
- off:v24 の系統(market-progress の old)。延長しなければここまで戻る(実際の 1-1 からは更に古い v16)。
- 同じ関数に「その半期の係数」を渡すと refit と一致すること(1e-9)を、採点の前に確かめる。
- 決め方(採点の前に固定):extended が off より 3 つの指標とも良ければ(95% 区間の上端が 0 未満)延長を採る。
  refit との差は、1 月に学び直しを急ぐべきかの参考にする。

    live/.venv/bin/python -m scripts.stable_rollover2027.extension_check --output artifacts/stable-rollover2027/extension-check-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, require, seal

ROOT = vl.ROOT
ID = "flat-v33-layers-extended-one-half"
ANCHORS = ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")
K = ["race_date", "race_id", "horse_id", "horse_number"]
OUT3 = ["p1", "p2", "p3"]


def _following(key):
    return str((pd.Timestamp(key) + pd.DateOffset(months=6)).date())


def _pairs(own):
    """(scored half, half whose coefficients are used)."""
    return [(k, k) for k in ANCHORS] if own else list(zip(ANCHORS[1:], ANCHORS[:-1], strict=True))


@threadpool_limits.wrap(limits=1)
def turf(own):
    from scripts.jrdb_archive200 import turf_layers as layers
    from scripts.rolling_surfaces import flat_podium as study
    from scripts.turf_podium import model as podium

    ctx = layers.load()
    prior, x13, params = {**{k: v.copy() for k, v in ctx.prior.items()}, 10: ctx.p7}, ctx.x13.copy(), {}
    stages = layers.PLAN_DATA["variants"]["all"]
    source, out = {used: scored for scored, used in _pairs(own)}, {}
    for key in ANCHORS:
        anchor = pd.Timestamp(key)
        start, end = str((anchor - pd.DateOffset(years=3)).date()), str((anchor - pd.Timedelta(days=8)).date())
        params, ledger = layers.train(ctx, prior, x13, np.flatnonzero((ctx.days >= start) & (ctx.days <= end)), stages, False)

        def rows_of(k):
            return np.flatnonzero((ctx.days >= k) & (ctx.days < _following(k)))

        idx = rows_of(key)
        _, parents, design = layers.predict(ctx, idx, {}, params, ledger)
        if key in source:
            where = rows_of(source[key])
            out[source[key]] = where, layers.predict(ctx, where, {}, params, ledger)[0]
        for s in (13, 15, 16):
            prior[s][idx] = parents[s]
        x13[idx] = design
    folds = json.loads((study.OUT / "turf.json").read_text())["folds"]
    cards = study.panel("turf")
    done = []
    for scored, used in _pairs(own):
        where, p = out[scored]
        base = ctx.root.iloc[where][K].reset_index(drop=True)
        base[OUT3] = p
        small = base.groupby("race_id").race_id.transform("size").lt(8)
        base.loc[small, "p3"] = base.loc[small, "p2"]
        z = cards[[*K, "track_code", *podium.INPUTS]].merge(base, on=K, validate="one_to_one")
        require(len(z) == len(base), "EXTENSION_TURF_ROWS")
        fit = {"recipe": podium.RECIPE, "weight": podium.WEIGHT, "model": folds[used]["fits"]["form_shared_12"]}
        z[OUT3] = podium.correct(z, z[OUT3].to_numpy(float), fit)
        done.append(z[[*K, *OUT3]])
    return pd.concat(done, ignore_index=True)


@threadpool_limits.wrap(limits=1)
def dirt(own):
    from scripts.dirt_exact import model as exact
    from scripts.dirt_exact import train as exact_train
    from scripts.dirt_podium import model as podium
    from scripts.dirt_podium import train as podium_train
    from scripts.dirt_rolling import model as retention
    from scripts.rolling_surfaces import retention_dirt as rd
    from scripts.rolling_surfaces import retention_inputs as ri

    cv, d, g, v = ri.cv, ri.d, ri.g, ri.v
    receipt = json.loads((ri.OUT / "inputs.json").read_text())["folds"]
    heads = json.loads((ri.OUT / "report.json").read_text())["folds"]
    joint = json.loads((podium_train.study.OUT / "fit.json").read_text())["folds"]
    _, stage, recipe = exact_train.evidence()
    tape = pd.read_parquet(ri.OUT / "inputs.parquet")
    tape = tape.join(rd.mistakes(tape))
    cards, _, stock, opponent, formal = d.load()
    root, history = cv.source()
    exact_cards = exact_train.panel()
    podium_cards = podium_train.study.old.panel("dirt")
    done = []
    with patch.object(g.dirt.parents, "_panel", d.stock._panel):
        for scored, used in _pairs(own):
            year = int(scored[:4])
            rows = stock.loc[stock.race_date.str.startswith(str(year))].reset_index(drop=True)
            base = root.loc[root.race_date.str.startswith(str(year))].reset_index(drop=True)
            require(base[K].astype(str).equals(rows[K].astype(str)), "EXTENSION_DIRT_ROWS")
            x = cv.features(base, history).to_numpy()
            values = cv.predict(base[[*K, *ri.H, "age"]], x, 3, False, receipt[used]["fit"])
            small = base.groupby("race_id").horse_number.transform("size").lt(8).to_numpy()
            values[small] = base.loc[small, ri.H].to_numpy(float)
            mixed = g.replace_global(v.frame(rows, rows[d.cols("stock")].to_numpy(float)), cards,
                                     rows[d.cols("old")].to_numpy(float), values)
            new = d.revised(mixed, d.fixed(year) if year < 2025 else d.deployed(), cards, opponent, formal)
            block = v.projections(rows, new["v13"], new["v13"])
            z = tape.loc[tape.race_date.str.startswith(str(year))].reset_index(drop=True)
            require(z[K].astype(str).equals(block[K].astype(str)), "EXTENSION_DIRT_ORDER")
            z[ri.BASE] = block[ri.BASE].to_numpy(float)
            z["opp_shift"] = new["v12"][:, 0] - new["v9"][:, 0]
            z["opp_top2_shift"] = new["v12"][:, 1] - new["v9"][:, 1]
            z["conversion_shift"] = z.new_win - z.base_win
            z = z.loc[z.race_date.between(scored, _following(scored), inclusive="left")].reset_index(drop=True)
            large = z.field_size.ge(8).to_numpy(bool)
            v30 = z[ri.BASE].to_numpy(float)
            v30[large] = retention.predict(z.loc[large].drop(columns=ri.EVENTS).reset_index(drop=True), heads[used]["params"])
            q = z[K].merge(podium_cards[[*K, "track_code", *podium.INPUTS]], on=K, how="left", validate="one_to_one")
            v32 = podium.correct(q, v30, {"recipe": podium.RECIPE, "weight": podium.WEIGHT, "model": joint[used]["model"]})
            e = z[K].merge(exact_cards[[*K, *exact.INPUTS]], on=K, how="left", validate="one_to_one")
            params = exact_train.assemble(used, stage["folds"][used], recipe["folds"][used])
            v33 = exact.correct(e, v30, v32, params)
            out = z[K].copy()
            out[OUT3] = v33
            done.append(out)
    return pd.concat(done, ignore_index=True)


def _run(job):
    return {"turf": turf, "dirt": dirt}[job[0]](job[1])


def joined(turf_rows, dirt_rows, table):
    p = pd.concat([turf_rows, dirt_rows], ignore_index=True)
    key = p.race_id.astype(str) + "#" + p.horse_id.astype(str)
    require(not key.duplicated().any(), "EXTENSION_DUPLICATES")
    want = table.race_id.astype(str) + "#" + table.horse_id.astype(str)
    out = p.set_index(key)[OUT3].reindex(want).to_numpy(float)
    return out, len(p)


def main(argv=None):
    from scripts.stable_base2007 import second_stage_registered as R

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--output", type=Path, required=True)
    output = a.parse_args(argv).output.resolve()
    require(not output.exists(), "EXTENSION_OUTPUT_EXISTS")
    with ProcessPoolExecutor(max_workers=4) as pool:
        own_t, own_d, ext_t, ext_d = pool.map(_run, [("turf", True), ("dirt", True), ("turf", False), ("dirt", False)])
    table, shas = R.tape()
    flat = table.loc[table.track.ne("obstacle")].reset_index(drop=True)
    new = flat[[f"new_{h}" for h in R.HEADS]].to_numpy(float)
    own, count = joined(own_t, own_d, flat)
    gap = {t: float(np.abs(own - new)[flat.track.eq(t)].max()) for t in ("turf", "dirt")}
    print("own coefficients vs saved:", gap, flush=True)
    require(count == len(flat) and max(gap.values()) < 1e-9, "EXTENSION_DOES_NOT_REPRODUCE")
    scored = flat.loc[flat.half.ne("2024-01")].reset_index(drop=True)
    ext, count = joined(ext_t, ext_d, scored)
    require(count == len(scored) and np.isfinite(ext).all(), "EXTENSION_ROWS")
    code = {p: file_sha(ROOT / p) for p in ("scripts/stable_rollover2027/extension_check.py",
                                            "scripts/stable_base2007/second_stage_registered.py")}
    vl.register({
        "id": ID, "recorded": dt.date.today().isoformat(), "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "diagnostic", "question": "v29-v33 with the previous half-year's coefficients vs v24 (and vs refitted)",
        "periods": [{"from": "2024-07-01", "until": "2026-11-02"}], "comparisons": 2, "protocol": None,
        "frozen_before_scoring": True, "result": None, "decision": None, "source": str(output.relative_to(ROOT)),
        "approximate": False, "note": "rule fixed in the module's docstring before scoring; seen period",
    })
    base = scored[[*K, "half", "track", *R.LABELS]]

    def compare(before, mask=None):
        t = base.copy()
        for i, h in enumerate(R.HEADS):
            t[f"now_{h}"], t[f"cand_{h}"] = before[:, i], ext[:, i]
        return R.stage2.compare(t if mask is None else t.loc[mask])

    old, refit = (scored[[f"{arm}_{h}" for h in R.HEADS]].to_numpy(float) for arm in ("old", "new"))
    result = {name: {"all": compare(b), **{s: compare(b, base.track.eq(s)) for s in ("turf", "dirt")},
                     **{h: compare(b, base.half.eq(h)) for h in sorted(base.half.unique())}}
              for name, b in (("extended_vs_v24", old), ("extended_vs_refit", refit))}
    passed = all(result["extended_vs_v24"]["all"][m]["ci95"][1] < 0 for m in R.METRICS)
    report = seal({"schema": "stable-rollover2027-extension-check-v1", "tape": shas, "code": code, "reproduction_gap": gap,
                   "passed": passed, "result": result}, "report_sha")
    store = ArtifactStore(output)
    frame = scored[[*K, "half", "track"]].copy()
    frame[OUT3] = ext
    store.write_parquet("extended.parquet", frame)
    store.write_json("report.json", report)
    main_result = result["extended_vs_v24"]["all"]
    vl.close(ID, "IMPROVES" if passed else "NOT_CONFIRMED", {m: [x["delta"], *x["ci95"]] for m, x in main_result.items()},
             "extend the 2026-07 coefficients into 2027-H1" if passed else "do not extend")
    for name, parts in result.items():
        for part, r in parts.items():
            print(name, part, {m: [round(x["delta"], 5), *[round(y, 5) for y in x["ci95"]]] for m, x in r.items()})
    print("passed", passed)


if __name__ == "__main__":
    main()
