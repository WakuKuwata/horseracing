"""平地の補正の段に「2 着以内・3 着以内だけを学ぶ専用の段」を足す候補(2026-12-22)。

v34 の段は勝ち馬だけを学び、2 着以内・3 着以内には同じ点数を流用している(重み 0.8)。障害では、着内のラベルで学ぶ
専用の段を足すと着内の改善がはっきりした(obstacle_stage の small_place)。平地で同じことを測る。

- 専用の段:土台の着内のロジットから始める二値の木。入力は勝ち馬の段と同じ 156 列(当日のオッズなし)。
  採点する半期の段は、それより前の全部の半期(2011-01〜)の「起点より前だけで学習した土台の予測」と着順だけで学ぶ。
- 足し方:着内のロジット + a × 勝ち馬の段の点数 + b × 専用の段の点数。レースの合計は足す前に戻す。
  a = 0.8・b = 0 が今の v34 の形。1 着の確率は v34 のまま動かさない。
- 7 頭以下で「3 着以内」が 2 着以内と同じ値の予測では、足した後も同じ値にする。
- 順序(1 着 <= 2 着以内 <= 3 着以内)が崩れたレースは v34 の値に戻す。

決め方(点数を見る前に固定):
1. 形は 4 通り。土台の予測の上の 2020〜23 年で、2 着以内と 3 着以内の BCE の和が一番小さいもの。
2. a・b は、補正を通した予測(refit5 の芝・gap-five のダートの control_final)の 2022〜23 年で、着内ごとに選ぶ。
3. 進む条件:2022 年だけで選んだ形と重みが、2023 年で 2 着以内・3 着以内の両方の点推定を良くすること。

    live/.venv/bin/python -m scripts.stable_base2007.place_stage fit --period development --shape flat
    live/.venv/bin/python -m scripts.stable_base2007.place_stage develop --output artifacts/stable-base2007/place-stage/develop-v1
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

from . import second_stage as S
from . import second_stage_confirm as confirm
from . import second_stage_display, stage2
from . import second_stage_registered as R
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/place-stage"
CHAINED = {
    ("turf", 2022): "artifacts/jrdb-morning-dataset/refit5-v1/turf/2022.parquet",
    ("turf", 2023): "artifacts/jrdb-morning-dataset/refit5-v1/turf/2023.parquet",
    ("dirt", 2022): "artifacts/jrdb-morning-dataset/gap-five-v1/dirt/2022.parquet",
    ("dirt", 2023): "artifacts/jrdb-morning-dataset/gap-five-v1/dirt/2023.parquet",
}
PERIODS = {"development": tuple(f"{y}-{m}" for y in range(2020, 2024) for m in ("01", "07")), "target": R.TARGETS}
HEADS, LABELS = R.HEADS, R.LABELS
SHAPES = {
    "flat": {"rounds": 100, "params": {}},
    "long": {"rounds": 200, "params": {}},
    "small": {"rounds": 100, "params": {"num_leaves": 7, "min_data_in_leaf": 50}},
    "wide": {"rounds": 100, "params": {"num_leaves": 63, "min_data_in_leaf": 400}},
}
NOW = {"a": R.WEIGHTS[HEADS[1]], "b": 0.0}
GRID_A = tuple(np.round(np.arange(0.0, 1.21, 0.2), 1))
GRID_B = tuple(np.round(np.arange(0.0, 1.61, 0.2), 1))
SOURCES = "docs/validation-ledger/second-stage-registered-2024-2026.json"  # the 32 half-years, by sha


def _files():
    files = json.loads((ROOT / SOURCES).read_text())["sources"]
    require(all(file_sha(ROOT / f) == sha for f, sha in files.items()), "PLACE_STAGE_SOURCES")
    return list(files)


def frame():
    data, _, receipt = confirm.frame([str(ROOT / f) for f in _files()])
    return data, receipt["receipt_sha"]


def fit(period, shape, *, threads=5, home=HOME):
    """One file per half: the scores of the stages fitted on every earlier half. shape "win" is v34's own stage."""
    data, rows_sha = frame()
    columns = confirm.inputs()
    folder = Path(home) / "scores" / shape
    folder.mkdir(parents=True, exist_ok=True)
    targets = PERIODS[period]
    require(not any((folder / f"{h}.parquet").exists() for h in targets), "PLACE_STAGE_SCORES_EXIST")
    keys = data[["race_date", "race_id", "horse_id", "horse_number", "half"]]
    if shape == "win":
        add = second_stage_display.stage_add(data, columns, targets=targets)
        for half in targets:
            keys.loc[data.half.eq(half)].assign(win=add[data.half.eq(half)]).to_parquet(folder / f"{half}.parquet")
        return rows_sha
    spec = SHAPES[shape]
    params = {**S.PARAMS, **spec["params"], "objective": "binary", "num_threads": threads}
    x = S.matrix(data, columns)
    for half in targets:
        earlier, test = data.half.lt(half).to_numpy(), data.half.eq(half).to_numpy()
        out = keys.loc[test].copy()
        for head, label in zip(HEADS[1:], LABELS[1:], strict=True):
            p = data.loc[earlier, head].to_numpy(float)
            sample = lgb.Dataset(x.loc[earlier], data.loc[earlier, label].to_numpy(float), init_score=np.log(p / (1 - p)))
            out[label] = lgb.train(params, sample, spec["rounds"]).predict(x.loc[test], raw_score=True)
        out.to_parquet(folder / f"{half}.parquet")
    return rows_sha


def scores(shape, halves, home=HOME):
    f = pd.concat([pd.read_parquet(Path(home) / "scores" / shape / f"{h}.parquet") for h in halves], ignore_index=True)
    return f.set_index(R._key(f))


def attach(table, shape, halves, home=HOME):
    """Table order; exactly the same horses in both."""
    win, place = scores("win", halves, home), scores(shape, halves, home)
    key = R._key(table)
    require(key.is_unique and set(key) == set(win.index) == set(place.index), "PLACE_STAGE_ROWS")
    out = {"win": win.win.reindex(key).to_numpy(float)}
    return {**out, **{lab: place[lab].reindex(key).to_numpy(float) for lab in LABELS[1:]}}


def _logit(p):
    return np.log(p / (1 - p))


def _sums(logit, codes, target, n):
    """Newton form of second_stage.keep_sum, for the weight search only."""
    c = np.zeros(n)
    for _ in range(12):
        p = 1 / (1 + np.exp(-(logit + c[codes])))
        c += np.clip((target - np.bincount(codes, p, n)) / np.maximum(np.bincount(codes, p * (1 - p), n), 1e-9), -2, 2)
    return 1 / (1 + np.exp(-(logit + c[codes])))


def search(table, prefix, add, mask):
    """BCE of each place head over the a x b grid on `mask` (whole races)."""
    codes, uniques = pd.factorize(table.race_id[mask])
    out = {}
    for head, label in zip(HEADS[1:], LABELS[1:], strict=True):
        p = table.loc[mask, prefix + head].to_numpy(float)
        y = table.loc[mask, label].to_numpy(float)
        own = np.where(_same_places(table, prefix)[mask], add["top2"][mask], add[label][mask])
        total = np.bincount(codes, p, len(uniques))
        for a in GRID_A:
            for b in GRID_B:
                q = np.clip(_sums(_logit(p) + a * add["win"][mask] + b * own, codes, total, len(uniques)), 1e-9, 1 - 1e-9)
                out[(label, a, b)] = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
    return out


def best(losses, label):
    _, a, b = min((k for k in losses if k[0] == label), key=lambda k: (losses[k], k))
    return {"a": float(a), "b": float(b)}


def _same_places(table, prefix):
    """Rows of the races whose parent shows "top 3" equal to top 2 for every runner (7 runners or fewer)."""
    same = table[prefix + HEADS[1]].eq(table[prefix + HEADS[2]])
    return same.groupby(table.race_id).transform("all").to_numpy()


def move(table, prefix, add, mix):
    """v34's values and the candidate's: n x 3 each, plus counts. mix: {"top2": {a, b}, "top3": {a, b}}."""
    values = pd.DataFrame({h: table[prefix + h].to_numpy(float) for h in HEADS})
    values["race_id"] = race = table.race_id.to_numpy()
    now, _ = S.apply(values, add["win"], R.WEIGHTS)
    now = now[list(HEADS)].to_numpy(float)
    same = _same_places(table, prefix)
    out = now.copy()
    for i, label in enumerate(LABELS[1:], 1):
        p = values[HEADS[i]].to_numpy()
        shifted = 1 / (1 + np.exp(-(_logit(p) + mix[label]["a"] * add["win"] + mix[label]["b"] * add[label])))
        out[:, i] = S.keep_sum(shifted, race, pd.Series(p).groupby(race).sum())
    out[same, 2] = out[same, 1]
    crossed = (out[:, 0] > out[:, 1] + S.LIFT_LIMIT) | (out[:, 1] > out[:, 2] + S.LIFT_LIMIT)
    back = pd.Series(crossed).groupby(race).transform("any").to_numpy()
    out[:, 1] = np.maximum(out[:, 1], out[:, 0])
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])
    out[back] = now[back]
    return now, out, {"races": int(pd.unique(race).size), "races_kept_as_now": int(pd.unique(race[back]).size)}


def compare(table, now, cand):
    pair = table[["race_date", "race_id", "horse_id", "horse_number", "half", "track", *LABELS]].copy()
    for i, h in enumerate(HEADS):
        pair[f"now_{h}"], pair[f"cand_{h}"] = now[:, i], cand[:, i]
    return stage2.compare(pair), pair


def chained():
    """2022-2023 after the corrections (control_final), both surfaces, one row per horse."""
    parts = []
    for (track, _), path in CHAINED.items():
        raw = pd.read_parquet(ROOT / path)
        t = pd.DataFrame({k: raw[k].astype(str) for k in ("race_date", "race_id", "horse_id")})
        t["horse_number"], t["track"] = raw.horse_number.astype(int).to_numpy(), track
        for head, label, name in zip(HEADS, LABELS, ("win", "top2", "place"), strict=True):
            t[label] = raw[name].astype(int).to_numpy()
            t[f"new_{head}"] = raw[f"control_final_{name}"].to_numpy(float)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t["half"] = [R.half_of(d) for d in t.race_date]
    require(sorted(t.half.unique()) == list(PERIODS["development"][4:]), "PLACE_STAGE_CHAINED_HALVES")
    return t.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)


def _pick(base, base_adds, chain, chain_adds, base_mask, chain_mask):
    """The fixed rule: the shape on the foundation's rows, then a and b on the chained rows."""
    totals = {}
    for shape, add in base_adds.items():
        found = search(base, "", add, base_mask)
        totals[shape] = sum(min(v for k, v in found.items() if k[0] == label) for label in LABELS[1:])
    shape = min(totals, key=lambda k: (totals[k], k))
    found = search(chain, "new_", chain_adds[shape], chain_mask)
    return shape, {label: best(found, label) for label in LABELS[1:]}, totals


def develop(output, *, ledger=vl.LEDGER, today=None):
    output = Path(output).resolve()
    require(not output.exists(), "PLACE_STAGE_OUTPUT_EXISTS")
    data, rows_sha = frame()
    halves = PERIODS["development"]
    base = data.loc[data.half.isin(halves)].reset_index(drop=True)
    base["track"] = "flat"
    chain = chained()
    late = halves[4:]
    base_adds = {s: attach(base, s, halves) for s in SHAPES}
    chain_adds = {s: attach(chain, s, late) for s in SHAPES}
    first_base, first_chain = (t.race_date.astype(str).str[:4].astype(int).le(2022).to_numpy() for t in (base, chain))
    # the gate: everything chosen without 2023
    shape, mix, totals = _pick(base, base_adds, chain, chain_adds, first_base, first_chain)
    held = chain.loc[~first_chain].reset_index(drop=True)
    now, cand, counts = move(held, "new_", {k: v[~first_chain] for k, v in chain_adds[shape].items()}, mix)
    gate = compare(held, now, cand)[0]
    passed = all(gate[m]["delta"] < 0 for m in R.METRICS[1:])
    # the form that goes on
    final_shape, final_mix, final_totals = _pick(base, base_adds, chain, chain_adds, np.ones(len(base), bool), np.ones(len(chain), bool))
    curves = {}
    for s in SHAPES:
        b_now, b_cand, _ = move(base, "", base_adds[s], final_mix)
        c_now, c_cand, _ = move(chain, "new_", chain_adds[s], final_mix)
        curves[s] = {"foundation_2020_2023": compare(base, b_now, b_cand)[0], "chained_2022_2023": compare(chain, c_now, c_cand)[0]}
    report = seal({
        "schema": "stable-base2007-place-stage-develop-v1", "stage": "development (seen 2020-2023; not for adoption)",
        "gate": {"chosen_until": "2022-12", "shape": shape, "mix": mix, "shape_losses": totals, "scored": "2023 chained",
                 "result": gate, "apply": counts, "passed": passed},
        "final": {"shape": final_shape, "mix": final_mix, "shape_losses": final_totals},
        "every_shape_at_the_final_mix": curves, "rows_receipt_sha": rows_sha,
        "chained": {p: file_sha(ROOT / p) for p in CHAINED.values()},
        "code": {"scripts/stable_base2007/place_stage.py": file_sha(__file__)},
    }, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.note({
        "id": f"base2007-place-stage-{output.name}", "recorded": (today or dt.date.today()).isoformat(), "family": "stable-flat",
        "surfaces": ["turf", "dirt"], "role": "selection",
        "question": "development: place stages fitted on top2/top3 next to v34's winner stage (4 shapes, a x b weights)",
        "periods": [{"from": "2020-01-01", "until": "2024-01-01"}], "comparisons": len(SHAPES), "protocol": None,
        "frozen_before_scoring": False,
        "result": {"verdict": "OTHER", "label": None, "metrics": {m: [v["delta"], *v["ci95"]] for m, v in gate.items()}},
        "decision": "goes on to 2024-2026" if passed else "closed in development",
        "source": str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output), "approximate": False,
        "note": "metrics: chosen on data until 2022, scored on 2023 after the corrections",
    }, ledger)
    return report


def brief(result):
    return {m: [round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]] for m, v in result.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--period", required=True, choices=tuple(PERIODS))
    f.add_argument("--shape", required=True, choices=("win", *SHAPES))
    f.add_argument("--threads", type=int, default=5)
    sub.add_parser("develop").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "fit":
        print(a.shape, fit(a.period, a.shape, threads=a.threads))
        return
    r = develop(a.output)
    print(json.dumps({"gate": {**r["gate"], "result": brief(r["gate"]["result"])}, "final": r["final"],
                      "shapes": {s: {k: brief(v) for k, v in c.items()} for s, c in r["every_shape_at_the_final_mix"].items()}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
