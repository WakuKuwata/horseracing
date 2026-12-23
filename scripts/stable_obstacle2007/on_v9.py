"""障害の K(当日の JRDB の指数 57 列)が、今の本番の v9 の上でも効くかを 2019〜26 年で測る(2026-12-23)。

K は 2011〜14 年の取り置きで確認済み(IMPROVES・CLEAN)、v7 までの補正の後でも確かめた。その後、本番は v9(v8 + 経験 2 戦の馬の段)に
替わったので、ここでは 土台 → v2〜v7 の補正 → v9 の段 まで通した値で比べる。

- 道は v9 を作ったときのもの(`rolling_surfaces.hurdle` の再生と `hurdle_rolling` の段)。係数はどの腕にも同じものをかける
  (本番も土台を替えて係数は凍結のまま)。土台の値だけが違う。
- 腕:control(今の土台)・k(K 入り)・k_stage(K 入り + 着順で学ぶ段を補正の前に置く。229 で確認済みの形)。
- 延長の腕(`*_ext`):土台も v9 の段も 1 つ前の半期のもの。2027 年前半に 7 月版をそのまま使う形を過去で真似る。
- 採点の前に、control が保存済みの v8・v9 と一致することを確かめる。
- 決め方は手順の `rule`。期間は v9 と K を選ぶのに使った既読。改善の大きさは主張せず、確認済みの改善が残るかだけを見る。

    live/.venv/bin/python -m scripts.stable_obstacle2007.on_v9 prepare
    live/.venv/bin/python -m scripts.stable_obstacle2007.on_v9 freeze --protocol docs/validation-ledger/obstacle-k-on-v9-2019-2026.json
    live/.venv/bin/python -m scripts.stable_obstacle2007.on_v9 run --protocol ... --output artifacts/stable-obstacle2007/on-v9/run-v1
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
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_rollover221 import turf_analogue as ta

from . import develop as D

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-obstacle2007/on-v9"
VALUES = HOME / "values-v1"
HEADS = list(D.HEADS)
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
ANCHORS = tuple(dt.date(y, m, 1) for y in range(2019, 2027) for m in (1, 7))
ARMS = ("control", "k", "k_stage")
EXTENDED = ("control_ext", "k_ext")
RECENT = "2024-01-01"
CODE = ("scripts/stable_obstacle2007/on_v9.py", "scripts/stable_obstacle2007/develop.py",
        "scripts/stable_obstacle2007/materials.py", "scripts/rolling_surfaces/hurdle.py",
        "scripts/hurdle_rolling/model.py", "scripts/hurdle_rolling/train.py", "scripts/hurdle_rolling/history.py",
        "scripts/stable_base1999/obstacle_stage.py", "scripts/stable_base1999/obstacle_stage_confirm.py",
        "scripts/stable_base1999/obstacle_stage_display.py", "scripts/stable_rollover221/turf_analogue.py",
        "scripts/validation_ledger.py")
COMPARISONS = {  # name: (before, after)
    "k_on_v9": ("control", "k"), "stage_on_k": ("k", "k_stage"), "k_extended": ("control_ext", "k_ext")}
RULE = ("each comparison on its own at the displayed (v9) level: the confirmed gain REMAINS if the winner NLL interval "
        "(95%) is below 0, the top-2 and top-3 BCE point estimates are <= 0 with lower bounds <= 0, and the winner NLL "
        f"point estimate from {RECENT} on is <= 0; HARM if any lower bound is above 0; else NOT_SHOWN. "
        "stage_on_k and k_extended are read only if k_on_v9 REMAINS")


def _before(anchor):
    return dt.date(anchor.year - 1, 7, 1) if anchor.month == 1 else dt.date(anchor.year, 1, 1)


def _init_extended(name):
    D._init(D.ROWS, name)


@threadpool_limits.wrap(limits=1)
def _late(anchor):
    """The foundation fitted for the half before `anchor`, applied to the half that starts at `anchor`."""
    rows = D._STATE["rows"]
    model, spec = D._fit(rows, _before(anchor), D._STATE["recipe"], D._STATE["numeric"], D._STATE["params"])
    rules = D.stp.period(anchor, D.stp.policy())
    D.require(spec["trained"][1] < spec["rules"]["results_through"] < rules["anchor"], "OBSTACLE_EXTENDED_WINDOW")
    held = rows.loc[rows.race_date.ge(rules["anchor"]) & rows.race_date.lt(rules["next_anchor"])]
    p = D.hurdle.training._probabilities(model, held, spec)
    return held[KEYS].reset_index(drop=True).assign(**{h: p[:, i] for i, h in enumerate(HEADS)})


def _staged():
    """K foundation + the confirmed stage (229's order: before v2-v7), each half from the earlier halves only."""
    from scripts.stable_base1999 import obstacle_stage as O
    from scripts.stable_base1999 import obstacle_stage_confirm as OC
    from scripts.stable_base1999 import obstacle_stage_display as OD
    from scripts.stable_base2007 import second_stage_confirm as SC

    data, columns = OD.frame()
    spec = O.VARIANTS[OC.CANDIDATE["development_variant"]]
    halves = tuple(h for h in sorted(data.half.unique()) if h >= OD.STAGE_HALVES[0])
    add, _ = O.stage_scores(data, columns, halves, spec)
    cand, weights, _ = SC.adjust(data, add, {"win": OC.CANDIDATE["win_weights"], "place": O.FIRST_WEIGHTS["place"]})
    adds = {h: O.place_scores(data, columns, halves, spec, h, lab)
            for h, lab in zip(O.HEADS[1:], O.LABELS[1:], strict=True)}
    made = O.with_place(data, cand.reset_index(drop=True), adds, OC.CANDIDATE["place_stage"]["weight"])
    rows = data.loc[add.notna(), KEYS].reset_index(drop=True)
    D.require(rows[D.KEYS].equals(made[D.KEYS]), "OBSTACLE_STAGE_ROWS")
    out = rows.assign(**{h: made[h].to_numpy() for h in HEADS})
    for half in OD.CHAIN_HALVES:  # the values 229 confirmed
        old = pd.read_parquet(OD.FOUNDATION / f"predictions/{half}-01.parquet")
        new = old[D.KEYS].merge(out, on=D.KEYS, how="left", validate="one_to_one")
        D.require(np.array_equal(old[HEADS].to_numpy(float), new[HEADS].to_numpy(float)), f"OBSTACLE_STAGE_PARITY: {half}")
    return out, weights[HEADS[0]]


@threadpool_limits.wrap(limits=1)
def _field(job):
    """v9's layer over one half for several arms; `used` names the half whose coefficients are applied."""
    scored, used, card, raws, prepared = job
    from horseracing_training import field_anchor as a

    from scripts.hurdle_rolling import model, train

    proof, gate, _ = train.approved()
    models, params = train.pack(used, proof, gate), train.export.export_anchor(used)
    out, kept = {arm: raw.copy() for arm, raw in raws.items()}, {arm: 0 for arm in raws}
    for _, field in card.groupby("race_id", sort=False):
        frame = a.features(field, prepared)
        for arm, raw in raws.items():
            base = raw[field.index]
            try:
                out[arm][field.index] = model.predict(frame, a.anchor(frame, base, params), models)
            except ValueError as error:  # production then writes no v9 for the race; v8 is kept here
                D.require(str(error) in ("HURDLE_FIELD_JOINT_CONVERGENCE", "HURDLE_FIELD_BALANCE"), "OBSTACLE_V9_ERROR")
                kept[arm] += 1
    return scored, used, out, kept


def _line(rows, frame):
    joined = rows[D.KEYS].merge(frame.astype({k: rows[k].dtype for k in D.KEYS})[[*D.KEYS, *HEADS]], on=D.KEYS,
                                how="left", validate="one_to_one")
    D.require(joined[HEADS].notna().all().all(), "OBSTACLE_ARM_ROWS")
    return joined[HEADS].to_numpy(float)


def prepare(output=VALUES, workers=6):
    """Every arm's v8- and v9-level values, after the control has reproduced the saved ones. No outcome is scored."""
    from horseracing_training import field_anchor as a

    from scripts.hurdle_rolling import history, model, train
    from scripts.rolling_surfaces import hurdle as H

    D.require(not Path(output).exists(), "OBSTACLE_OUTPUT_EXISTS")
    signed = H.c.sealed(H.c.read(H.OUT / "inputs.json"), "input_sha")
    D.require(all(H.c.file_sha(H.OUT / n) == sha for n, sha in signed["files"].items()), "OBSTACLE_CHAIN_INPUTS")
    rows, data = pd.read_parquet(H.OUT / "cards.parquet"), dict(np.load(H.OUT / "projection.npz"))
    foundation = {"control": pd.concat([pd.read_parquet(D.ROWS / f"base/{x}.parquet") for x in ANCHORS]),
                  "k": pd.concat([pd.read_parquet(D.HOME / f"runs/k-v1/predictions/{x}.parquet") for x in ANCHORS])}
    foundation["k_stage"], weights = _staged()
    foundation["k_stage"] = foundation["k_stage"].loc[foundation["k_stage"].race_date.ge(str(ANCHORS[0]))]
    for arm, name in zip(EXTENDED, ("control", "k"), strict=True):
        with ProcessPoolExecutor(workers, initializer=_init_extended, initargs=(name,)) as pool:
            foundation[arm] = pd.concat(pool.map(_late, ANCHORS[1:]))
    later = rows.race_date.ge(str(ANCHORS[1])).to_numpy()
    raw = {arm: _line(rows, f) for arm, f in foundation.items() if arm in ARMS}
    for arm in EXTENDED:
        raw[arm] = raw["control"].copy()  # the first half has no earlier fit here and is never scored
        raw[arm][later] = _line(rows.loc[later], foundation[arm])
    D.require(np.array_equal(raw["control"], data["raw"]), "OBSTACLE_FOUNDATION_PARITY")

    _, _, frozen, _ = H.s.graph._frozen({})
    project = H.Projection(rows, data, signed["bridge"])
    stamps = rows.race_date.map(H.study.prior._anchor)
    v8 = {arm: np.full_like(data["raw"], np.nan) for arm in raw}
    held = {}
    with patch.object(H.early.research, "_form", project.form):
        for anchor in ANCHORS:
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            theta = H.vintage(anchor.year, {}) if anchor.year < 2024 else frozen
            support = {}
            for arm in raw:
                probs, missing = H.checked(card, raw[arm][mask], theta, project)
                v8[arm][mask], support[arm] = probs["v7"], {s: sorted(m) for s, m in missing.items()}
            D.require(all(s == support["control"] for s in support.values()), f"OBSTACLE_SUPPORT_DRIFT: {anchor}")
            held[str(anchor)] = {s: len(m) for s, m in support["control"].items()}

    study = train.study
    panel = pd.read_parquet(study.pool.OUT / "panel.parquet")
    base = pd.read_parquet(study.inp.b.OUT / "panel.parquet", columns=[*study.n.K, "p1", "p2", "p3"])
    golden = pd.DataFrame(np.load(study.OUT / "predictions.npz")[model.RECIPE], columns=["g1", "g2", "g3"])
    late = panel.loc[panel.race_date.ge("2018")].reset_index(drop=True)
    D.require(len(golden) == len(late) and base[study.n.K].equals(panel[study.n.K]), "OBSTACLE_V9_RECORD")
    late = pd.concat([late, golden], axis=1)
    order = rows[["race_id", "horse_number"]].reset_index(drop=True)
    card = order.merge(late, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    saved = order.merge(base[["race_id", "horse_number", "p1", "p2", "p3"]], on=["race_id", "horse_number"], how="left",
                        validate="one_to_one")[["p1", "p2", "p3"]].to_numpy(float)
    gap8 = float(np.abs(saved - v8["control"]).max())
    D.require(gap8 < 1e-9, f"OBSTACLE_V8_PARITY: {gap8}")

    prepared = a.prepare(history.build({}))
    jobs = []
    for anchor in ANCHORS:
        mask = stamps.eq(anchor).to_numpy()
        part = card.loc[mask].reset_index(drop=True)
        jobs.append((str(anchor), str(anchor), part, {arm: v8[arm][mask] for arm in ARMS}, prepared))
        if anchor != ANCHORS[0]:
            jobs.append((str(anchor), str(_before(anchor)), part, {arm: v8[arm][mask] for arm in EXTENDED}, prepared))
    v9, kept = {arm: v.copy() for arm, v in v8.items()}, {}
    with ProcessPoolExecutor(workers) as pool:
        for scored, used, out, stay in pool.map(_field, jobs):
            mask = stamps.eq(dt.date.fromisoformat(scored)).to_numpy()
            for arm, values in out.items():
                v9[arm][mask] = values
            kept[f"{scored}<-{used}"] = stay
    size = rows.groupby("race_id").race_id.transform("size").to_numpy()
    mine = v9["control"].copy()
    mine[size < 8, 2] = mine[size < 8, 1]  # the study's paid-place convention
    gap9 = float(np.abs(mine - card[["g1", "g2", "g3"]].to_numpy(float)).max())
    D.require(gap9 < 1e-9, f"OBSTACLE_V9_PARITY: {gap9}")
    D.require(all(np.isfinite(v).all() and (np.diff(v, axis=1) >= -1e-12).all() for v in v9.values()), "OBSTACLE_V9_HEADS")

    table = rows[KEYS].reset_index(drop=True)
    for level, arms in (("raw", raw), ("v8", v8), ("v9", v9)):
        for arm, values in arms.items():
            table = table.assign(**{f"{level}_{arm}_{h}": values[:, i] for i, h in enumerate(HEADS)})
    store = ArtifactStore(Path(output))
    store.write_parquet("values.parquet", table)
    receipt = seal({"schema": "stable-obstacle2007-on-v9-values-v1", "races": int(rows.race_id.nunique()),
                    "runners": len(rows), "from": rows.race_date.min(), "through": rows.race_date.max(),
                    "values_sha256": file_sha(Path(output) / "values.parquet"), "v8_parity_gap": gap8, "v9_parity_gap": gap9,
                    "chain_fallback_races": held, "v9_kept_as_v8": kept, "stage_win_weights": weights,
                    "chain_inputs_sha": signed["input_sha"], "code": {p: file_sha(ROOT / p) for p in CODE}}, "receipt_sha")
    store.write_json("receipt.json", receipt)
    return receipt


def freeze(path):
    path = Path(path)
    D.require(not path.exists(), "OBSTACLE_PROTOCOL_EXISTS")
    receipt = json.loads((VALUES / "receipt.json").read_text())
    protocol = seal({
        "schema": "stable-obstacle2007-on-v9-protocol-v1", "frozen": True, "frozen_on": dt.date.today().isoformat(),
        "stage1": ["confirm-stable-obstacle-2011-2014-k", "confirm-stable-obstacle-2011-2017-obstacle-stage-small-place"],
        "values_receipt_sha": receipt["receipt_sha"], "values_sha256": receipt["values_sha256"],
        "period": {"from": "2019-01-01", "until": "2026-11-02"}, "extended_period_from": str(ANCHORS[1]),
        "comparisons": {k: {"before": a, "after": b} for k, (a, b) in COMPARISONS.items()}, "decision_level": "v9",
        "interval": {"method": "paired difference, days resampled within each half-year", "two_sided_level": 0.95,
                     "draws": ta.DRAWS, "seed": ta.SEED},
        "metrics": list(ta.METRICS), "rule": RULE, "code": {p: file_sha(ROOT / p) for p in CODE}}, "protocol_sha")
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=1) + "\n")
    return protocol["protocol_sha"]


def _frames(table, level, arm, first):
    t = table.loc[table.race_date.ge(first)].reset_index(drop=True)
    half = np.where(t.race_date.str[5:7] < "07", t.race_date.str[:4] + "-01-01", t.race_date.str[:4] + "-07-01")
    made = t[KEYS].assign(**{h: t[f"{level}_{arm}_{h}"] for h in HEADS})
    return {k: g.reset_index(drop=True) for k, g in made.groupby(half)}


def decide(pooled, recent):
    if any(pooled[m]["ci95"][0] > 0 for m in ta.METRICS):
        return "HARM"
    win, *place = ta.METRICS
    good = (pooled[win]["ci95"][1] < 0 and all(pooled[m]["delta"] <= 0 for m in place) and recent[win]["delta"] <= 0)
    return "REMAINS" if good else "NOT_SHOWN"


def run(protocol_path, output, *, ledger=vl.LEDGER):
    protocol, output = json.loads(Path(protocol_path).read_text()), Path(output).resolve()
    D.require(protocol == seal({k: v for k, v in protocol.items() if k != "protocol_sha"}, "protocol_sha"), "OBSTACLE_PROTOCOL_SHA")
    changed = [p for p, sha in protocol["code"].items() if file_sha(ROOT / p) != sha]
    D.require(not changed, f"OBSTACLE_CODE_CHANGED: {changed}")
    D.require(file_sha(VALUES / "values.parquet") == protocol["values_sha256"], "OBSTACLE_VALUES_CHANGED")
    D.require(not output.exists(), "OBSTACLE_OUTPUT_EXISTS")
    table, (rows, _) = pd.read_parquet(VALUES / "values.parquet"), D._load()
    ids = {}
    for name, (before, after) in COMPARISONS.items():
        first = str(ANCHORS[1]) if before in EXTENDED else str(ANCHORS[0])
        ids[name] = vl.register({
            "id": f"obstacle-{name.replace('_', '-')}-2019-2026", "recorded": dt.date.today().isoformat(),
            "family": "stable-obstacle", "surfaces": ["obstacle"], "role": "confirmation",
            "question": f"at the displayed v9 level: {after} vs {before}",
            "periods": [{"from": first, "until": protocol["period"]["until"]}], "comparisons": 1,
            "protocol": protocol["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
            "source": str(output.relative_to(ROOT)), "approximate": False,
            "note": "does a confirmed gain survive on today's production layer; seen period, its size is not claimed"}, ledger)
    result = {}
    for name, (before, after) in COMPARISONS.items():
        first = str(ANCHORS[1]) if before in EXTENDED else str(ANCHORS[0])
        levels = {lv: D.compare(rows, _frames(table, lv, before, first), _frames(table, lv, after, first))
                  for lv in ("raw", "v8", "v9")}
        recent = D.compare(rows, _frames(table, "v9", before, RECENT), _frames(table, "v9", after, RECENT))
        shown = levels["v9"]["pooled"]
        outcome = decide(shown, recent["pooled"])
        result[name] = {"outcome": outcome, **levels, "v9_recent": recent}
        vl.close(ids[name], "HARM" if outcome == "HARM" else "OTHER" if outcome == "REMAINS" else "NOT_CONFIRMED",
                 {m: [v["delta"], *v["ci95"]] for m, v in shown.items()}, f"at the v9 level: {outcome}", ledger)
    report = seal({"schema": "stable-obstacle2007-on-v9-report-v1", "protocol_sha": protocol["protocol_sha"],
                   "result": result}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("freeze").add_argument("--protocol", required=True)
    r = sub.add_parser("run")
    r.add_argument("--protocol", required=True)
    r.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.action == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False, indent=1))
    elif a.action == "freeze":
        print(freeze(a.protocol))
    else:
        for name, x in run(a.protocol, a.output)["result"].items():
            print(name, x["outcome"], x["v9"]["races"])
            for lv in ("raw", "v8", "v9", "v9_recent"):
                wins = [h["winner_nll"] for h in x[lv]["by_half"].values()]
                print("  ", lv, {m: [round(v["delta"], 5), *[round(y, 5) for y in v["ci95"]]] for m, v in x[lv]["pooled"].items()},
                      f"{sum(w < 0 for w in wins)}/{len(wins)}")


if __name__ == "__main__":
    main()
