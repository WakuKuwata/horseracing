"""父・母父・母の産駒が「市場の見込みをどれだけ上回って勝ってきたか」を、v44 の形の上に足すと良くなるか(2026-12-23・開発)。

列は 197 の B(scripts/jrdb_loop_probe197/features_b.py)と同じ。1 着の数 − 確定オッズの見込みの数を、頭数 + 50 で割る。
対象のレースの 7 日以上前の走だけを数え、対象の馬自身の走は除く。当日のオッズは使わない。

- base(相手):v44 の形(run_years の long_more の点数)。
- control:base に、血統の列を入れない小さな木を足す(どの案も持つ 7 列だけ:芝ダート・距離・競馬場・頭数・今の形の 1 着と 3 着以内の確率・その馬の過去の平地の走数)。採らない。
- sire / blood:7 列に、父の 10 列 / 父・母父・母の 18 列を足した木を足す。

学び方は出走条件の測定(entry_measure)と同じ:2012 年から採点する半期の前まで・出発点は v44 の足し算の点数・木の本数は直前の 2 半期・重みは 1。
**本番の扱い:足した後に確率の順序が崩れる(1 着 > 2 着以内、または 2 着以内 > 3 着以内)レースは、相手の値のままにして採点する。**
採点は 2022-01〜2025-12。

合格の条件(案が 2 つなので、1 着の区間は 97.5% 相当に広げて見る。95% の幅の 1.1436 倍):
1. 1 着の差の、広げた上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。2024 年と 2025 年はどちらも 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
5. control との 1 着の差の 95% 上端が 0 未満。
合格した中で 1 着の差が一番小さい案を選ぶ。合格がなければ採らない。

注意:**この列は、2022〜25 年の v44 のずれと 38 列の関係を見て選んだ(計画書 §30.3)。同じ年の採点は甘く出る。** 通っても、2026 年での確かめが要る。

    live/.venv/bin/python -m scripts.stable_base2007.sire_measure arrays
    live/.venv/bin/python -m scripts.stable_base2007.sire_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.sire_measure fit --arm sire --halves 2022-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.sire_measure score --output artifacts/stable-base2007/sire/measure-v1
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

from . import deep_measure as DM
from . import entry_measure as E
from . import flow_measure as F
from . import place_stage as P
from . import run_deep as D
from . import run_years as Y
from . import second_stage_registered as R
from . import skb_after
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/sire"
COLUMNS = ROOT / "artifacts/jrdb-loop-probe197/features/B.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/sire-develop-2022-2025.json"
ID = "progeny-record-over-v44-form-2022-2025"
HALVES, LATE, WIDER = Y.HALVES, Y.LATE, 1.1436
CONTEXT = (*E.CONTEXT, "own_runs")
PREFIX = "jrdb197_b_"
ARMS = {"control": (), "sire": ("sire_",), "blood": ("sire_", "damsire_", "dam_")}
CANDIDATES = ("sire", "blood")
CODE = (*E.CODE, "scripts/jrdb_loop_probe197/features_b.py", "scripts/jrdb_loop_probe197/common.py", "scripts/stable_base2007/sire_measure.py")


def columns(rows, context, table):
    """(names, float32 matrix) of `rows`: CONTEXT, then the progeny columns without their prefix."""
    key, names = ["race_id", "horse_id"], [c for c in table.columns if c.startswith(PREFIX)]
    q = rows[key].astype(str).merge(table[[*key, *names]].astype(dict.fromkeys(key, str)), on=key, how="left", validate="one_to_one", indicator="found")
    require(len(q) == len(rows) and (q.found == "both").all() and context.shape == (len(rows), len(CONTEXT)), "SIRE_ROWS")
    return [*CONTEXT, *(n.removeprefix(PREFIX) for n in names)], np.column_stack([context, q[names].to_numpy(float)]).astype("float32")


def context_of(names, x):
    return x[:, [*range(len(E.CONTEXT)), names.index("b_horse_n")]]


def arrays(home=HOME):
    require(not home.exists(), "SIRE_EXISTS")
    names = json.loads((E.HOME / "names.json").read_text())
    made, x = columns(pd.read_parquet(Y.HOME / "rows.parquet"), context_of(names, np.load(E.HOME / "x.npy", mmap_mode="r")), pd.read_parquet(COLUMNS))
    home.mkdir(parents=True)
    np.save(home / "x.npy", x)
    (home / "names.json").write_text(json.dumps(made))
    return {"rows": len(x), "columns": made}


def used(names, arm):
    return [i for i, n in enumerate(names) if n in CONTEXT or n.startswith(ARMS[arm] or ("-",))]


def fit(arm, halves, home=HOME, threads=4):
    rows, form = pd.read_parquet(Y.HOME / "rows.parquet"), np.load(Y.HOME / "form.npy")
    names = json.loads((home / "names.json").read_text())
    use, folder = used(names, arm), home / "develop" / arm
    x = np.load(home / "x.npy", mmap_mode="r")[:, use]
    folder.mkdir(parents=True, exist_ok=True)
    for half in halves:
        require(not (folder / f"{half}.parquet").exists(), "SIRE_FIT_EXISTS")
        a, b = E.before(rows, half)
        train, start = rows.iloc[:a].reset_index(drop=True), np.load(E.HOME / "starts" / f"{half}.npy")
        last = sorted(train.half.unique())[-2:]
        late = train.half.isin(last).to_numpy()
        s = pd.concat([pd.read_parquet(E.scored(h)) for h in last], ignore_index=True)
        s = s.set_index(R._key(s)).reindex(R._key(train.loc[late]))[list(DM.KINDS)].to_numpy(float)
        require(np.isfinite(s).all(), "SIRE_LATE_ROWS")
        models, rounds = E.learned(x[:a], train, form[:a], start[:a], late, s, threads)
        out = rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str)
        out = out.assign(**{k: m.predict(x[a:b], raw_score=True, num_threads=threads) if m else 0.0 for k, m in models.items()})
        gain = {k: dict(sorted(zip([names[i] for i in use], m.feature_importance("gain").round().tolist(), strict=True), key=lambda v: -v[1])) if m else {}
                for k, m in models.items()}
        (folder / f"{half}.json").write_text(json.dumps({"rounds": rounds, "gain": gain}))
        out.to_parquet(folder / f"{half}.parquet", index=False)
        print(dt.datetime.now().strftime("%H:%M:%S"), arm, half, rounds, flush=True)


def shown(rows, base, moved):
    """(`moved` with every race whose order breaks left as `base`, number of such races): what production would show."""
    race = pd.factorize(rows.race_id)[0]
    broken = np.zeros(race.max() + 1, bool)
    np.logical_or.at(broken, race, (moved[:, 0] > moved[:, 1]) | (moved[:, 1] > moved[:, 2]))
    return np.where(broken[race][:, None], base, moved), int(broken.sum())


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (HOME / "develop").exists(), "SIRE_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-sire-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does the record of the sire's (and dam side's) other foals against the market's expectation add to v44's form",
        "arms": {"candidates": list(CANDIDATES), "control": "control", "reference": "v44's form"}, "columns": json.loads((HOME / "names.json").read_text()),
        "trees": D.TREE, "rounds_at_most": E.MOST, "patience": Y.PATIENCE, "interval_wider": WIDER, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            HOME / "x.npy", HOME / "names.json", Y.HOME / "rows.parquet", Y.HOME / "form.npy", *(E.HOME / "starts" / f"{h}.npy" for h in HALVES),
            *(E.scored(h) for h in ("2021-01", "2021-07", *HALVES)))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2012-01-01", "until": "2026-01-01"}], "comparisons": len(CANDIDATES), "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/sire/measure-v1", "approximate": False,
        "note": "seen period; development only. The columns were chosen by looking at v44's residuals in the same years (38 columns)"})
    return body["protocol_sha"]


def passes(own, late, years, control):
    v = own["versus_base"]
    delta, (low, high) = v["winner_nll"]["delta"], v["winner_nll"]["ci95"]
    require(low <= delta <= high, "SIRE_INTERVAL")
    down = {y: z["winner_nll"]["delta"] < 0 for y, z in years.items()}
    return bool(delta + (high - delta) * WIDER < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(down.values()) >= 3 and down["2024"] and down["2025"]
                and late["versus_base"]["winner_nll"]["delta"] < 0 and control["winner_nll"]["ci95"][1] < 0)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "SIRE_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    read = lambda files: (lambda s: s.set_index(R._key(s))[list(DM.KINDS)])(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))  # noqa: E731
    base = read([E.scored(h) for h in HALVES])
    scores = {"base": base, **{a: base + read([HOME / "develop" / a / f"{h}.parquet" for h in HALVES]).reindex(base.index) for a in ARMS}}
    require(all(s.index.is_unique and s.notna().all().all() for s in scores.values()), "SIRE_KEYS")
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out, years, control, kept = {}, {}, {}, {}
    for name, q, prefix, halves in (("foundation_2022_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, v = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], {}
        for a, s in scores.items():
            s = s.reindex(R._key(q))
            require(s.win.notna().all(), "SIRE_ROWS")
            v[a] = skb_after.direct(q, v36, pd.DataFrame({"win": s.win.to_numpy(), "top3": s.place.to_numpy()}), 1.0)
            if a != "base":
                v[a], kept[f"{name}:{a}"] = shown(q, v["base"], v[a])
        out[name] = F.compared(q, v, ("base", *ARMS))
        if not years:
            year = q.half.str[:4].to_numpy()
            years = {a: {y: P.compare(q.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in ARMS}
            control = {a: P.compare(q, v["control"], v[a])[0] for a in CANDIDATES}
    own, late = out["foundation_2022_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a], years[a], control[a])]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    fits = {a: {h: json.loads((HOME / "develop" / a / f"{h}.json").read_text()) for h in HALVES} for a in ARMS}
    report = seal({"schema": "stable-base2007-sire-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen,
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "verdict": "CONTINUE" if good else "CLOSED", "by_year": years,
                   "races_kept_as_base": kept, "versus_control": control, "fits": fits, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("arrays", "freeze"):
        sub.add_parser(name)
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=ARMS)
    f.add_argument("--halves", required=True, nargs="+", choices=HALVES)
    f.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command in ("arrays", "freeze"):
        print({"arrays": arrays, "freeze": freeze}[a.command]())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.arm, a.halves, threads=a.threads)
    else:
        r = score(a.output)
        print(r["verdict"], r["chosen"], r["passed"], r["races"], r["races_kept_as_base"])
        for name in ("foundation_2022_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
        for arm in ARMS:
            print(arm, {h: v["rounds"] for h, v in r["fits"][arm].items()}, *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
        for arm, v in r["versus_control"].items():
            print(arm, "versus control", P.brief(v))


if __name__ == "__main__":
    main()
