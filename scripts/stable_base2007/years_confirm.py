"""過去走の読み方を 2012 年から学び直した形(run_years の long_more)を固定して、2026 年で 1 回だけ採点する。

候補:run_years で選ばれた形。2012-01〜2025-12 の全部で 1 組だけ学ぶ(古い年も同じ重さ)。木の本数は 2025 年で決め(400 本まで)、全部で学び直す。
相手:本番の v42 と同じ 1 組(deep_confirm の fixed。2019〜25 年で学んだ係数と木)。
場所:2026-01〜2026-11-01 の平地・登録版(v33)の上に v36 の形を足した値。2012〜18 年は学習に使ったので、確認には使わない。
入力:2026 年の走りの短評も入れる(本番と同じ。run_deep の確認のときは「不明」のままだった)。候補と相手で同じ入力を使う。

判定:次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED。
1. 1 着の差の点推定が 0 以下。(2,670 レースでは、見込みの −0.003 を区間で見分けられないので、悪化していないことだけを求める)
2. 2 着以内・3 着以内の差の 95% 上端が、どちらも 0 未満。
3. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。

注意:2026 年は前の候補の確認で何度も使った期間。この候補の学ぶ年・木の上限を決めるときには見ていない。

    live/.venv/bin/python -m scripts.stable_base2007.years_confirm words    # 2026 年の走りの短評を埋めた値
    live/.venv/bin/python -m scripts.stable_base2007.years_confirm learn    # 係数と木を 1 組だけ学ぶ
    live/.venv/bin/python -m scripts.stable_base2007.years_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.years_confirm score --output artifacts/stable-base2007/run-years/confirm-v1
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

from . import deep_confirm as DC
from . import deep_measure as DM
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_deep as D
from . import run_years as Y
from . import second_stage_registered as R
from . import skb_after
from . import skb_confirm as T
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
PROTOCOL = ROOT / "docs/validation-ledger/run-years-confirm-2026.json"
FIXED, WORDS = Y.HOME / "fixed", Y.HOME / "words-2026.npz"
ID = "run-reading-learned-from-2012-over-v42-form-2026"
RECENT, LATE = T.RECENT, ("2025-01", "2025-07")
CODE = (*Y.CODE, "scripts/stable_base2007/deep_confirm.py", "scripts/stable_base2007/years_confirm.py")


def chosen():
    r = json.loads((Y.HOME / "measure-v1/report.json").read_text())
    require(r["chosen"] == "long_more" and r["protocol_sha"] == F.protocol(Y.PROTOCOL)["protocol_sha"], "YEARS_CONFIRM_DEVELOPMENT")
    return r["report_sha"]


def words(path=WORDS):
    """The comment columns of the 2026 rows with the 2026 runs' comments in, on run_deep's own scale."""
    require(not path.exists(), "YEARS_WORDS_EXIST")
    data, _ = P.frame()
    r = D.table(data)
    i, there = D.at(data, r)
    t = pd.read_parquet(T.HOME / "runs.parquet")
    t = pd.concat([t[["race_id", "horse_id"]].astype(str), K.item_values(t)[D.WORDS]], axis=1)
    new = r[["race_id", "horse_id"]].merge(t, on=["race_id", "horse_id"], how="left", validate="one_to_one")[D.WORDS].to_numpy(float)
    recent, k = data.half.isin(RECENT).to_numpy(), [D.NEW.index(c) for c in D.WORDS]
    with np.load(D.HOME / "contents.npz") as z:
        value, known = z["value"][..., k], z["known"][..., k]
    old, filled, had = r[D.WORDS].to_numpy(float), np.zeros((recent.sum(), *value.shape[1:]), "float32"), np.zeros((recent.sum(), *value.shape[1:]), bool)
    for j in range(len(k)):
        raw = np.where(there, old[i, j], np.nan)
        mean, sd = np.nanmean(raw), np.nanstd(raw)
        scaled = lambda v, mean=mean, sd=sd: np.clip((v - mean) / sd, -4, 4)  # noqa: E731
        same = np.nan_to_num(scaled(raw)).astype("float32")
        require(np.abs(same - value[..., j]).max() < 1e-5 and np.array_equal(np.isfinite(raw), known[..., j]), "YEARS_WORDS_SCALE")
        v = scaled(np.where(there[recent], new[i[recent], j], np.nan))
        had[..., j], filled[..., j] = np.isfinite(v), np.nan_to_num(v)
    was = known[recent]
    require(np.abs(filled - value[recent])[was].max() < 1e-5 and had[was].all(), "YEARS_WORDS_CHANGED")
    np.savez(path, value=filled, known=had, columns=np.array(k), rows=R._key(data.loc[recent]).to_numpy().astype(str))
    return {"rows": int(recent.sum()), "known_before": round(float(was.sum() / there[recent].sum() / len(k)), 4), "known": round(float(had.sum() / there[recent].sum() / len(k)), 4)}


def learn(home=FIXED, threads=4):
    require(not home.exists(), "YEARS_FIXED_EXISTS")
    rows, form, x, t, today = Y.material()
    x, form, w = np.asarray(x), np.asarray(form), np.ones(len(rows))
    parts = Y.losses(rows, form, w)
    coefficients = {k: Y.pooled_fit(t, x, *parts[k][:2], threads=threads) for k in DM.KINDS}
    t = tuple(np.asarray(z) for z in t)
    start = {k: PM.score_of(v, t, x) for k, v in coefficients.items()}
    row, run, pairs = D.pairs(t, today, t[3] > 0)
    share = {k: D.shares(v[x.shape[1]:], t)[row, run] for k, v in coefficients.items()}
    del t
    late, rounds, models = rows.half.isin(LATE).to_numpy(), {}, {}

    def of(m, kind):
        loss, size, curve = Y.losses(rows.loc[m].reset_index(drop=True), form[m], w[m])[kind]
        k = m[row]
        return pairs[k], D.Tree((np.cumsum(m) - 1)[row[k]], share[kind][k], int(m.sum())), DM.from_(loss, start[kind][m]), curve, size

    for kind in DM.KINDS:
        rounds[kind] = int(np.argmin(Y.watched(of(~late, kind), of(late, kind)[:3], Y.MORE, threads)))
        require(rounds[kind] > 0, "YEARS_NO_TREES")
        models[kind] = D.boost(*of(np.ones(len(rows), bool), kind), rounds[kind], threads=threads)[0]
    body = {"arm": "both", "coefficients": {k: v.tolist() for k, v in coefficients.items()}, "rounds": rounds}
    home.mkdir(parents=True)
    for k, model in models.items():
        model.save_model(home / f"{k}.txt")
    (home / "fixed.json").write_text(json.dumps(body))
    return rounds


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "YEARS_CONFIRM_EXISTS")
    body, before = json.loads((FIXED / "fixed.json").read_text()), F.protocol(DC.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-run-years-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the v42 reading of past runs learned from 2012 (trees up to 400) beat the one in use, learned from 2019", "rounds": body["rounds"],
        "recent": list(RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": chosen(), "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], **{str(f.relative_to(ROOT)): file_sha(f) for f in (WORDS, T.HOME / "runs.parquet", *sorted(FIXED.iterdir()))}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-years/confirm-v1", "approximate": False,
        "note": "the period was used by earlier candidates; the form, the coefficients and the trees come from 2012-2025 only. The winner is only asked not to be worse"})
    return p["protocol_sha"]


def verdict(r):
    v = r["versus_base"]
    good = (v["winner_nll"]["delta"] <= 0 and all(v[m]["ci95"][1] < 0 for m in ("top2_bce", "top3_bce"))
            and not any(r[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS))
    return "IMPROVES" if good else "NOT_CONFIRMED"


def material():
    """(rows, v36 form, carry columns, run tensors, contents) of the scored rows; the inputs are the same for both forms."""
    data, _ = P.frame()
    recent = data.half.isin(RECENT).to_numpy()
    (t, x), key = PM.material(data, "pool"), pd.Index(R._key(data.loc[recent]))
    with np.load(D.HOME / "contents.npz") as z:
        new = [z[k][recent] for k in ("value", "known", "today")]
    with np.load(WORDS) as z:
        require(np.array_equal(z["rows"], key.to_numpy().astype(str)), "YEARS_WORDS_ROWS")
        new[0][..., z["columns"]], new[1][..., z["columns"]] = z["value"], z["known"]
    registered = R.tape()[0]
    rows = registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)].reset_index(drop=True)
    f = pd.read_parquet(T.HOME / "text.parquet")
    f.index = R._key(f)
    v36 = F.values(rows, "new_", RECENT, {"base": P.HOME}, f.reindex(R._key(rows)).reset_index(drop=True)[list(T.LABELS)])["base"]
    at = key.get_indexer(R._key(rows))
    require((at >= 0).all(), "YEARS_CONFIRM_ROWS")
    return rows, v36, x[recent][at], tuple(z[recent][at] for z in t), tuple(z[at] for z in new)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "YEARS_CONFIRM_OUTPUT_EXISTS")
    require(R.tape()[1] == p["tape"], "YEARS_CONFIRM_TAPE")
    rows, v36, x, t, new = material()
    v = {}
    for name, home in (("base", DC.FIXED), ("years", FIXED)):
        s = DC.scored(json.loads((home / "fixed.json").read_text()), home, x, t, new)
        v[name] = skb_after.direct(rows, v36, pd.DataFrame(s, columns=["win", "top3"]), 1.0)
    r = F.compared(rows, v, ("base", "years"))["years"]
    result = verdict(r)
    report = seal({"schema": "stable-base2007-run-years-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "races": int(rows.race_id.nunique()), **r}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {m: [z["delta"], *z["ci95"]] for m, z in r["versus_base"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for c in ("words", "learn", "freeze"):
        sub.add_parser(c)
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "learn":
        chosen()
        print(learn(threads=int(os.environ.get("OMP_NUM_THREADS", 4))))
    elif a.command != "score":
        print({"words": words, "freeze": freeze}[a.command]())
    else:
        r, label = score(a.output)
        print(r["verdict"], label, r["races"], *(f"\n  {k} {P.brief(r[k])}" for k in ("versus_base", "turf", "dirt")), *(f"\n  {h} {P.brief(z)}" for h, z in r["by_half"].items()))


if __name__ == "__main__":
    main()
