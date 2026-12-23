"""過去走の読み方(run_deep の both = 本番 v42 の形)を、2012〜18 年も入れて学び直すと良くなるか。形も中身も変えず、学ぶ年だけを変える(2026-12-23)。

- short(相手):今の形。2019 年から、採点する半期の前までで学ぶ(run_deep の開発の both の点数をそのまま使う)。
- long:2012 年から学ぶ。ほかは short と同じ(木は 150 本まで)。
- long_more:long と同じ足し算の点数で、木は 400 本まで。
- fade:2012 年から学ぶが、古いレースほど軽くする(4 年で半分)。木は 150 本まで。

2012〜18 年の土台の値(S+K の予測+段+文章の点数)は、どれもその半期より前だけで学んだもの(skb_confirm の old)。未来の年は混ざらない。
採点は 2022-01〜2025-12(8 つの半期・それぞれより前だけで学ぶ)。木の本数は、直前の 2 つの半期で決める(run_deep と同じ)。

合格の条件(案が 3 つなので、1 着の区間は 98.3% 相当に広げて見る。95% の幅の 1.2214 倍):
1. 1 着の差の、広げた上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
合格した中で 1 着の差が一番小さい案を選ぶ。合格がなければ採らない。

注意:採点する年も学ぶ年も、前に何度も見た年。ここは開発だけで、採否は 2026 年で別に確かめる。

    live/.venv/bin/python -m scripts.stable_base2007.run_years arrays
    live/.venv/bin/python -m scripts.stable_base2007.run_years freeze
    live/.venv/bin/python -m scripts.stable_base2007.run_years fit --arm long --halves 2022-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.run_years score --output artifacts/stable-base2007/run-years/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_measure as DM
from . import flow_measure as F
from . import place_stage as P
from . import pool_measure as PM
from . import run_deep as D
from . import run_pool as RP
from . import second_stage_registered as R
from . import skb_after
from . import skb_confirm as T
from . import skb_measure as M
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/run-years"
PROTOCOL = ROOT / "docs/validation-ledger/run-years-develop-2022-2025.json"
ID = "run-reading-learned-from-2012-2022-2025"
ALL = (*T.OLD, *M.HALVES)
HALVES, LATE = M.HALVES[6:], M.HALVES[-4:]  # scored; the registered tape's part of them
FITS = ("long", "fade")
CANDIDATES = ("long", "long_more", "fade")
CAP, MORE, PATIENCE, FADE_YEARS, WIDER = D.ROUNDS, 400, 80, 4.0, 1.2214
PARTS = ("value", "known", "context", "there", "today", "extra", "form")
CHUNK = 8192
CODE = (*DM.CODE, "scripts/stable_base2007/skb_confirm.py", "scripts/stable_base2007/run_years.py")


# ---------------------------------------------------------------- the material
def arrays(home=HOME):
    """The rows of 2012-2025 in race order with their run tensors, carry columns and v36-form values, as files the fits map into memory."""
    require(not home.exists(), "YEARS_EXISTS")
    data, _ = P.frame()
    known = data.half.isin(ALL).to_numpy()
    rows = data.loc[known].reset_index(drop=True)
    require(rows.half.is_monotonic_increasing, "YEARS_ORDER")
    note = pd.read_parquet(T.HOME / "text.parquet")
    note.index = R._key(note)
    form = []
    for halves, of in ((T.OLD, T.HOME / "old"), (M.HALVES, M.home("base"))):
        q = rows.loc[rows.half.isin(halves)].reset_index(drop=True)
        text = note.reindex(R._key(q)).reset_index(drop=True)[list(T.LABELS)] if halves == T.OLD else WM.text(q)
        form.append(F.values(q, "", halves, {"base": of}, text)["base"])
    t, x = PM.material(data, "pool")
    with np.load(D.HOME / "contents.npz") as z:
        new = tuple(z[k][known] for k in ("value", "known", "today"))
    t = DM.widened(tuple(a[known] for a in t), new)
    home.mkdir(parents=True)
    for name, a in zip(PARTS, (*t, new[2], x[known], np.concatenate(form)), strict=True):
        require(len(a) == len(rows), "YEARS_LENGTH")
        np.save(home / f"{name}.npy", a)
    rows[["race_date", "race_id", "horse_id", "horse_number", "half", "win", "top3"]].to_parquet(home / "rows.parquet", index=False)
    return {"rows": len(rows), "races": int(rows.race_id.nunique())}


def material(home=HOME):
    rows = pd.read_parquet(home / "rows.parquet")
    a = {k: np.load(home / f"{k}.npy", mmap_mode="r") for k in PARTS}
    return rows, a["form"], a["extra"], tuple(a[k] for k in PARTS[:4]), a["today"]


# ---------------------------------------------------------------- losses with a weight for every race
def age_weight(rows, half):
    """1 for the newest race before `half`, half of it for every FADE_YEARS back; the same for the horses of a race."""
    days = (pd.Timestamp(f"{half}-01") - pd.to_datetime(rows.race_date)).dt.days.to_numpy()
    return 0.5 ** (days / 365.25 / FADE_YEARS)


def winner_loss(p, won, race, w):
    code = pd.factorize(race)[0]
    first = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    require(len(first) == code[-1] + 1, "YEARS_RACE_ORDER")
    use = (np.add.reduceat(won, first) == 1)[code] * w
    lp, y, n = np.log(p), won * use, use[first].sum()

    def loss(s):
        z = lp + s
        e = np.exp(z - np.maximum.reduceat(z, first)[code])
        q = e / np.add.reduceat(e, first)[code]
        hit = y > 0
        return -(y[hit] * np.log(q[hit])).sum() / n, (q * use - y) / n

    return loss


def place_loss(p, y, race, w):
    z, code = P._logit(np.clip(p, 1e-9, 1 - 1e-9)), pd.factorize(race)[0]
    count, n = np.bincount(code), w.sum()
    centred = lambda x: x - (np.bincount(code, x) / count)[code]  # noqa: E731

    def loss(s):
        v = z + centred(s)
        return (w * (np.logaddexp(0, v) - y * v)).sum() / n, centred(w * (1 / (1 + np.exp(-v)) - y)) / n

    return loss


def losses(rows, form, w):
    """run_deep's own ({kind: (loss, observations, curvature of each horse)}) with a weight for every horse's race."""
    race, p = rows.race_id.to_numpy(), np.clip(form[:, [0, 2]], 1e-9, 1 - 1e-9)
    per_race = w[~rows.race_id.duplicated().to_numpy()].sum()
    return {"win": (winner_loss(form[:, 0], rows.win.to_numpy(float), race, w), per_race, w * p[:, 0] * (1 - p[:, 0])),
            "place": (place_loss(form[:, 2], rows.top3.to_numpy(float), race, w), w.sum(), w * p[:, 1] * (1 - p[:, 1]))}


# ---------------------------------------------------------------- run_pool's own fit, over small blocks of rows
def pooled_fit(t, extra, loss, size, *, iterations=150, threads=4):
    """The same function and gradient as run_pool.fit(conditional=True); the rows are read in blocks by several threads."""
    c, m, e, heads = t[2].shape[2], t[0].shape[2], extra.shape[1], RP.HEADS
    begin, extra = RP.start(c, m), np.asarray(extra, float)
    prior = np.r_[np.full(heads * c + heads, RP.SPREAD["theta"]), np.full(heads * m, RP.SPREAD["beta"])] ** -2 / (2 * size)
    blocks = [slice(a, min(a + CHUNK, len(extra))) for a in range(0, len(extra), CHUNK)]

    def forward(b, theta, kappa, beta):
        part = tuple(np.asarray(a[b]) for a in t)
        made = RP.pooled(theta, kappa, part)
        return part, made, sum(p @ v for (_, _, p), v in zip(made, beta, strict=True))

    def back(b, part, made, g, kappa, beta):
        value, known, context, _ = part
        gt, gk, gb, g32 = np.zeros((heads, c)), np.zeros(heads), np.zeros((heads, m)), g.astype("float32")
        for h, (a, below, p) in enumerate(made):
            gb[h] = g @ p
            q = beta[h].astype("float32") / below
            gk[h] = -(g @ (p * q).sum(1)) * np.exp(kappa[h])
            per = (np.einsum("nk,nrk->nr", q, value) - np.einsum("nk,nrk->nr", q * p, known)) * a * g32[:, None]
            gt[h] = np.einsum("nr,nrc->c", per, context)
        return np.r_[gt.ravel(), gk, gb.ravel()]

    with ThreadPoolExecutor(threads) as pool:
        def total(w):
            theta, kappa, beta = RP.split(w[e:], c, m)
            s = extra @ w[:e] + np.concatenate(list(pool.map(lambda b: forward(b, theta, kappa, beta)[2], blocks)))
            f, g = loss(s)
            parts = pool.map(lambda b: back(b, *forward(b, theta, kappa, beta)[:2], g[b], kappa, beta), blocks)
            away = w[e:] - begin
            return f + (prior * away ** 2).sum(), np.r_[extra.T @ g, sum(parts) + 2 * prior * away]

        return minimize(total, np.r_[np.zeros(e), begin], jac=True, method="L-BFGS-B", options={"maxiter": iterations}).x


# ---------------------------------------------------------------- the trees
def watched(a, b, limit, threads):
    """The loss on `b` after 0, 1, 2, ... rounds learned on `a`; stops when the best is PATIENCE rounds old (never before CAP)."""
    x, tree, loss, curve, size = a
    step, f = tree.objective(loss, curve, size), np.zeros(len(b[0]))
    seen = [b[2](b[1].score(f))[0]]
    model = lgb.Booster({**D.TREE, "objective": "none", "num_threads": threads}, lgb.Dataset(x, label=np.zeros(len(x))))
    for k in range(limit):
        model.update(fobj=step)
        f += model.predict(b[0], start_iteration=k, num_iteration=1, raw_score=True, num_threads=threads)
        seen.append(b[2](b[1].score(f))[0])
        if k >= CAP and k - int(np.argmin(seen)) >= PATIENCE:
            break
    return seen


def grown(half, rows, form, w, start, share, x, row, threads, limits):
    """({limit: {kind: score of every row of `half`}}, {limit: {kind: rounds}}) of the trees learned before `half`."""
    halves = rows.half.to_numpy()
    before = sorted(h for h in set(halves) if h < half)
    late = np.isin(halves, before[-2:])
    own, scores, rounds = halves == half, {n: {} for n in limits}, {n: {} for n in limits}

    def of(m, kind):
        loss, size, curve = losses(rows.loc[m].reset_index(drop=True), form[m], w[m])[kind]
        k = m[row]
        return x[k], D.Tree((np.cumsum(m) - 1)[row[k]], share[kind][k], int(m.sum())), DM.from_(loss, start[kind][m]), curve, size

    k = own[row]
    for kind in DM.KINDS:
        seen = watched(of(~own & ~late, kind), of(late, kind)[:3], max(limits), threads)
        target = D.Tree((np.cumsum(own) - 1)[row[k]], share[kind][k], int(own.sum()))
        for n in limits:
            rounds[n][kind] = int(np.argmin(seen[:n + 1]))
        most = max(rounds[n][kind] for n in limits)
        model = D.boost(*of(~own, kind), most, threads=threads)[0] if most else None
        for n in limits:
            r = rounds[n][kind]
            scores[n][kind] = target.score(model.predict(x[k], raw_score=True, num_iteration=r, num_threads=threads)) if r else np.zeros(int(own.sum()))
    return scores, rounds


def fit(arm, halves, home=None, threads=4):
    home = Path(home or HOME / "develop")
    rows, form, x, t, today = material()
    for half in halves:
        limits = {CAP: arm, **({MORE: "long_more"} if arm == "long" else {})}
        require(not any((home / a / f"{half}.parquet").exists() for a in limits.values()), "YEARS_FIT_EXISTS")
        a, b = np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])  # the rows before the half, and with it
        q, w = rows.iloc[:b].reset_index(drop=True), np.ones(b)
        if arm == "fade":
            w[:a] = age_weight(q.iloc[:a], half)
        train = q.iloc[:a]
        coefficients = {k: pooled_fit(tuple(z[:a] for z in t), x[:a], *losses(train, form[:a], w[:a])[k][:2], threads=threads) for k in DM.KINDS}
        tb, xb = tuple(np.asarray(z[:b]) for z in t), np.asarray(x[:b])
        start = {k: PM.score_of(v, tb, xb) for k, v in coefficients.items()}
        row, run, pairs = D.pairs(tb, today[:b], tb[3] > 0)
        share = {k: D.shares(v[xb.shape[1]:], tb)[row, run] for k, v in coefficients.items()}
        del tb
        made, rounds = grown(half, q, np.asarray(form[:b]), w, start, share, pairs, row, threads, tuple(limits))
        for n, name in limits.items():
            (home / name).mkdir(parents=True, exist_ok=True)
            (home / name / f"{half}.json").write_text(json.dumps({"rounds": rounds[n], "coefficients": {k: v.tolist() for k, v in coefficients.items()}}))
            q.iloc[a:][["race_id", "horse_id", "horse_number"]].astype(str).assign(**{k: start[k][a:] + made[n][k] for k in DM.KINDS}).to_parquet(
                home / name / f"{half}.parquet", index=False)
            print(dt.datetime.now().strftime("%H:%M:%S"), name, half, rounds[n], flush=True)


# ---------------------------------------------------------------- the protocol and the scores
def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not (HOME / "develop").exists(), "YEARS_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-run-years-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does learning the reading of past runs from 2012 instead of 2019 improve it", "arms": {"candidates": list(CANDIDATES), "reference": "short"},
        "from": ALL[0], "fade_years": FADE_YEARS, "rounds_at_most": {"long": CAP, "fade": CAP, "long_more": MORE}, "patience": PATIENCE, "interval_wider": WIDER,
        "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            *(HOME / f"{k}.npy" for k in PARTS), HOME / "rows.parquet", *(D.HOME / "develop/both" / f"{h}.parquet" for h in HALVES))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2012-01-01", "until": "2026-01-01"}], "comparisons": 3, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-years/measure-v1", "approximate": False,
        "note": "seen period; development only. 2012-2018 is used for learning, 2022-2025 for scoring"})
    return body["protocol_sha"]


def passes(own, late, years):
    v = own["versus_base"]
    delta, (low, high) = v["winner_nll"]["delta"], v["winner_nll"]["ci95"]
    require(low <= delta <= high, "YEARS_INTERVAL")
    return bool(delta + (high - delta) * WIDER < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(y["winner_nll"]["delta"] < 0 for y in years.values()) >= 3 and late["versus_base"]["winner_nll"]["delta"] < 0)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "YEARS_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    scores = {}
    for a in ("base", *CANDIDATES):
        folder = D.HOME / "develop/both" if a == "base" else HOME / "develop" / a
        s = pd.concat([pd.read_parquet(folder / f"{h}.parquet") for h in HALVES], ignore_index=True)
        s.index = R._key(s)
        require(s.index.is_unique, "YEARS_KEYS")
        scores[a] = s
    registered = R.tape()[0]
    registered = registered.loc[registered.track.ne("obstacle") & registered.half.isin(LATE)].reset_index(drop=True)
    out, years = {}, {}
    for name, q, prefix, halves in (("foundation_2022_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES),
                                    ("registered_2024_2025", registered, "new_", LATE)):
        v36, v = F.values(q, prefix, halves, {"base": M.home("base")}, WM.text(q))["base"], {}
        for a, s in scores.items():
            s = s.reindex(R._key(q))
            require(s.win.notna().all(), "YEARS_ROWS")
            v[a] = skb_after.direct(q, v36, pd.DataFrame({"win": s.win.to_numpy(), "top3": s.place.to_numpy()}), 1.0)
        out[name] = F.compared(q, v, ("base", *CANDIDATES))
        if not years:
            year = q.half.str[:4].to_numpy()
            years = {a: {y: P.compare(q.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in CANDIDATES}
            out["long_more_versus_long"], out["fade_versus_long"] = (P.compare(q, v["long"], v[a])[0] for a in ("long_more", "fade"))
    own, late = out["foundation_2022_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a], years[a])]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-run-years-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen,
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "verdict": "CONTINUE" if good else "CLOSED", "by_year": years,
                   "rounds": {a: {h: json.loads((HOME / "develop" / a / f"{h}.json").read_text())["rounds"] for h in HALVES} for a in CANDIDATES}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("arrays")
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=FITS)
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
        print(r["verdict"], r["chosen"], r["passed"], r["races"])
        for name in ("foundation_2022_2025", "registered_2024_2025"):
            for arm, v in r[name].items():
                print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
        for arm in CANDIDATES:
            print(arm, r["rounds"][arm], *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
        for k in ("long_more_versus_long", "fade_versus_long"):
            print(k, P.brief(r[k]))


if __name__ == "__main__":
    main()
