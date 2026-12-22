"""過去走の文章の点数(skb_text)をそのまま足す形を、1 つに固定して 2 つの期間で 1 回だけ採点する(2026-12-22)。

候補(2019〜25 年の開発で決めた形。ここでは選び直さない):
- 文章の点数(1 着用・3 着以内用)の直近 3 走の平均を、レースの中で平均 0 にして 0.5 倍し、v35 の形の値に足す。
  1 着は対数に、2 着以内・3 着以内はロジットに足し(どちらも 3 着以内用の点数)、レースの合計は足す前に戻す。
- 点数の式は半期ごとに、それより前の半期だけで学ぶ(リッジ・強さ 100)。使う文章は対象のレースの 7 日以上前の走りだけ。

2 つの期間:
1. old = 2012〜2018 年。土台(S+K)の予測に v35 と同じ形の段を足した値の上で採点する。レース数が多い。
   足し方と重みを決めるときには見ていない。点数の強さ(6 通りから 1 つ)だけは 2013〜18 年で決めた。
2. recent = 2026-01〜2026-11-01。登録版(v33)に v35 の段を足した値の上で採点する。文章はレースの翌週に配られたままの版
   (2010〜24 年の年度パックは 2025-01 に書き直された版)。SKB の候補は 2026 年を一度も見ていない。

判定:old で 3 つの指標の 95% 上端がすべて 0 未満、かつ recent で 3 つの点推定がすべて 0 未満・下端が 0 を超える指標がなければ
IMPROVES。そうでなければ NOT_CONFIRMED。

    live/.venv/bin/python -m scripts.stable_base2007.skb_confirm runs                # 2026 年の週次を足した文章の表
    live/.venv/bin/python -m scripts.stable_base2007.skb_confirm base --shape win    # と long。old の土台の段(文章は使わない)
    live/.venv/bin/python -m scripts.stable_base2007.skb_confirm text                # 文章の点数
    live/.venv/bin/python -m scripts.stable_base2007.skb_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.skb_confirm score --output artifacts/stable-base2007/skb-text/confirm-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import place_stage as P
from . import second_stage_registered as R
from . import skb_after as A
from . import skb_measure as M
from . import skb_text as K
from .build import require

ROOT = vl.ROOT
HOME = K.HOME / "confirm"
PROTOCOL = ROOT / "docs/validation-ledger/skb-text-confirm-2012-2018-2026.json"
ID = "skb-text-direct-on-v35-2012-2018-and-2026"
OLD = tuple(f"{y}-{m}" for y in range(2012, 2019) for m in ("01", "07"))
RECENT = ("2026-01", "2026-07")
WEIGHT, STRENGTH = 0.5, 100.0
LABELS = ("win", "top3")
CODE = (*M.CODE, "scripts/stable_base2007/skb_after.py", "scripts/stable_base2007/skb_confirm.py")


def runs(home=HOME):
    """The year packs' runs plus every daily file whose day is not in them (delivered the week after the race)."""
    t = pd.read_parquet(K.HOME / "runs.parquet")
    known = set(t.day.dt.date)
    rows, files = [], {}
    found = sqlite3.connect(f"file:{K.RAW / 'catalog.sqlite3'}?mode=ro", uri=True).execute(
        "select day, receipt_sha from targets where kind='SKB' and variant='daily' and outcome='CAPTURED' "
        "and url like '%.zip' and day <= '2026-11-08' order by day").fetchall()
    for text, receipt in found:
        day = dt.date.fromisoformat(text)
        if day in known:
            continue
        r = json.loads((K.RAW / "raw/receipts" / f"{receipt}.json").read_text())
        require(file_sha(Path(r["raw_path"])) == r["raw_sha256"], "SKB_DAILY_SHA")
        with zipfile.ZipFile(io.BytesIO(Path(r["raw_path"]).read_bytes())) as z:
            (name,) = z.namelist()
            require(name == f"SKB{day:%y%m%d}.txt", f"SKB_DAILY_NAME: {name}")
            written = dt.date(*z.getinfo(name).date_time[:3])
            rows += K.decode(z.read(name), day)
        files[text] = {"sha256": r["raw_sha256"], "written_days_after": (written - day).days}
    new = pd.DataFrame(rows)
    new["day"] = pd.to_datetime(new.day)
    t = pd.concat([t, new.dropna(subset=["horse_id"])], ignore_index=True)
    require(not t.duplicated(["race_id", "horse_id"]).any(), "SKB_KEYS")
    t = t.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    home.mkdir(parents=True, exist_ok=True)
    t.to_parquet(home / "runs.parquet", index=False)
    (home / "runs.json").write_text(json.dumps({"rows": len(t), "added": len(new), "files": files,
                                                "sha256": file_sha(home / "runs.parquet")}, indent=1))
    return t, files


def base(shape, threads=5):
    """v35's stages on the 2012-2018 foundation predictions, each fitted on every earlier half. No text."""
    P.PERIODS["old"] = OLD
    return P.fit("old", shape, threads=threads, home=HOME / "old")


def text(home=HOME):
    data, _ = P.frame()
    t = pd.read_parquet(home / "runs.parquet")
    at, x = K.link(data, t), K.vectors(t)
    out = data[["race_date", "race_id", "horse_id", "half"]].copy()
    for label in LABELS:
        head = P.HEADS[P.LABELS.index(label)]
        y, p = data[label].to_numpy(float), np.clip(data[head].to_numpy(float), 1e-4, 1 - 1e-4)
        mean = np.full(len(data), np.nan)
        for half in (*OLD, "2025-07", *RECENT):
            earlier, own = data.half.lt(half).to_numpy() & (at[:, 0] >= 0), data.half.eq(half).to_numpy()
            m = K.ridge(x[at[earlier, 0]], y[earlier], p[earlier], STRENGTH)
            need = np.unique(at[own][at[own] >= 0])
            score = np.full((len(t), 1), np.nan)
            score[need, 0] = m.predict(x[need])
            mean[own] = K.last_and_mean(score, at[own])[1][:, 0]
        out[label] = mean.astype("float32")
    out = out.loc[out.half.isin([*OLD, "2025-07", *RECENT])].reset_index(drop=True)
    # the last development half must come out as in the development
    dev = pd.read_parquet(K.HOME / "features.parquet", columns=["race_id", "horse_id", *K.SCORES])
    dev = dev.set_index(R._key(dev)).reindex(R._key(out)).reset_index(drop=True)
    same = (out.half.eq("2025-07") & out.race_date.astype(str).lt("2025-12-13")) | out.half.isin(OLD)
    gap = max(float(np.nanmax(np.abs(out.loc[same, lab] - dev.loc[same, f"skb_text_{lab}_mean3"]))) for lab in LABELS)
    require(gap < 1e-3, f"SKB_CONFIRM_DEVELOPMENT: {gap}")
    out.to_parquet(home / "text.parquet", index=False)
    return gap, {h: round(float(g.win.notna().mean()), 4) for h, g in out.groupby("half")}


def _files():
    return {str(f.relative_to(ROOT)): file_sha(f) for f in (
        HOME / "runs.parquet", HOME / "text.parquet", *(HOME / "old/scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in OLD),
        *(P.HOME / "scores" / s / f"{h}.parquet" for s in ("win", M.SHAPE) for h in RECENT))}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "SKB_CONFIRM_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-skb-text-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(),
        "role": "confirmation", "question": "does the SKB text score, added directly at 0.5, improve the v35 form",
        "weight": WEIGHT, "strength": STRENGTH, "lag_days": K.LAG_DAYS, "mix": M.MIX, "old": list(OLD), "recent": list(RECENT),
        "form_and_rule": __doc__.split("\n\n    live/")[0], "develop": json.loads(M.PROTOCOL.read_text())["protocol_sha"],
        "tape": R.tape()[1], "comparisons": 1, "files": _files(), "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation",
        "question": body["question"], "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True, "result": None, "decision": None,
        "source": "artifacts/stable-base2007/skb-text/confirm-v1", "approximate": False,
        "note": "both periods were used by earlier candidates; the text score's form was chosen on 2019-2025 only, its strength on 2013-2018",
    })
    return body["protocol_sha"]


def check(path=PROTOCOL):
    p = json.loads(path.read_text())
    require(p == seal({k: v for k, v in p.items() if k != "protocol_sha"}, "protocol_sha"), "SKB_CONFIRM_SHA")
    changed = [f for part in ("files", "code") for f, sha in p[part].items() if file_sha(ROOT / f) != sha]
    require(not changed, f"SKB_CONFIRM_CHANGED: {changed}")
    return p


def verdict(old, recent):
    good = all(v["ci95"][1] < 0 for v in old.values()) and all(v["delta"] < 0 and v["ci95"][0] <= 0 for v in recent.values())
    return "IMPROVES" if good else "NOT_CONFIRMED"


def score(output):
    p, output = check(), Path(output).resolve()
    require(not output.exists(), "SKB_CONFIRM_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    registered, shas = R.tape()
    require(shas == p["tape"], "SKB_CONFIRM_TAPE")
    f = pd.read_parquet(HOME / "text.parquet")
    f.index = R._key(f)
    out = {}
    for name, rows, prefix, halves, home in (
            ("old", data.loc[data.half.isin(OLD)], "", OLD, HOME / "old"),
            ("recent", registered.loc[registered.track.ne("obstacle") & registered.half.isin(RECENT)], "new_", RECENT, P.HOME)):
        rows = rows.reset_index(drop=True)
        now = P.move(rows, prefix, P.attach(rows, M.SHAPE, halves, home), M.MIX)[1]
        text = f.reindex(R._key(rows)).reset_index(drop=True)[list(LABELS)]
        cand = A.direct(rows, now, text, WEIGHT)
        part = lambda m, rows=rows, now=now, cand=cand: P.compare(rows.loc[m].reset_index(drop=True), now[m], cand[m])[0]  # noqa: E731
        out[name] = {"all": part(np.ones(len(rows), bool)), "races": int(rows.race_id.nunique()),
                     **{t: part(rows.track.eq(t).to_numpy()) for t in ("turf", "dirt")},
                     "by_half": {h: part(rows.half.eq(h).to_numpy()) for h in halves},
                     "order_crossings": int(((cand[:, 0] > cand[:, 1] + 1e-9) | (cand[:, 1] > cand[:, 2] + 1e-9)).sum())}
    result = verdict(out["old"]["all"], out["recent"]["all"])
    report = seal({"schema": "stable-base2007-skb-text-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{n}:{m}": [v["delta"], *v["ci95"]] for n in out for m, v in out[n]["all"].items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("runs")
    b = sub.add_parser("base")
    b.add_argument("--shape", required=True, choices=("win", M.SHAPE))
    b.add_argument("--threads", type=int, default=5)
    sub.add_parser("text")
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "runs":
        t, files = runs()
        lags = [v["written_days_after"] for v in files.values()]
        print(len(t), "days added", len(files), min(files), max(files), "written days after the race", min(lags), max(lags))
    elif a.command == "base":
        base(a.shape, a.threads)
    elif a.command == "text":
        print(text())
    elif a.command == "freeze":
        print(freeze())
    else:
        r, label = score(a.output)
        print(r["verdict"], label)
        for n in ("old", "recent"):
            print(n, r[n]["races"], "crossings", r[n]["order_crossings"], *(f"\n  {k} {P.brief(r[n][k])}" for k in ("all", "turf", "dirt")))
            print(*(f"  {h} {P.brief(v)}" for h, v in r[n]["by_half"].items()), sep="\n")


if __name__ == "__main__":
    main()
