"""forward-v1: 直前情報 TYB の版から、各レースの判断(単勝 100 円・お金は動かさない)を 1 回だけ確定する。

  training/.venv/bin/python scripts/roi_loop/forward/decide.py 2026-12-19 [--push]

TYB はここでは取りに行かない。次の 2 つの保存の版を受領時刻の順に読む:
- 既存の常駐ジョブ archive200 の保存庫(`artifacts/jrdb-archive200/raw/`・発走 8〜12 分前ごと)
- 自前の取得 capture.py の保存(`artifacts/roi_loop/forward/tyb/<日>/`・発走 12〜3.25 分前に 1 分以上空けて)
規則(forward-v1.json の rule.timing / inference / sub_weight):
- レース R ごとに、取得時刻が [発走−30 分, 発走−3 分] の版を取得順に見て、最初に
  「R の全レコードの単勝オッズ > 0・取消なし・JRDB のオッズ取得時刻が発走の 3〜30 分前」を満たす版を使う。
  発走時刻はその版の R のレコードの値(遅延の反映)。
- q = (1/オッズ) を R の全馬で正規化・p = softmax(log q + f̄)・p × オッズ > 1.0 を買う(float64・厳密に >)。
- 副(判定に使わない): 同じ版の体重・増減を入れた sub_1〜5 の平均で同じ計算。
判断は追記だけ(同じレースは 2 回書かない)。夜にまとめて計算しても、朝に固定した f̄ と受領時刻の前の版だけから決まる。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daily as D  # noqa: E402

J = D.J
STORE = D.ROOT / "artifacts/jrdb-archive200/raw"
OWN = D.ROOT / "artifacts/roi_loop/forward/tyb"
JST = dt.timezone(dt.timedelta(hours=9))
LEAD = (3.0, 30.0)  # 研究の TYB_LEAD と同じ
RECORD_TYB = 126


def own_versions(day: dt.date, own: Path = OWN) -> list[dict]:
    """自前の取得の受領記録(receipts.jsonl)。行の sha が受領記録の sha・前の行の sha のつながりを確かめる。"""
    path = own / day.isoformat() / "receipts.jsonl"
    if not path.exists():
        return []
    out, prev = [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        J.require(r.get("prev_receipt_sha") == prev and r["day"] == day.isoformat(), "OWN_TYB_RECEIPT_CHAIN_BROKEN")
        prev = hashlib.sha256(line.encode()).hexdigest()
        out.append({"receipt_sha": prev, "raw_sha256": r["raw_sha256"],
                    "raw_path": str(own / day.isoformat() / "blobs" / f"{r['raw_sha256']}.zip"), "variant": "own",
                    "acquired_at": dt.datetime.fromisoformat(r["acquired_at"]).astimezone(JST)})
    return out


def tyb_versions(day: dt.date, store: Path = STORE, own: Path | None = OWN) -> list[dict]:
    """その日の TYB の受領記録(archive200 と自前)を取得時刻の順に。版の中身は blob の sha で照合してから読む。"""
    out = own_versions(day, own) if own is not None else []
    for p in (store / "receipts").glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("kind") != "TYB" or r.get("day") != day.isoformat() or r.get("status") != "RAW_CAPTURED":
            continue
        if not r.get("name", "").lower().endswith(".zip"):  # 夜の lzh 版(daily)は照合用で判断に使わない
            continue
        out.append({"receipt_sha": r["receipt_sha"], "raw_sha256": r["raw_sha256"], "raw_path": r["raw_path"],
                    "variant": r["variant"],
                    "acquired_at": dt.datetime.fromisoformat(r["acquired_at"]).astimezone(JST)})
    return sorted(out, key=lambda v: (v["acquired_at"], v["receipt_sha"]))


def read_version(v: dict, day: dt.date) -> pd.DataFrame:
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key

    raw = Path(v["raw_path"]).read_bytes()
    J.require(hashlib.sha256(raw).hexdigest() == v["raw_sha256"], "TYB_BLOB_CHANGED")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.upper().startswith("TYB")]
        J.require(len(names) == 1, "TYB_ARCHIVE_MEMBERS")
        body = z.read(names[0])
    recs, rejected, _ = split_records(body, RECORD_TYB)
    J.require(not rejected, "TYB_FRAMING_REJECTED")
    rows = []
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        hhmm, post = J.number(d, 85, 4), J.number(d, 100, 4)
        rows.append({"race_id": rid, "horse_number": J.number(d, 9, 2), "odds": J.number(d, 73, 6),
                     "cancelled": J.text(d, 48, 1) == "1",
                     "taken_min": (hhmm // 100) * 60 + hhmm % 100 if hhmm == hhmm else np.nan,
                     "post_min": (post // 100) * 60 + post % 100 if post == post else np.nan,
                     "tyb_weight": J.number(d, 89, 3), "tyb_weight_diff": J.number(d, 92, 3)})
    t = pd.DataFrame(rows)
    J.require(t.empty or not t.duplicated(["race_id", "horse_number"]).any(), "TYB_KEYS_AMBIGUOUS")
    return t


def pick(versions: list[tuple[dict, pd.DataFrame]], race_id: str, roster: set[int]) -> tuple[dict, pd.DataFrame, str] | tuple[None, None, str]:
    """窓内で最初に全頭そろった版。そろわなかった理由は最後に見た状態で返す。

    roster = 朝の KYI のそのレースの馬番。版の R のレコードが roster と一致しなければ部分版として見送る。
    取消の馬は外して続ける(研究の確定時点の出走馬と同じ)。版の予定時刻で判定し、後の変更で選び直さない。
    窓は両端を含む。JRDB のオッズ取得時刻が受領時刻より後(分の精度で 1 分超)なら異常として見送る。
    """
    reason = "NO_VERSION_IN_WINDOW"
    for v, t in versions:
        r = t[t.race_id == race_id]
        if r.empty:
            reason = "RACE_NOT_IN_VERSION"
            continue
        if set(r.horse_number.astype(int)) != roster:
            reason = "ROSTER_MISMATCH"
            continue
        post = r.post_min.dropna()
        if post.empty or post.nunique() != 1:
            reason = "POST_TIME_UNKNOWN"
            continue
        post_at = _at(v["acquired_at"].date(), post.iloc[0])
        lead = (post_at - v["acquired_at"]).total_seconds() / 60
        if not LEAD[0] <= lead <= LEAD[1]:
            reason = "ACQUIRED_OUTSIDE_WINDOW" if lead > LEAD[1] else "ACQUIRED_TOO_LATE"
            continue
        live = r[~r.cancelled]
        if live.empty or not (live.odds > 0).all():
            reason = "FIELD_NOT_COMPLETE"
            continue
        taken_lead = float(post.iloc[0]) - live.taken_min
        if not taken_lead.between(*LEAD).all():
            reason = "ODDS_TAKEN_OUTSIDE_WINDOW"
            continue
        acq_min = v["acquired_at"].hour * 60 + v["acquired_at"].minute + v["acquired_at"].second / 60
        if (live.taken_min > acq_min + 1).any():
            reason = "ODDS_TAKEN_AFTER_ACQUISITION"
            continue
        return v, live, "OK"
    return None, None, reason


def _at(day: dt.date, minutes: float) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), tzinfo=JST) + dt.timedelta(minutes=float(minutes))


def _latest_post(versions, race_id: str, fallback: pd.Series) -> float | None:
    """窓が閉じたかの判定に使う予定時刻: 最新の版のそのレースの値(遅延を反映)、無ければ朝の BAC。"""
    for _v, t in reversed(versions):
        r = t[t.race_id == race_id].post_min.dropna()
        if len(r):
            return float(r.iloc[0])
    return float(fallback.iloc[0]) if len(fallback) else None


def softmax(z: np.ndarray) -> np.ndarray:
    """研究(core.derive_timed)と同じ形: exp(z − max) を groupby の合計で割る。"""
    e = pd.Series(np.exp(z - z.max()))
    return (e / e.groupby(np.zeros(len(e))).transform("sum")).to_numpy()


def decide(day: dt.date, *, push: bool = False, store: Path = STORE, own: Path | None = OWN, out_root: Path = D.OUT,
           now: dt.datetime | None = None) -> dict:
    """now より前に窓が閉じた(発走 3 分前を過ぎた)レースだけを判断する。当日中に繰り返し呼べば
    発走前後に順次確定し、夜に呼べば残りを全部確定する。判断済みのレースは書き直さない。"""
    man = D.manifest()
    root = out_root / day.isoformat()
    f = pd.read_parquet(root / "f.parquet")
    feats = pd.read_parquet(root / "features.parquet")
    freeze = [json.loads(l) for l in (out_root / "freeze.jsonl").read_text().splitlines() if l.strip()]
    rec = [r for r in freeze if r["date"] == day.isoformat()]
    J.require(len(rec) == 1 and D.sha(root / "f.parquet") == rec[0]["f_sha256"], "F_NOT_FROZEN_OR_CHANGED")
    versions = [(v, read_version(v, day)) for v in tyb_versions(day, store, own)]
    path = root / "decisions.jsonl"
    done = {json.loads(l)["race_id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    new = []
    now = now or dt.datetime.now(JST)
    seen = [v for v, _t in versions if v["acquired_at"] <= now]
    versions = [(v, t) for v, t in versions if v["acquired_at"] <= now]
    for race_id in sorted(f.race_id.unique()):
        if race_id in done:
            continue
        roster = set(f[f.race_id == race_id].horse_number.astype(int))
        bac_post = feats[feats.race_id == race_id].post_min.dropna() if "post_min" in feats else pd.Series(dtype=float)
        latest_post = _latest_post(versions, race_id, bac_post)
        if latest_post is None or now < _at(day, latest_post) - dt.timedelta(minutes=LEAD[0]):
            continue  # 窓がまだ閉じていない(後の版が来うる)
        v, live, why = pick(versions, race_id, roster)
        row = {"race_id": race_id, "date": day.isoformat(), "version": man["version"], "status": why}
        if v is not None:
            fr = f[f.race_id == race_id].set_index("horse_number")
            nums = live.horse_number.to_numpy()
            if not set(nums) <= set(fr.index):
                row["status"] = "HORSE_WITHOUT_F"
            else:
                odds = live.odds.to_numpy(float)
                inv = pd.Series(1.0 / odds)  # 研究の derive と同じ groupby の合計
                logq = np.log((inv / inv.groupby(np.zeros(len(inv))).transform("sum")).to_numpy())
                p = softmax(logq + fr.loc[nums, "f_main"].to_numpy(float))
                ev = p * odds
                # 副: 体重は TYB の値そのもの(欠けは NaN)。判定に使わない
                sub_x = feats[feats.race_id == race_id].set_index("horse_number").loc[nums].reset_index()
                sub_x["weight"] = live.tyb_weight.to_numpy(float)
                sub_x["weight_diff"] = live.tyb_weight_diff.to_numpy(float)
                f_sub = D.raw_scores(D.model_matrix(sub_x, "sub", man), "sub", man).mean(axis=1).to_numpy()
                ps = softmax(logq + f_sub)
                row.update({
                    "tyb_receipt_sha": v["receipt_sha"], "tyb_raw_sha256": v["raw_sha256"],
                    "tyb_acquired_at": v["acquired_at"].isoformat(timespec="seconds"),
                    "post_min": float(live.post_min.iloc[0]), "taken_min": [float(x) for x in live.taken_min],
                    "horses": [int(x) for x in nums], "odds": [float(x) for x in odds],
                    "p_main": [float(x) for x in p], "ev_main": [float(x) for x in ev],
                    "bets_main": [int(n) for n, e in zip(nums, ev) if e > 1.0],
                    "p_sub": [float(x) for x in ps], "ev_sub": [float(x) for x in ps * odds],
                    "bets_sub": [int(n) for n, e in zip(nums, ps * odds) if e > 1.0],
                    "sub_weight_missing": int(np.isnan(sub_x.weight).sum()),
                })
        new.append(row)
    with open(path, "a") as fh:
        for row in new:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    seen_path = root / "tyb_seen.jsonl"
    with open(seen_path, "a") as fh:  # その時点で見えた版の一覧(省略の検出用)
        fh.write(json.dumps({"at": now.isoformat(timespec="seconds"), "receipts": [
            [v["receipt_sha"], v["acquired_at"].isoformat(timespec="seconds")] for v in seen]}, sort_keys=True) + "\n")
    summary = {"kind": "decisions", "version": man["version"], "date": day.isoformat(),
               "at": now.isoformat(timespec="seconds"), "tyb_seen_sha256": D.sha(seen_path),
               "tyb_seen_count": len(seen),
               "decisions_sha256": D.sha(path), "races": len(done) + len(new), "new": len(new),
               "decided": sum(r["status"] == "OK" for r in new),
               "excluded": dict(pd.Series([r["status"] for r in new if r["status"] != "OK"]).value_counts()) if new else {},
               "tyb_receipts": sorted({r["tyb_receipt_sha"] for r in new if r.get("tyb_receipt_sha")}),
               "bets_main": sum(len(r.get("bets_main", [])) for r in new),
               "bets_sub": sum(len(r.get("bets_sub", [])) for r in new)}
    summary["excluded"] = {k: int(v) for k, v in summary["excluded"].items()}
    if push and new:  # 新しく確定したレースがあるときだけ(空の push はしない。版の一覧は次の push の sha に入る)
        import ledger

        ledger.append("decisions.sha.jsonl", json.dumps({k: summary[k] for k in (
            "kind", "version", "date", "at", "decisions_sha256", "races", "new", "decided", "excluded",
            "tyb_receipts", "tyb_seen_sha256", "tyb_seen_count")}), True)
    return summary


if __name__ == "__main__":
    print(json.dumps(decide(dt.date.fromisoformat(sys.argv[1]), push="--push" in sys.argv[2:]), ensure_ascii=False, indent=1))
