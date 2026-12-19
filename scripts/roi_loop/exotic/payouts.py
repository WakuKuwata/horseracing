"""馬単・三連複・三連単の公式払戻(HJC・1999〜2018)。1 行 = 払戻の対象の 1 組。DB にもネットにも触れない。

  training/.venv/bin/python scripts/roi_loop/exotic/payouts.py build   # → artifacts/roi_loop/exotic/payouts.parquet
  training/.venv/bin/python scripts/roi_loop/exotic/payouts.py check   # 着順との照合・発売の有無(件数だけ。回収率は出さない)

組は馬番の並び(馬単・三連単は着順どおり、三連複は小さい順)。同着は HJC が複数の組を載せる。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scrape/src"))
from horseracing_scrape.jrdb.decode import split_records  # noqa: E402
from horseracing_scrape.jrdb.ids import race_id_from_key  # noqa: E402
from horseracing_scrape.jrdb.layout import layout_for  # noqa: E402

OUT = ROOT / "artifacts/roi_loop/exotic"
PAYOUTS = OUT / "payouts.parquet"
CHECK = ROOT / "docs/roi-loop-20261211/exotic-data-check.json"
START, END = dt.date(1999, 1, 1), dt.date(2018, 12, 31)
KINDS = {"exacta": (2, 6), "trio": (3, 3), "trifecta": (3, 6)}  # 頭数・枠の数


def _slots():
    fields = {f.name: f for f in layout_for("HJC").fields}
    return {k: [(fields[f"{k}_{i}_combo"], fields[f"{k}_{i}_yen"]) for i in range(1, n + 1)] for k, (_, n) in KINDS.items()}


def records(day: dt.date, path: Path, slots):
    got, rejected, _ = split_records(path.read_bytes(), layout_for("HJC").data_length)
    if rejected:
        raise ValueError(f"HJC_FRAMING:{path.name}")
    for _l, _r, d in got:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        for kind, fs in slots.items():
            size = KINDS[kind][0]
            yield rid, kind, None, None  # 発売の有無を数えるための印(組は無い)
            for fc, fy in fs:
                c = d[fc.start - 1:fc.start - 1 + fc.length].decode("ascii").strip()
                y = d[fy.start - 1:fy.start - 1 + fy.length].decode("ascii").strip()
                if c.isdigit() and len(c) == 2 * size and y.isdigit() and int(y) > 0:
                    combo = tuple(int(c[2 * i:2 * i + 2]) for i in range(size))
                    if all(combo):
                        yield rid, kind, combo, float(y)


def build() -> None:
    slots, rows = _slots(), []
    for folder in sorted((ROOT / "artifacts/jrdb/HJC").iterdir()):
        day = dt.datetime.strptime(folder.name, "%Y%m%d").date()
        if not START <= day <= END:
            continue
        files = sorted(folder.glob("HJC*.txt"))
        if len(files) != 1:
            raise ValueError(f"HJC_FILES:{folder.name}:{len(files)}")
        rows += list(records(day, files[0], slots))
    t = pd.DataFrame(rows, columns=["race_id", "kind", "combo", "yen"])
    seen = t[t.combo.isna()].drop_duplicates(["race_id", "kind"])[["race_id", "kind"]]
    pay = t[t.combo.notna()].copy()
    pay["combo"] = pay.combo.map(lambda c: "-".join(f"{x:02d}" for x in c))
    pay = pay.drop_duplicates()
    if pay.duplicated(["race_id", "kind", "combo"]).any():
        raise ValueError("HJC_COMBO_AMBIGUOUS")
    sold = pay.groupby(["race_id", "kind"]).size().rename("n_paid").reset_index()
    seen = seen.merge(sold, on=["race_id", "kind"], how="left").fillna({"n_paid": 0})
    OUT.mkdir(parents=True, exist_ok=True)
    pay.to_parquet(PAYOUTS, index=False)
    seen.to_parquet(OUT / "sales.parquet", index=False)
    print(len(pay), len(seen))


def check() -> None:
    """着順(SED)の 1〜3 着と、払戻の組の一致。回収率・的中率は出さない。"""
    pay, sales = pd.read_parquet(PAYOUTS), pd.read_parquet(OUT / "sales.parquet")
    h = pd.read_parquet(ROOT / "artifacts/roi_loop/winplace/panel.parquet",
                        columns=["race_id", "horse_number", "year", "finish_order", "started", "jump"])
    h = h[h.year.between(2003, 2018)]
    top = h[h.started & h.finish_order.between(1, 3)].sort_values(["race_id", "finish_order"])
    clean = top.groupby("race_id").finish_order.apply(lambda s: list(s) == [1, 2, 3])
    first3 = top[top.race_id.isin(clean[clean].index)].groupby("race_id").horse_number.apply(list)
    out = {}
    for kind, (size, _) in KINDS.items():
        p = pay[pay.kind == kind]
        want = first3.map(lambda v: "-".join(f"{x:02d}" for x in (v[:size] if kind != "trio" else sorted(v[:size]))))
        got = p.groupby("race_id").combo.apply(set)
        both = want.index.intersection(got.index)
        agree = sum(want[r] in got[r] for r in both)
        s = sales[sales.kind == kind].merge(h.drop_duplicates("race_id")[["race_id", "year"]], on="race_id")
        out[kind] = {
            "races_clean_order": int(len(want)), "with_payout": int(len(both)), "order_in_payout": int(agree),
            "sold_races_by_year": {int(y): int(v) for y, v in s[s.n_paid > 0].groupby("year").size().items()},
            "races_without_payout_by_year": {int(y): int(v) for y, v in s[s.n_paid == 0].groupby("year").size().items()},
            "multi_combo_races": int((p.groupby("race_id").size() > 1).sum()),
        }
    CHECK.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
