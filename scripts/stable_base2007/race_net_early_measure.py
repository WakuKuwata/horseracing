"""1999〜2006 年のレースからも学ばせた 2 本目のネットを v56 の形に足す測定(2026-12-25・開発・2022〜25 年)。当日のオッズは読まない。

ネットの形は race_net2_measure と同じ系統(過去走の相手の強さ + 今の能力)で、違いは学び方(FORM)だけ。FORM は 2019〜21 年だけで選んだ。
入力は 2007 年以降の行では race_net2 と 1 バイトも変わらない。採点・相手・合格の条件は race_net2_measure と同じ:

- 相手:v56 の形 = v54 の列 + 1 本目のネット。副の相手:それに補正の値 f を足した形。
- 案:それぞれの形にこのネットの列(種 3 本の平均)を足し、重みは半期ごとに、それより前(2021 年から)で決め直す。
- 報告だけ(合否に使わない):1 本目を置き換えた形(swap)と、2007 年からだけで学んだ race_net2 との差(early)。

合格の条件(全部):
A1. 区間を 1.4975 倍に広げても 1 着と 3 着以内の上端が 0 未満。2 着以内の点推定も 0 未満。
A2. 全体・芝・ダートの 3 指標とも、95% 下端が 0 を超えない。
A3. 4 年のうち 3 年以上で、1 着も 3 着以内も 0 未満。
A4. 登録版(v33)の上の 2024〜25 年でも、1 着と 3 着以内の点推定が 0 未満。
A5. f の上でも、1 着と 3 着以内の 95% 上端が 0 未満、2 着以内の点推定が 0 未満。
1 つでも外せば終わり。

注意:同じ形を 2007 年からだけで学ばせたもの(race_net2)の成績は、この期間でもう見ている(合格)。合格しても、それだけでは古い年の効き目の証拠にならない。
古い年の効き目は early の行で読む。

    live/.venv/bin/python -m scripts.stable_base2007.race_net_early_measure fit --year Y --seed S
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early_measure build
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early_measure freeze --tried N
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early_measure score
"""

from __future__ import annotations

import argparse
import json
from unittest.mock import patch

import pandas as pd

from . import race_net2_measure as W
from . import race_net_early as Y
from .build import require

FORM = {"level": 1, "ability": 1, "since": 2003}  # chosen on 2019-2021, written here before any fit of 2022-2025
TABLE = Y.HOME / "net-early-2021-2025.parquet"
OUTPUT = "artifacts/stable-base2007/race-net2-1999/measure-v1"
EARLIER = W.ROOT / W.OUTPUT / "values.parquet"
SETTING = {
    "FORM": FORM, "TABLE": TABLE, "OUTPUT": OUTPUT, "PROTOCOL": W.ROOT / "docs/validation-ledger/race-net-early-develop-2022-2025.json",
    "ID": "race-net-early-on-v56-form-2022-2025", "__doc__": __doc__,
    "CODE": (*W.CODE, "scripts/stable_base2007/race_net_early.py", "scripts/stable_base2007/race_net_early_measure.py"),
}


def build():
    require(not TABLE.exists(), "EARLY_TABLE_EXISTS")
    used, out = W.together(range(2021, 2026), home=Y.HOME)
    out.to_parquet(TABLE, index=False)
    TABLE.with_suffix(".json").write_text(json.dumps(used | {"rows": len(out)}, indent=1))
    return len(out)


def what_the_early_years_add():
    """{form: the difference from race_net2 of the same form}, for the report only."""
    new, old = pd.read_parquet(W.ROOT / OUTPUT / "values.parquet"), pd.read_parquet(EARLIER)
    keys = ["race_date", *W.KEY]
    require(new[keys].equals(old[keys]), "EARLY_VALUES_ROWS")
    of = lambda t, a: t[[f"{a}_{h}" for h in ("win", "top2", "top3")]].to_numpy(float)  # noqa: E731
    year = new.half.str[:4].to_numpy()
    out = {a: W.P.compare(new, of(old, a), of(new, a))[0] for a in ("net2", "f_net2", "swap")}
    return out | {f"swap_{y}": W.P.compare(new.loc[year == y].reset_index(drop=True), of(old, "swap")[year == y], of(new, "swap")[year == y])[0] for y in sorted(set(year))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("fit")
    one.add_argument("--year", type=int, required=True)
    one.add_argument("--seed", type=int, required=True)
    sub.add_parser("build")
    sub.add_parser("freeze").add_argument("--tried", type=int, required=True)
    sub.add_parser("score")
    a = p.parse_args(argv)
    require(bool(FORM), "EARLY_FORM")
    with patch.multiple(W, **SETTING):
        if a.command == "fit":
            print(json.dumps(W.N2.fit("final", a.year, a.seed, FORM, home=Y.HOME, folder=W.FOLDER)), flush=True)
        elif a.command == "build":
            print(build())
        elif a.command == "freeze":
            print(W.freeze(a.tried, path=SETTING["PROTOCOL"]))
        else:
            W.main(["score", "--output", OUTPUT])
            print("what the early years add", *(f"\n   {k} {W.P.brief(v)}" for k, v in what_the_early_years_add().items()))


if __name__ == "__main__":
    main()
