"""limited-v1 の予測年ごとの成果物の束(2026-12-14 追加)。

型の規則は第 3 回と同じ: 1999 年〜Y−2 年末で学習・Y−1 年で早期停止・Y 年を予測。年ごとに作り直すのは規則どおりの学び直しで、
採否のやり直しではない(採否は過去データの第 3 回で決まっている)。

- 2026 年の束は 12/13 に作った今の成果物(table/・v1/・limited-v1.json)。場所も中身も変えない。
- それ以降の年 Y は table-<Y−1>/・v1-<Y>/・limited-v1-<Y>.json。
- 本番(run.py)が使うのは ACTIVE に入っている年だけ。入っていない年は朝を作らず停止(前の年のモデルで代わりに出さない)。
  ACTIVE に年を足すのは、その年の成果物を作り終えて照合に合格した後、lock の作り直しと一体で行う(年末の手順書)。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ACTIVE = (2026,)  # 本番が使う予測年
FIRST = 2026  # limited-v1 の最初の予測年(この年だけ場所の名前が違う)


@dataclass(frozen=True)
class Bundle:
    year: int  # 予測年
    root: Path = ROOT  # 成果物を置く根(空回しは別の場所に作る)

    @property
    def table(self) -> Path:
        name = "table" if self.year == FIRST else f"table-{self.year - 1}"
        return self.root / "artifacts/roi_loop/limited" / name

    @property
    def out(self) -> Path:
        name = "v1" if self.year == FIRST else f"v1-{self.year}"
        return self.root / "artifacts/roi_loop/limited" / name

    @property
    def models(self) -> Path:
        return self.out / "models"

    @property
    def manifest(self) -> Path:
        name = "limited-v1.json" if self.year == FIRST else f"limited-v1-{self.year}.json"
        return self.root / "docs/roi-loop-20261211" / name

    @property
    def pedigree(self) -> Path:
        return self.table / "ukc_pedigree_1999.parquet"

    @property
    def table_end(self) -> dt.date:  # 学習表の最後の日(早期停止の年の末日)
        return dt.date(self.year - 1, 12, 31)

    @property
    def cut_history(self) -> dt.date:  # 推論で学習表の履歴を切る日(その後は SED から継ぎ足す)
        return dt.date(self.year, 1, 1)

    @property
    def ukc_window_end(self) -> dt.date:
        """血統名に使う UKC の最後の日。2026 年の束は研究と同じ 2026-11-08(作り直しでビット一致させる)。
        それ以降は学習表の最後の日まで(11-08 で止めると、その後に初めて載った馬の血統が学習だけ欠ける)。"""
        return dt.date(2026, 11, 8) if self.year == FIRST else self.table_end

    def runtime_files(self) -> list[Path]:
        """lock に入れる、この年の成果物。"""
        return [self.manifest, *[self.models / f"limited_{s}.txt" for s in range(1, 6)],
                self.out / "golden_raw_scores.parquet", self.out / "golden_x.parquet",
                self.table / "base_1999.parquet", self.table / "horses.parquet", self.pedigree]


def staged(year: int, root: Path = ROOT) -> Bundle:
    return Bundle(year, root)


def for_year(year: int) -> Bundle | None:
    """本番で使う束。登録されていない年は None(呼び出し側で停止にする)。"""
    return Bundle(year) if year in ACTIVE else None
