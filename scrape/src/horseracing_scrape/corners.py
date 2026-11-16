"""Has a race's 通過順 landed? (Feature 180, research D4a.)

One definition shared by the JRDB 正式版 writer's wait (``jrdb-results``: a race is written only
once its corner orders are in — official results or netkeiba's next-day back-fill — because the
JRDB SED would otherwise insert the result rows first, without corners, and the race-atomic
first insert would then keep the official corners out for good) and by the autopilot's
``official_results`` stage evidence.

The test is on the values, per horse that has a finishing position: every ``race_results`` row
with ``finish_order`` set carries a non-empty ``corner_orders``. Horses without a finishing
position (競走中止・取消・除外) are outside the test, so a legitimate gap never blocks a race.
A race without any result row is "not complete"."""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import text
from sqlalchemy.orm import Session

#: per race: (has any result row, every finisher has corners)
_SQL = text(
    """
    SELECT rr.race_id,
           count(*) AS n_rows,
           count(*) FILTER (
               WHERE rr.finish_order IS NOT NULL
                 AND (rr.corner_orders IS NULL OR cardinality(rr.corner_orders) = 0)
           ) AS n_missing
    FROM race_results rr
    WHERE rr.race_id = ANY(:rids)
    GROUP BY rr.race_id
    """
)


def corners_complete_many(session: Session, race_ids: Iterable[str]) -> dict[str, bool]:
    """``{race_id: complete}`` for every id asked (absent result rows → False)."""

    rids = sorted(set(race_ids))
    out = {r: False for r in rids}
    if not rids:
        return out
    for rid, n_rows, n_missing in session.execute(_SQL, {"rids": rids}):
        out[rid] = bool(n_rows) and int(n_missing) == 0
    return out


def corners_complete(session: Session, race_id: str) -> bool:
    return corners_complete_many(session, [race_id])[race_id]


__all__ = ["corners_complete", "corners_complete_many"]
