"""Compare morning win probabilities and purchase decisions on one frozen race panel."""

import numpy as np

from horseracing_eval.metrics import DEFAULT_ECE_BINS


STAKE_YEN = 100
EPSILON = 1e-15


def _ece(sorted_probability, sorted_won):
    """Equal-mass calibration error, extending each bin to keep ties together."""
    n = len(sorted_probability)
    cuts = np.unique(np.linspace(0, n, DEFAULT_ECE_BINS + 1).astype(int))[1:]
    ends = np.searchsorted(sorted_probability, sorted_probability[cuts - 1], side="right")
    starts = np.r_[0, ends[:-1]]
    errors = np.r_[0.0, np.cumsum(sorted_probability - sorted_won)]
    return float(np.abs(errors[ends] - errors[starts]).sum() / n)


class PanelMetrics:
    def __init__(self, rows, rule):
        if rows.empty or rows.duplicated(["race_id", "horse_number"]).any():
            raise ValueError("MORNING_EVALUATION_FIELD_EMPTY_OR_DUPLICATED")
        self.row_count = len(rows)
        ids = rows.race_id.to_numpy()
        self.starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        self.sizes = np.diff(self.starts, append=self.row_count)
        if np.any(self.sizes < 2) or len(self.starts) != rows.race_id.nunique():
            raise ValueError("MORNING_EVALUATION_REQUIRES_CONTIGUOUS_FULL_FIELDS")
        if not rows.won.isin([True, False]).all():
            raise ValueError("MORNING_EVALUATION_LABEL_INVALID")
        self.won = rows.won.to_numpy(dtype=bool)
        if not np.all(np.add.reduceat(self.won, self.starts) == 1):
            raise ValueError("MORNING_EVALUATION_REQUIRES_ONE_WINNER_PER_RACE")
        self.races = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.numbers = rows.horse_number.to_numpy(dtype=float)
        won_pay = rows.actual_return_yen.to_numpy(dtype=float)
        if (not np.isfinite(won_pay).all() or not np.array_equal(won_pay, won_pay.astype(np.int64))
                or np.any(won_pay[self.won] < STAKE_YEN) or np.any(won_pay[~self.won] != 0)):
            raise ValueError("MORNING_EVALUATION_PAYOUT_INVALID")
        self.returns = won_pay.astype(np.int64)
        self.dates, self.day_by_row = np.unique(rows.race_date.to_numpy(dtype=str), return_inverse=True)
        self.day_by_race = self.day_by_row[self.starts]
        self.years = rows.year.to_numpy(dtype=int)
        if (not np.array_equal(self.day_by_row, self.day_by_race[self.races])
                or not np.array_equal(self.years, self.years[self.starts][self.races])):
            raise ValueError("MORNING_EVALUATION_RACE_DATE_OR_YEAR_CONFLICT")
        if not np.array_equal(self.years, rows.race_date.astype(str).str[:4].to_numpy(dtype=int)):
            raise ValueError("MORNING_EVALUATION_DATE_AND_YEAR_DIFFER")
        odds = rows.odds.to_numpy(dtype=float)
        if not np.isfinite(odds).all() or np.any(odds < 1):
            raise ValueError("MORNING_EVALUATION_ODDS_INVALID")
        rank = rows.odds.groupby(rows.race_id, sort=False).rank(method="min").to_numpy()
        self.threshold = np.where(rank >= rule["longshot_rank_inclusive"], rule["longshot_threshold"], rule["default_threshold"])
        self.base_p, base_payout = self._values(rows.current, rows.payout)
        self.base_nll = self._race_nll(self.base_p)
        self.base_selected = self.base_p * base_payout > self.threshold
        self.base_counts = np.add.reduceat(self.base_selected, self.starts)
        self.base_daily_bets, self.base_daily_return = self._daily_purchase(self.base_selected)
        self.daily_races = np.bincount(self.day_by_race, minlength=len(self.dates))

        self.overall = self._block(np.ones(self.row_count, dtype=bool))
        self.by_year = {str(year): self._block(self.years == year) for year in np.unique(self.years)}
        # Rank by the same baseline gross cash return for every candidate and every arm.
        top_days = np.lexsort((self.dates, -self.base_daily_return))
        self.without_top = {
            f"without_top{count}_days": (
                self._block(~np.isin(self.day_by_row, top_days[:count])),
                self.dates[top_days[:count]].tolist(),
            )
            for count in (5, 10)
        }

    def _values(self, p, payout):
        p = np.asarray(p, dtype=float)
        payout = np.asarray(payout, dtype=float)
        if (p.shape != (self.row_count,) or payout.shape != p.shape
                or not np.isfinite(p).all() or not np.isfinite(payout).all()
                or np.any(p <= 0) or np.any(p > 1) or np.any(payout <= 0)):
            raise ValueError("MORNING_EVALUATION_PROBABILITY_OR_PAYOUT_INVALID")
        return p, payout

    def _block(self, mask):
        race_mask = mask[self.starts]
        return mask, race_mask, self._purchase(self.base_selected, self.base_counts, mask, race_mask)

    def _race_nll(self, p):
        mass = np.add.reduceat(p, self.starts)
        return -np.log(np.clip(p[self.won] / mass, EPSILON, 1 - EPSILON))

    def _same_count(self, scores):
        ordered = np.lexsort((self.numbers, -scores / self.threshold, self.races))
        rank = np.arange(self.row_count) - self.starts[self.races]
        chosen = np.empty(self.row_count, dtype=bool)
        chosen[ordered] = rank < self.base_counts[self.races]
        return chosen

    def _purchase(self, selected, counts, rows, races):
        selected_rows = rows & selected
        bets = int(selected_rows.sum())
        cost = bets * STAKE_YEN
        gross = int(self.returns[selected_rows].sum())
        bought = int(np.count_nonzero(counts[races]))
        return {"bets": bets, "stake_yen": cost, "return_yen": gross, "profit_yen": gross - cost,
                "roi": gross / cost if cost else None, "hits": int(self.won[selected_rows].sum()),
                "bought_races": bought, "skipped_races": int(races.sum()) - bought}

    def _daily_purchase(self, selected):
        days = self.day_by_row[selected]
        bets = np.bincount(days, minlength=len(self.dates))
        gross = np.bincount(days, weights=self.returns[selected], minlength=len(self.dates)).astype(np.int64)
        return bets, gross

    def _summary(self, block, p, order, nll, losses, errors, live_selection, live_counts, same_selection):
        rows, races, baseline = block
        if not rows.any():
            return None
        kept = order[rows[order]]
        arms = {
            "live": self._purchase(live_selection, live_counts, rows, races),
            "same_count": self._purchase(same_selection, self.base_counts, rows, races),
        }
        for arm in arms.values():
            arm["delta_bets"] = arm["bets"] - baseline["bets"]
            arm["delta_profit_yen"] = arm["profit_yen"] - baseline["profit_yen"]
            arm["delta_roi"] = arm["roi"] - baseline["roi"] if arm["roi"] is not None and baseline["roi"] is not None else None
        return {"races": int(races.sum()), "days": len(np.unique(self.day_by_race[races])),
                "nll": float(nll[races].mean()), "delta_nll": float((nll[races] - self.base_nll[races]).mean()),
                "logloss": float(losses[rows].mean()), "brier": float(errors[rows].mean()),
                "ece": _ece(p[kept], self.won[kept]), "baseline_purchase": baseline, **arms}

    def evaluate(self, p, payout, *, keep_daily=False):
        """Score one candidate. Optional day series stays as arrays for paired bootstrap."""
        p, payout = self._values(p, payout)
        nll = self._race_nll(p)
        clipped = np.clip(p, EPSILON, 1 - EPSILON)
        losses = -np.where(self.won, np.log(clipped), np.log1p(-clipped))
        errors = np.square(p - self.won)
        order = np.argsort(p, kind="stable")
        scores = p * payout
        live_selection = scores > self.threshold
        live_counts = np.add.reduceat(live_selection, self.starts)
        same_selection = self._same_count(scores)

        def summary(block):
            return self._summary(block, p, order, nll, losses, errors, live_selection, live_counts, same_selection)

        result = {"overall": summary(self.overall), "by_year": {year: summary(block) for year, block in self.by_year.items()}}
        for name, (block, excluded_days) in self.without_top.items():
            value = summary(block)
            result[name] = {**value, "excluded_days": excluded_days} if value is not None else None
        if keep_daily:
            live_bets, live_return = self._daily_purchase(live_selection)
            same_bets, same_return = self._daily_purchase(same_selection)
            result["daily"] = {
                "date": self.dates, "race_count": self.daily_races,
                "delta_nll_sum": np.bincount(self.day_by_race, weights=nll - self.base_nll, minlength=len(self.dates)),
                "live_bets": live_bets, "live_return_yen": live_return,
                "same_count_bets": same_bets, "same_count_return_yen": same_return,
                "baseline_bets": self.base_daily_bets, "baseline_return_yen": self.base_daily_return,
            }
        return result
