"""Independent plain accounting and shared-day ratio intervals."""
import numpy as np


def account(bets,universe):
    ordered=bets.sort_values(['race_date','race_id','horse_number'],kind='stable')
    n=len(ordered);total=float(ordered.return_yen.sum());hits=int(ordered.hit.sum())
    wealth=np.r_[0.,np.cumsum(ordered.return_yen.to_numpy(float)-100)]
    maximum_dd=float(np.max(np.maximum.accumulate(wealth)-wealth));run=longest=0
    for v in ordered.hit:
        run=0 if v else run+1;longest=max(longest,run)
    races=int(ordered.race_id.nunique());days=int(ordered.race_date.nunique())
    all_races=int(universe.race_id.nunique());all_days=int(universe.race_date.nunique())
    mean_p=float(ordered.p.mean()) if n else None
    return dict(n=n,races=races,days=days,hits=hits,stake_yen=n*100,return_yen=total,profit_yen=total-n*100,
                roi=total/n/100 if n else None,hit_rate=hits/n if n else None,mean_p=mean_p,
                gap_actual_minus_predicted=hits/n-mean_p if n else None,
                race_coverage=races/all_races if all_races else None,day_coverage=days/all_days if all_days else None,
                points_per_100_races=n*100/all_races if all_races else None,
                max_loss_streak=longest,max_drawdown_yen=maximum_dd,
                top5_removed_profit_yen=total-float(np.sort(ordered.return_yen.to_numpy(float))[-5:].sum())-n*100,
                universe_races=all_races,universe_days=all_days)


def daily(bets,days):
    matrix=np.zeros((len(days),5));lookup={v:i for i,v in enumerate(days)}
    for day,g in bets.groupby('race_date'):
        matrix[lookup[day]]=[len(g),g.hit.sum(),g.p.sum(),(g.hit-g.p).sum(),g.return_yen.sum()]
    return matrix
