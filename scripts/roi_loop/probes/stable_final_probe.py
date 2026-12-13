"""資料第 4 節の比較を、確定オッズの市場に対しても行う(資料のモデル p_win・同じ分割)。記述のみ。"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
root = "artifacts/jrdb-morning-dataset/single-win-expansion100-round2-20261211-v1"
x = pd.read_parquet(root + "/paired-runner-evidence.parquet").query("surface == 'flat' and source == 'JRDB'")
f = pd.read_parquet("artifacts/roi_loop/panel/horses.parquet", columns=["race_id", "horse_number", "odds"])
x = x.merge(f, on=["race_id", "horse_number"], how="left").sort_values(["day", "race_id", "horse_number"])
full = x.groupby("race_id").odds.transform(lambda s: (s > 0).all())
print("races", x.race_id.nunique(), "with final odds for all runners", x[full].race_id.nunique())
x = x[full].reset_index(drop=True)
start = np.flatnonzero(~x.race_id.duplicated().to_numpy())
race = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(x)]))
days = x.day.astype(str).to_numpy()[start]; late = days >= "2024"
p, o15, of, paid = (x[k].to_numpy() for k in ("p_win", "low", "odds", "paid")); y = paid > 0
norm = lambda v: v / np.add.reduceat(v, start)[race]
loss = lambda v: -np.log(v[y])
def fit(F):
    def prob(w):
        z = F @ w; return norm(np.exp(z - np.maximum.reduceat(z, start)[race]))
    def obj(w):
        v = prob(w); return loss(v)[~late].mean(), (v - y)[~late[race]] @ F[~late[race]] / (~late).sum()
    r = minimize(obj, np.ones(F.shape[1]) / F.shape[1], jac=True, method="BFGS", tol=1e-8); return r.x, prob(r.x)
def boot(d):
    t = pd.DataFrame({"d": d[late], "n": 1}).groupby(days[late]).sum().to_numpy()
    w = np.random.default_rng(11).multinomial(len(t), np.full(len(t), 1 / len(t)), 10000); a, c = (w @ t).T
    return d[late].mean(), np.quantile(a / c, [.025, .975])
q15, qf = norm(1 / o15), norm(1 / of)
print("late races", late.sum())
for name, q in [("T15", q15), ("確定", qf)]:
    w1, m = fit(np.log(q)[:, None]); w2, b = fit(np.log(np.column_stack([q, p])))
    d, ci = boot(loss(b) - loss(m))
    print(f"{name}: 市場補正後 {loss(m)[late].mean():.5f} 指数 {w1[0]:.3f} | 市場^{w2[0]:.3f}×モデル^{w2[1]:.3f} {loss(b)[late].mean():.5f} | 差 {d:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
g = x.groupby("race_id", sort=False)
rank = g.p_win.rank(method="min", ascending=False).to_numpy(); gap = g.low.rank(method="min").to_numpy() - rank
base = (p * o15 > 1.2) & (rank <= 3) & (gap >= 3)
r = np.log(of / o15)
print(f"現行候補 {base.sum()} 点 的中 {y[base].sum()}: 予測勝数 {p[base].sum():.1f} / T15 市場 {q15[base].sum():.1f} / 確定市場 {qf[base].sum():.1f}")
print(f"確定/T15 オッズ(幾何平均): 候補全体 {np.exp(r[base].mean()):.3f} 的中 {np.exp(r[base & y].mean()):.3f} 全馬 {np.exp(r.mean()):.3f} 全勝ち馬 {np.exp(r[y].mean()):.3f} | 候補で下がった割合 {100*(r[base]<0).mean():.0f}%")
print(f"候補: p×O_T15 {100*(p*o15)[base].mean():.1f}%  p×確定オッズ {100*(p*of)[base].mean():.1f}%  確定払戻 {paid[base].mean():.1f}%")
