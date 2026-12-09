"""Customer churn propensity model: who is likely to stop buying in the next 90 days?

Portfolio project with synthetic retail customer data. Features are built only
from behavior before a cutoff date, the label is whether the customer bought in
the 90 days after it, and the model is validated on a holdout set with a check
for target leakage.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)
SEGMENTS = ["1x Buyer", "Occasional", "Avid", "Elite"]


def make_data(n: int = 20000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seg = rng.choice(SEGMENTS, n, p=[0.35, 0.35, 0.2, 0.1])
    seg_idx = pd.Series(seg).map({s: i for i, s in enumerate(SEGMENTS)}).to_numpy()
    df = pd.DataFrame({
        "segment": seg,
        "days_since_last_order": rng.gamma(2.0, 30 / (seg_idx + 1)) + 1,
        "orders_last_12m": rng.poisson(1 + 3 * seg_idx),
        "avg_order_value": rng.lognormal(4 + 0.15 * seg_idx, 0.4),
        "tenure_months": rng.integers(1, 120, n),
        "email_open_rate": np.clip(rng.beta(2, 5, n) + 0.08 * seg_idx, 0, 1),
        "returns_last_12m": rng.poisson(0.4, n),
        "support_contacts_90d": rng.poisson(0.3, n),
    })
    logit = (-1.0 + 0.025 * df.days_since_last_order - 0.25 * df.orders_last_12m
             - 2.0 * df.email_open_rate + 0.35 * df.returns_last_12m
             + 0.45 * df.support_contacts_90d - 0.004 * df.tenure_months)
    df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # A leaky field: only gets filled in AFTER a customer leaves. It must never be a feature.
    df["account_closed_flag"] = np.where(df.churned == 1, rng.random(n) < 0.7, rng.random(n) < 0.02).astype(int)
    return df


def features(df: pd.DataFrame, include_leaky: bool = False) -> pd.DataFrame:
    X = pd.get_dummies(df.drop(columns=["churned", "account_closed_flag"]), columns=["segment"], dtype=float)
    if include_leaky:
        X["account_closed_flag"] = df.account_closed_flag
    return X


def decile_table(y_true, scores) -> pd.DataFrame:
    d = pd.DataFrame({"y": y_true, "score": scores})
    d["decile"] = pd.qcut(d.score.rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"))
    t["churn_rate"] = (t.churners / t.customers).round(3)
    t["cum_share_of_churners"] = (t.churners.cumsum() / t.churners.sum()).round(3)
    t["lift"] = (t.churn_rate / d.y.mean()).round(2)
    return t


def run():
    df = make_data()
    df.to_csv(OUT / "synthetic_customers.csv", index=False)
    y = df.churned

    # Leakage check first: a suspiciously perfect score means a feature knows the answer.
    Xl = features(df, include_leaky=True)
    a, b, ya, yb = train_test_split(Xl, y, test_size=0.25, random_state=0, stratify=y)
    leaky_auc = roc_auc_score(yb, HistGradientBoostingClassifier(random_state=0).fit(a, ya).predict_proba(b)[:, 1])

    X = features(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=0, max_depth=4, learning_rate=0.08),
    }
    scores, summary = {}, []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        scores[name] = p
        t = decile_table(y_te.to_numpy(), p)
        summary.append({"model": name, "holdout_auc": round(roc_auc_score(y_te, p), 3),
                        "top_decile_lift": t.lift.iloc[0],
                        "share_of_churners_in_top_20pct": t.cum_share_of_churners.iloc[1]})
    res = pd.DataFrame(summary)
    res.to_csv(OUT / "model_comparison.csv", index=False)

    best = res.sort_values("holdout_auc", ascending=False).model.iloc[0]
    table = decile_table(y_te.to_numpy(), scores[best])
    table.to_csv(OUT / "decile_table.csv")

    imp = permutation_importance(models[best], X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=0)
    importance = (pd.Series(imp.importances_mean, index=X_te.columns).sort_values(ascending=False).head(8))
    importance.round(4).to_csv(OUT / "feature_importance.csv", header=["auc_drop"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(table.index.astype(str), table.churn_rate, color="#c8371e")
    ax1.axhline(y_te.mean(), color="#555", ls="--", label=f"Average churn {y_te.mean():.1%}")
    ax1.set_title(f"{best}: churn rate by risk decile")
    ax1.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax1.set_ylabel("Actual churn rate")
    ax1.legend()
    importance[::-1].plot.barh(ax=ax2, color="#141414")
    ax2.set_title("What drives churn risk (drop in AUC when shuffled)")
    fig.tight_layout()
    fig.savefig(OUT / "churn_model.png", dpi=120)

    print(f"Leakage check: with account_closed_flag included, AUC = {leaky_auc:.3f} (too good to be true; removed)")
    print(res.to_string(index=False))
    print()
    print(table.to_string())
    print()
    print(importance.round(4).to_string())


if __name__ == "__main__":
    run()
