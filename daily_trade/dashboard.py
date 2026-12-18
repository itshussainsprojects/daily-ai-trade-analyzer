"""Render the visual report from the completed replay."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def render(bars, preds, curves, metrics, costs, threshold, out, source):
    fig = plt.figure(figsize=(13, 8.2), facecolor="#f3f6fc", layout="constrained")
    axes = fig.subplots(2, 2)
    a, b, c, d = axes.ravel()
    col = "#185abd"
    fig.suptitle("DAILY AI TRADE ANALYZER | PAPER REPLAY",
                 fontsize=19, weight="bold", color="#10213d")
    idx = preds.index
    window = bars.loc[idx[0]:]
    active = preds.probability.ge(threshold)
    a.plot(window.index, window.Close, color=col, lw=1.4, label="Daily close")
    a.scatter(idx[active], bars.Close.reindex(idx)[active], color="#00917d",
              s=10, alpha=.7, label="Long target at close")
    a.legend(loc="best", fontsize=8)
    a.set_title("1. Long or flat decisions")
    b.plot(idx, preds.probability, color=col, label="Logistic regression", lw=1)
    b.axhline(threshold, ls="--", color="#8a5100", label=f"Threshold {threshold:.2f}")
    b.set_ylim(0, 1)
    b.legend(loc="best", fontsize=8)
    b.set_title("2. Estimated probability of an up move")
    for name, values in curves.items():
        c.plot(values.index, values / 10000, label=name, lw=1.35)
    c.legend(loc="best", fontsize=8)
    c.set_title("3. Paper equity (starting value = 1.00)")
    costs_frame = pd.DataFrame(costs)
    d.bar(costs_frame.bps.astype(str), costs_frame.return_pct, color=["#185abd", "#407be1", "#80aaff"])
    d.axhline(0, color="#516078", lw=.8)
    d.set_title("4. ML return under different fees")
    d.set_xlabel("Commission per side (basis points)")
    d.set_ylabel("Simulated return (%)")
    for ax in (a, b, c, d):
        ax.grid(axis="y", alpha=.23)
    msg = f"{source} | {len(preds)} unseen sessions | Brier {metrics['model_brier']:.3f} vs {metrics['base_brier']:.3f} (lower is better)"
    fig.supxlabel(msg, fontsize=11, color="#263f61")
    fig.savefig(out / "dashboard.png", dpi=136)
    plt.close(fig)
