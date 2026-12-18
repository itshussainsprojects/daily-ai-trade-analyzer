"""Daily-session ML research and paper replay. No broker or live network calls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from daily_trade.data import load_bars, synthetic
from daily_trade.dashboard import render
from daily_trade.model import walk_forward
from daily_trade.replay import simulate

def run(bars, out, threshold=.55, source="SYNTHETIC DATA", train=200, block=20):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")
    out.mkdir(parents=True, exist_ok=True)
    preds = walk_forward(bars, train, block)
    # Warm-up one bar so the engine observes the first test decision.
    prev = bars.index[bars.index.get_loc(preds.index[0]) - 1]
    sample = bars.loc[prev:]
    signal = preds.probability.ge(threshold).astype(int)
    trend = bars.Close.gt(bars.Close.rolling(20).mean()).astype(int).reindex(preds.index)
    baseline = simulate(sample, trend, 10)
    def equity(stats):
        return stats["_equity_curve"].Equity.loc[preds.index[0]:]
    curves = {"20-day trend · 10 bps": equity(baseline)}
    costs = []
    for fee in (0, 10, 25):
        stats = simulate(sample, signal, fee)
        costs.append(dict(bps=fee, return_pct=float(stats["Return [%]"]),
                          max_drawdown_pct=float(stats["Max. Drawdown [%]"]),
                          closed_trades=int(stats["# Trades"])))
        if fee == 10:
            curves["ML · 10 bps"] = equity(stats)
            stats["_trades"].to_csv(out / "paper_trades.csv", index=False)
    metrics = dict(sessions=len(preds),
                   model_brier=float(brier_score_loss(preds.up_next_open_to_open, preds.probability)),
                   base_brier=float(brier_score_loss(preds.up_next_open_to_open, preds.base_rate)),
                   auc=float(roc_auc_score(preds.up_next_open_to_open, preds.probability))
                   if preds.up_next_open_to_open.nunique() == 2 else None)
    preds.assign(paper_target=np.where(signal.eq(1), "long", "flat")).to_csv(out / "decisions.csv")
    pd.DataFrame(costs).to_csv(out / "fee_scenarios.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "equity.csv")
    report = dict(source=source, threshold=threshold, training_sessions=train, refit_block=block,
                  metrics=metrics, cost_scenarios=costs,
                  trend_baseline_return_pct=float(baseline["Return [%]"]))
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render(bars, preds, curves, metrics, costs, threshold, out, source)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, help="One instrument: Date,Open,High,Low,Close")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--threshold", type=float, default=.55)
    p.add_argument("--train", type=int, default=200)
    p.add_argument("--block", type=int, default=20)
    args = p.parse_args()
    bars = load_bars(args.csv) if args.csv else synthetic()
    source = "USER CSV" if args.csv else "SYNTHETIC DATA"
    print(json.dumps(run(bars, args.out, args.threshold, source, args.train, args.block), indent=2))


if __name__ == "__main__":
    main()
