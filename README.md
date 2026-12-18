# Daily AI Trade Analyzer

Daily AI Trade Analyzer asks one question after each daily bar closes: **does the model assign enough probability to an up move from the next session's open to the following session's open?** It then replays a long-or-flat paper strategy and shows how its results change when fees go up.

![Four-panel dashboard from the reproducible synthetic paper replay](docs/screenshots/daily-paper-dashboard.png)

*The dashboard uses a fictitious instrument generated with a fixed seed. The numbers demonstrate the software, not trading performance on any real asset.*

![Decision audit showing model probabilities, leading features and training cutoff dates](docs/screenshots/decision-audit.png)

## How it works

```mermaid
flowchart LR
  A["Daily OHLC bars"] --> B["Point-in-time features"]
  B --> C["Walk-forward logistic model"]
  C --> D["Score, driver and data-cutoff audit"]
  C --> E["Next-open paper replay"]
  E --> F["Fee scenarios and trend baseline"]
  D --> G["Dashboard and CSV exports"]
  F --> G
```

## What the AI does

- A scikit-learn logistic regression model estimates the probability of an up move using the latest daily return, five-session momentum, distance from a 20-session average, 10-session volatility, intraday range and opening gap.
- Each walk-forward fit uses only data and completed labels that predate that test block. The scaler is fitted inside the same training window. The decision CSV records the final date used for a training label and the largest signed contribution to each score. That contribution explains the model score, not why prices moved.
- The simulator uses a preselected probability cutoff and fills paper orders at the next available session open. It compares the ML strategy against a 20-session trend rule and repeats the ML replay at 0, 10 and 25 basis points commission per side. The probability scores are compared with a training-window base-rate forecast.

## What the demo found

The sample contains 580 synthetic daily bars, of which 356 received out-of-sample predictions. In this run the model **did not beat** the simple alternative: its Brier score was 0.255 against 0.249 for the historical base-rate forecast (lower is better). At 10 basis points commission per side, the paper replay returned -10.97% for the ML rule and +20.87% for the trend rule. Moving from 0 to 25 basis points took the ML result from -3.50% to -21.09%. These are results for the fixed synthetic dataset, not forecasts.

## Run it

Requires Python 3.11 or newer. In Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe analyzer.py --out output
    .\.venv\Scripts\python.exe render_audit.py --out output
    .\.venv\Scripts\python.exe -m pytest -q

Open `output/dashboard.png`. The same run produces `decisions.csv`, `paper_trades.csv`, `equity.csv`, `fee_scenarios.csv` and `summary.json`. To use your own daily, single-instrument history, supply a CSV with `Date,Open,High,Low,Close` (unique dates in ascending order):

    .\.venv\Scripts\python.exe analyzer.py --csv path\to\bars.csv --out output

The simulator assumes a long-or-flat position, one instrument and next-open fills. The fee sweep changes commission, not slippage, liquidity, market impact or corporate-action handling. Select data and parameters before evaluating an unseen period; repeatedly choosing settings against the same output can overfit. There is no exchange, broker, WhatsApp or Telegram connection and no capability to place real orders.

## Project structure

| File | Responsibility |
| --- | --- |
| `analyzer.py` | CLI and end-to-end run orchestration |
| `daily_trade/data.py` | Repeatable synthetic OHLC data, CSV checks and daily features |
| `daily_trade/model.py` | Walk-forward model and per-decision score contributions |
| `daily_trade/replay.py` | Backtesting.py adapter and next-session paper fills |
| `daily_trade/dashboard.py` | Paper equity, score and commission-sensitivity charts |
| `render_audit.py` | Decision audit screenshot built from the generated CSV |
| `test_analyzer.py` | Tests for look-ahead, input validation, and simulated fill and fee behavior |

## Credits

**Hussain Ali:** daily feature and target design, walk-forward analysis, score explanations, fee comparison, dashboard, CSV exports and validation tests for this portfolio extension.

**Upstream:** [Backtesting.py](https://github.com/kernc/backtesting.py), created by Kernc and contributors. This project uses the upstream engine as a dependency; it does not claim authorship of the engine. See [upstream license](https://github.com/kernc/backtesting.py/blob/master/LICENSE.md). This extension is released under AGPL-3.0; see `LICENSE`.
