import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from daily_trade.data import load_bars, make_features, synthetic
from daily_trade.model import walk_forward
from daily_trade.replay import simulate


def test_features_do_not_look_ahead():
    bars = synthetic()
    cutoff = 280
    assert_frame_equal(make_features(bars).iloc[:cutoff], make_features(bars.iloc[:cutoff]))


def test_predictions_use_only_mature_labels():
    bars = synthetic()
    p = walk_forward(bars)
    assert (p.latest_training_label_known_on < p.index).all()
    shorter = walk_forward(bars.iloc[:410])
    assert_frame_equal(p.loc[shorter.index], shorter)
    assert np.isfinite(p.probability).all()


def test_market_order_fills_on_next_open_and_costs_compound():
    bars = synthetic(n=40)
    signal = pd.Series(0, index=bars.index)
    signal.iloc[4:12] = 1
    cheap = simulate(bars, signal, 0)
    costly = simulate(bars, signal, 25)
    fills = cheap["_trades"]
    assert len(fills) == 1
    assert fills.iloc[0].EntryTime == bars.index[5]
    assert fills.iloc[0].EntryPrice == bars.Open.iloc[5]
    assert fills.iloc[0].ExitTime == bars.index[13]
    assert costly["Equity Final [$]"] < cheap["Equity Final [$]"]


def test_ohlc_validation_rejects_bad_bounds(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Open,High,Low,Close\n2022-01-03,10,8,7,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bound"):
        load_bars(bad)
