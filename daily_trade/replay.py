"""Long/flat paper simulation using the credited Backtesting.py engine."""
import warnings
import numpy as np
from backtesting import Backtest, Strategy

class LongFlatReplay(Strategy):
    def init(self):
        pass

    def next(self):
        signal = self.data.Signal[-1]
        if not np.isfinite(signal):
            return
        if signal == 1 and not self.position:
            self.buy(size=.90)
        elif signal == 0 and self.position:
            self.position.close()


def simulate(bars, signal, commission_bps):
    """Paper-only actions: close-time signal -> next session open."""
    frame = bars.copy()
    frame["Signal"] = signal.reindex(frame.index)
    # At the penultimate session close, exit at the final session open.
    frame.loc[frame.index[-2], "Signal"] = 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Some trades remain open.*", category=UserWarning)
        stats = Backtest(frame, LongFlatReplay, cash=10_000,
                         trade_on_close=False, exclusive_orders=True,
                         commission=commission_bps / 10_000).run()
    return stats
